"""候选结构的凸包能、新颖性、聚类、分组切分和等级评估。"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import file_fingerprint, stable_json_sha256


TRUSTED_HULL_PATH = Path("/yourpath")
MATCHER_CONFIG = {
    "ltol": 0.2,
    "stol": 0.3,
    "angle_tol": 5.0,
    "primitive_cell": True,
    "scale": True,
    "attempt_supercell": False,
}


class UnionFind:
    """用于避免 scaffold 和结构簇泄漏的并查集。"""

    def __init__(self, items: Iterable[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        smaller, larger = sorted((a, b))
        self.parent[larger] = smaller


def build_leakage_groups(records: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    ids = [str(row["candidate_id"]) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("构建 leakage group 时发现重复 candidate_id")
    union = UnionFind(ids)
    for field in ("scaffold_sha256", "s2_cluster_id"):
        buckets: dict[str, list[str]] = defaultdict(list)
        for row in records:
            value = row.get(field)
            if value:
                buckets[str(value)].append(str(row["candidate_id"]))
        for members in buckets.values():
            for member in members[1:]:
                union.union(members[0], member)
    members_by_root: dict[str, list[str]] = defaultdict(list)
    for item in ids:
        members_by_root[union.find(item)].append(item)
    result = {}
    for members in members_by_root.values():
        members.sort()
        group_id = "group-" + hashlib.sha256("\n".join(members).encode()).hexdigest()[:20]
        for member in members:
            result[member] = group_id
    return result


def deterministic_group_split(
    group_ids: Iterable[str], *, seed: int = 42, train_ratio: float = 0.9
) -> dict[str, str]:
    unique = sorted(set(group_ids))
    if len(unique) < 2:
        raise ValueError("至少需要两个 leakage group 才能产生非空训练/验证切分")
    scored = []
    for group_id in unique:
        digest = hashlib.sha256(f"{seed}\0{group_id}".encode()).digest()
        scored.append((int.from_bytes(digest[:8], "big"), group_id))
    scored.sort()
    validation_count = max(1, int(round(len(unique) * (1.0 - train_ratio))))
    validation_count = min(validation_count, len(unique) - 1)
    validation = {group_id for _, group_id in scored[:validation_count]}
    return {group_id: ("validation" if group_id in validation else "train") for group_id in unique}


def apply_group_splits(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups = build_leakage_groups(records)
    active_groups = {
        groups[str(row["candidate_id"])]
        for row in records
        if row.get("metrics_valid")
    }
    assignments = deterministic_group_split(active_groups)
    result = []
    for source in records:
        row = dict(source)
        group_id = groups[str(row["candidate_id"])]
        row["leakage_group_id"] = group_id
        group_split = assignments.get(group_id)
        row["group_split"] = group_split
        row["analysis_split"] = group_split if row.get("metrics_valid") else None
        row["preference_split"] = group_split if row.get("eligibility_tier") == "E0" else None
        result.append(row)
    return result


def load_trusted_phase_diagram(path: Path | str = TRUSTED_HULL_PATH) -> tuple[Any, dict[str, Any]]:
    candidate = Path(path)
    if candidate.resolve() != TRUSTED_HULL_PATH.resolve():
        raise ValueError(f"只允许加载已确认的凸包文件：{TRUSTED_HULL_PATH}")
    with candidate.open("rb") as handle:
        diagram = pickle.load(handle)
    class_name = f"{type(diagram).__module__}.{type(diagram).__qualname__}"
    if type(diagram).__name__ not in {"PhaseDiagram", "PatchedPhaseDiagram"}:
        raise TypeError(f"凸包 pickle 类型不受支持：{class_name}")
    if not callable(getattr(diagram, "get_hull_energy_per_atom", None)):
        raise TypeError("凸包对象缺少 get_hull_energy_per_atom")
    return diagram, {**file_fingerprint(candidate), "python_type": class_name}


def proxy_e_hull(
    *,
    energy_total_eV: float,
    natom: int,
    composition: Any,
    phase_diagram: Any,
) -> dict[str, float]:
    if natom <= 0 or not math.isfinite(energy_total_eV):
        raise ValueError("计算 proxy E_hull 需要有限总能和正原子数")
    energy_per_atom = float(energy_total_eV) / int(natom)
    reference = float(phase_diagram.get_hull_energy_per_atom(composition))
    if not math.isfinite(reference):
        raise ValueError("凸包参考能不是有限数")
    return {
        "energy_total_eV": float(energy_total_eV),
        "energy_per_atom_eV": energy_per_atom,
        "hull_reference_eV_per_atom": reference,
        "proxy_E_hull_eV_per_atom": energy_per_atom - reference,
    }


def stability_tier(value: float | None, *, relax_success: bool) -> str:
    if not relax_success or value is None or not math.isfinite(float(value)):
        return "HX"
    if value <= 0.0:
        return "H0"
    if value <= 0.1:
        return "H1"
    return "H2"


def eligibility_tier(record: Mapping[str, Any]) -> str:
    if not record.get("s1_available"):
        return "E4"
    if not record.get("s1_geometry_valid"):
        return "E2"
    if record.get("contract_failure"):
        return "E3"
    if not record.get("relax_success"):
        return "E1"
    required = ("c01", "c12", "proxy_E_hull_eV_per_atom", "novelty_tier")
    if any(record.get(field) is None for field in required):
        return "E3"
    return "E0"


def matcher_factory() -> Any:
    """构建固定参数、严格元素类型的 StructureMatcher。"""

    try:
        from pymatgen.analysis.structure_matcher import SpeciesComparator, StructureMatcher
    except ImportError as exc:
        raise RuntimeError("结构新颖性与聚类需要 pymatgen") from exc
    return StructureMatcher(comparator=SpeciesComparator(), **MATCHER_CONFIG)


def structure_from_payload(payload: Any) -> Any:
    """兼容 pymatgen as_dict 和 MP20 model_cell 紧凑字典。"""

    from pymatgen.core import Lattice, Structure

    if isinstance(payload, Structure):
        return payload
    if not isinstance(payload, Mapping):
        raise TypeError("结构 payload 必须是字典或 pymatgen Structure")
    if "sites" in payload and "lattice" in payload:
        return Structure.from_dict(payload)
    if "species" in payload and "frac_coords" in payload:
        if payload.get("lattice_matrix") is not None:
            lattice = Lattice(payload["lattice_matrix"])
        elif payload.get("abc") is not None and payload.get("angles") is not None:
            lattice = Lattice.from_parameters(*map(float, payload["abc"]), *map(float, payload["angles"]))
        else:
            raise ValueError("紧凑结构缺少 lattice_matrix 或 abc/angles")
        return Structure(lattice, payload["species"], payload["frac_coords"], coords_are_cartesian=False)
    raise ValueError("无法识别结构 payload")


def build_mp20_index(source_jsonl: Path | str, output_sqlite: Path | str) -> dict[str, Any]:
    """从标准化 MP20 JSONL 原子构建只读查询索引。"""

    source = Path(source_jsonl)
    output = Path(output_sqlite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        connection = sqlite3.connect(temporary)
        connection.execute(
            "CREATE TABLE structures (row_id INTEGER PRIMARY KEY, reduced_formula TEXT NOT NULL, structure_json TEXT NOT NULL, source_sha256 TEXT NOT NULL)"
        )
        connection.execute("CREATE INDEX by_formula ON structures(reduced_formula)")
        count = 0
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                structure = row.get("model_cell") or row.get("structure")
                if not isinstance(structure, dict):
                    raise ValueError(f"MP20 第 {line_number} 行缺少完整结构")
                formula = structure.get("formula_reduced") or row.get("formula_reduced")
                if not formula:
                    try:
                        formula = structure_from_payload(structure).composition.reduced_formula
                    except Exception as exc:
                        raise ValueError(f"MP20 第 {line_number} 行无法确定 reduced formula") from exc
                encoded = json.dumps(structure, ensure_ascii=False, sort_keys=True, allow_nan=False)
                connection.execute(
                    "INSERT INTO structures VALUES (?, ?, ?, ?)",
                    (line_number - 1, str(formula), encoded, stable_json_sha256(structure)),
                )
                count += 1
        connection.commit()
        connection.close()
        source_info = file_fingerprint(source)
        manifest = {
            "schema_version": "scafvpa_mp20_structure_index_v1",
            "source": source_info,
            "rows": count,
        }
        os_replace = __import__("os").replace
        os_replace(temporary, output)
        return manifest
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def query_reference_structures(index_path: Path | str, reduced_formula: str) -> list[tuple[int, dict[str, Any]]]:
    uri = f"file:{Path(index_path).resolve().as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        rows = connection.execute(
            "SELECT row_id, structure_json FROM structures WHERE reduced_formula=? ORDER BY row_id",
            (reduced_formula,),
        ).fetchall()
        return [(int(row_id), json.loads(payload)) for row_id, payload in rows]
    finally:
        connection.close()


def novelty_against_mp20(structure: Any, index_path: Path | str) -> dict[str, Any]:
    try:
        candidate = structure_from_payload(structure)
        references = query_reference_structures(index_path, candidate.composition.reduced_formula)
        matcher = matcher_factory()
        matched = []
        for row_id, payload in references:
            if matcher.fit(candidate, structure_from_payload(payload)):
                matched.append(row_id)
        return {"novelty_tier": "N0" if matched else "N1", "matched_reference_row_ids": matched}
    except Exception as exc:
        return {"novelty_tier": "NX", "matched_reference_row_ids": [], "error": str(exc)}


def cluster_structures(records: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    matcher = matcher_factory()
    by_formula: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for row in sorted(records, key=lambda item: str(item["candidate_id"])):
        structure = row["s2_structure"]
        obj = structure_from_payload(structure)
        by_formula[obj.composition.reduced_formula].append((str(row["candidate_id"]), obj))
    mapping: dict[str, str] = {}
    clusters_out = []
    config_hash = stable_json_sha256(MATCHER_CONFIG)
    for formula in sorted(by_formula):
        items = by_formula[formula]
        groups = matcher.group_structures([structure for _, structure in items])
        id_by_structure = {id(structure): candidate_id for candidate_id, structure in items}
        for group in groups:
            members = sorted(id_by_structure[id(structure)] for structure in group)
            cluster_id = "s2-" + hashlib.sha256(
                (config_hash + "\0" + "\n".join(members)).encode()
            ).hexdigest()[:20]
            for member in members:
                mapping[member] = cluster_id
            clusters_out.append({"s2_cluster_id": cluster_id, "reduced_formula": formula, "members": members})
    clusters_out.sort(key=lambda row: row["s2_cluster_id"])
    return mapping, clusters_out
