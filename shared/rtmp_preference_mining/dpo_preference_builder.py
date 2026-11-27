"""按结构等价层级构建确定性的 preference data。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import stable_json_dumps, stable_json_sha256, write_json_atomic, write_jsonl_atomic


PAIR_CONFIG_DEFAULTS = {
    "ehull_caliper": 0.02,
    "max_chosen_degree": 3,
    "max_rejected_degree": 3,
    "max_chosen_candidates_per_cluster": 2,
    "max_cluster_participation": 5,
}


def training_prompt(prompt: str) -> str:
    """复现 SFT 的 prompt 尾随换行契约。"""

    return str(prompt).rstrip() + "\n"


def _chemical_system(row: Mapping[str, Any]) -> tuple[str, ...]:
    system = row.get("chemical_system")
    if isinstance(system, str):
        return tuple(sorted(system.split("-")))
    composition = row.get("composition") or {}
    return tuple(sorted(map(str, composition)))


def pair_level(left: Mapping[str, Any], right: Mapping[str, Any]) -> str | None:
    """按 L1→L2→L3 顺序返回互斥 pair level。"""

    if left.get("s2_cluster_id") == right.get("s2_cluster_id"):
        return "L1"
    same_formula = left.get("reduced_formula") == right.get("reduced_formula")
    same_natom = int(left.get("natom", -1)) == int(right.get("natom", -2))
    if same_formula and same_natom:
        return "L2"
    if _chemical_system(left) != _chemical_system(right):
        return None
    if abs(int(left.get("natom", 0)) - int(right.get("natom", 0))) > 2:
        return None
    va, vb = float(left.get("volume_per_atom", 0.0)), float(right.get("volume_per_atom", 0.0))
    if va <= 0 or vb <= 0 or abs(va - vb) / ((va + vb) / 2.0) > 0.10:
        return None
    la, lb = int(left.get("completion_token_length", 0)), int(right.get("completion_token_length", 0))
    if la <= 0 or lb <= 0 or abs(la - lb) / ((la + lb) / 2.0) > 0.10:
        return None
    return "L3"


def candidate_edge(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    m01: float,
    eps12: float,
    ehull_caliper: float = 0.02,
) -> dict[str, Any] | None:
    """检查全部科学约束并返回方向确定的 chosen/rejected 边。"""

    required_equal = ("experiment", "prompt", "preference_split", "stability_tier", "novelty_tier")
    if any(left.get(field) != right.get(field) for field in required_equal):
        return None
    if left.get("eligibility_tier") != "E0" or right.get("eligibility_tier") != "E0":
        return None
    if left.get("scaffold_sha256") == right.get("scaffold_sha256"):
        return None
    c01_left, c01_right = float(left["c01"]), float(right["c01"])
    if c01_left == c01_right:
        return None
    chosen, rejected = (left, right) if c01_left < c01_right else (right, left)
    delta_c01 = float(rejected["c01"]) - float(chosen["c01"])
    delta_c12 = abs(float(rejected["c12"]) - float(chosen["c12"]))
    delta_ehull = abs(
        float(rejected["proxy_E_hull_eV_per_atom"]) - float(chosen["proxy_E_hull_eV_per_atom"])
    )
    if delta_c01 < m01 or delta_c12 > eps12 or delta_ehull > ehull_caliper:
        return None
    level = pair_level(chosen, rejected)
    if level is None:
        return None
    identity = "\0".join(
        [
            str(chosen["experiment"]),
            str(chosen["preference_split"]),
            str(chosen["candidate_id"]),
            str(rejected["candidate_id"]),
            level,
        ]
    )
    pair_id = "pair-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
    return {
        "pair_id": pair_id,
        "experiment": chosen["experiment"],
        "split": chosen["preference_split"],
        "level": level,
        "prompt": training_prompt(str(chosen["prompt"])),
        "chosen": chosen["canonicalized_scaffold"],
        "rejected": rejected["canonicalized_scaffold"],
        "chosen_candidate_id": chosen["candidate_id"],
        "rejected_candidate_id": rejected["candidate_id"],
        "chosen_cluster_id": chosen["s2_cluster_id"],
        "rejected_cluster_id": rejected["s2_cluster_id"],
        "delta_c01": delta_c01,
        "delta_c12": delta_c12,
        "delta_ehull": delta_ehull,
        "confidence": delta_c01 / m01,
        "stability_tier": chosen["stability_tier"],
        "novelty_tier": chosen["novelty_tier"],
    }


def iter_edges(
    records: Sequence[Mapping[str, Any]],
    *,
    m01: float,
    eps12: float,
    ehull_caliper: float = 0.02,
) -> Iterable[dict[str, Any]]:
    """按 prompt/split/tier 分桶，避免无意义的全局笛卡尔积。"""

    buckets: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("eligibility_tier") == "E0":
            key = (
                row.get("experiment"),
                row.get("prompt"),
                row.get("preference_split"),
                row.get("stability_tier"),
                row.get("novelty_tier"),
            )
            buckets[key].append(row)
    seen = set()
    for rows in buckets.values():
        rows = sorted(rows, key=lambda item: str(item["candidate_id"]))
        for left_index, left in enumerate(rows):
            for right in rows[left_index + 1 :]:
                edge = candidate_edge(left, right, m01=m01, eps12=eps12, ehull_caliper=ehull_caliper)
                if edge is not None and edge["pair_id"] not in seen:
                    seen.add(edge["pair_id"])
                    yield edge


def enumerate_edges(
    records: Sequence[Mapping[str, Any]],
    *,
    m01: float,
    eps12: float,
    ehull_caliper: float = 0.02,
) -> list[dict[str, Any]]:
    """测试和小数据分析使用的物化接口；正式路径使用流式接口。"""

    return sorted(
        iter_edges(records, m01=m01, eps12=eps12, ehull_caliper=ehull_caliper),
        key=lambda row: row["pair_id"],
    )


def select_edges(
    edges: Iterable[Mapping[str, Any]],
    *,
    max_chosen_degree: int = 3,
    max_rejected_degree: int = 3,
    max_chosen_candidates_per_cluster: int = 2,
    max_cluster_participation: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按已确认排序和 cap 执行确定性贪心选边。"""

    ordered = sorted(
        (dict(edge) for edge in edges),
        key=lambda row: (-float(row["confidence"]), float(row["delta_ehull"]), float(row["delta_c12"]), row["pair_id"]),
    )
    chosen_degree: Counter[str] = Counter()
    rejected_degree: Counter[str] = Counter()
    cluster_participation: Counter[str] = Counter()
    chosen_members: dict[str, set[str]] = defaultdict(set)
    selected, rejected = [], []
    for edge in ordered:
        chosen = str(edge["chosen_candidate_id"])
        rejected_id = str(edge["rejected_candidate_id"])
        chosen_cluster = str(edge["chosen_cluster_id"])
        rejected_cluster = str(edge["rejected_cluster_id"])
        reason = None
        if chosen_degree[chosen] >= max_chosen_degree:
            reason = "chosen_degree_cap"
        elif rejected_degree[rejected_id] >= max_rejected_degree:
            reason = "rejected_degree_cap"
        elif chosen not in chosen_members[chosen_cluster] and len(chosen_members[chosen_cluster]) >= max_chosen_candidates_per_cluster:
            reason = "chosen_candidates_per_cluster_cap"
        elif cluster_participation[chosen_cluster] >= max_cluster_participation:
            reason = "chosen_cluster_participation_cap"
        elif cluster_participation[rejected_cluster] >= max_cluster_participation:
            reason = "rejected_cluster_participation_cap"
        if reason:
            edge["rejection_reason"] = reason
            rejected.append(edge)
            continue
        selected.append(edge)
        chosen_degree[chosen] += 1
        rejected_degree[rejected_id] += 1
        chosen_members[chosen_cluster].add(chosen)
        cluster_participation[chosen_cluster] += 1
        if rejected_cluster != chosen_cluster:
            cluster_participation[rejected_cluster] += 1
    return selected, rejected


def write_edges_sqlite(path: Path | str, edges: Iterable[Mapping[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    connection = sqlite3.connect(temporary)
    try:
        connection.execute(
            "CREATE TABLE edges (pair_id TEXT PRIMARY KEY, split TEXT NOT NULL, level TEXT NOT NULL, confidence REAL NOT NULL, delta_ehull REAL NOT NULL, delta_c12 REAL NOT NULL, payload_json TEXT NOT NULL)"
        )
        count = 0
        for edge in edges:
            connection.execute(
                "INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    edge["pair_id"],
                    edge["split"],
                    edge["level"],
                    float(edge["confidence"]),
                    float(edge["delta_ehull"]),
                    float(edge["delta_c12"]),
                    stable_json_dumps(edge),
                ),
            )
            count += 1
        connection.execute("CREATE INDEX edge_order ON edges(split, confidence DESC, pair_id)")
        connection.commit()
        connection.close()
        os.replace(temporary, target)
        return count
    except Exception:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def select_edges_from_sqlite(
    path: Path | str,
    *,
    rejected_audit_path: Path | str,
    max_chosen_degree: int,
    max_rejected_degree: int,
    max_chosen_candidates_per_cluster: int,
    max_cluster_participation: int,
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """按 SQLite 排序游标逐条选择，不把全量候选边或拒绝边载入内存。"""

    chosen_degree: Counter[str] = Counter()
    rejected_degree: Counter[str] = Counter()
    cluster_participation: Counter[str] = Counter()
    chosen_members: dict[str, set[str]] = defaultdict(set)
    selected: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    rejected_count = 0
    target = Path(rejected_audit_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    connection = sqlite3.connect(Path(path))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            cursor = connection.execute(
                "SELECT payload_json FROM edges ORDER BY confidence DESC, delta_ehull ASC, delta_c12 ASC, pair_id ASC"
            )
            for (payload,) in cursor:
                edge = json.loads(payload)
                chosen = str(edge["chosen_candidate_id"])
                rejected_id = str(edge["rejected_candidate_id"])
                chosen_cluster = str(edge["chosen_cluster_id"])
                rejected_cluster = str(edge["rejected_cluster_id"])
                reason = None
                if chosen_degree[chosen] >= max_chosen_degree:
                    reason = "chosen_degree_cap"
                elif rejected_degree[rejected_id] >= max_rejected_degree:
                    reason = "rejected_degree_cap"
                elif chosen not in chosen_members[chosen_cluster] and len(chosen_members[chosen_cluster]) >= max_chosen_candidates_per_cluster:
                    reason = "chosen_candidates_per_cluster_cap"
                elif cluster_participation[chosen_cluster] >= max_cluster_participation:
                    reason = "chosen_cluster_participation_cap"
                elif cluster_participation[rejected_cluster] >= max_cluster_participation:
                    reason = "rejected_cluster_participation_cap"
                if reason:
                    edge["rejection_reason"] = reason
                    handle.write(stable_json_dumps(edge) + "\n")
                    rejected_count += 1
                    reason_counts[reason] += 1
                    continue
                selected.append(edge)
                chosen_degree[chosen] += 1
                rejected_degree[rejected_id] += 1
                chosen_members[chosen_cluster].add(chosen)
                cluster_participation[chosen_cluster] += 1
                if rejected_cluster != chosen_cluster:
                    cluster_participation[rejected_cluster] += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    finally:
        connection.close()
    return selected, rejected_count, dict(reason_counts)


def build_preference_outputs(
    records: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path | str,
    m01: float,
    eps12: float,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = {**PAIR_CONFIG_DEFAULTS, **dict(config or {})}
    output = Path(output_dir)
    edge_count = write_edges_sqlite(
        output / "pair_candidates.sqlite",
        iter_edges(records, m01=m01, eps12=eps12, ehull_caliper=float(cfg["ehull_caliper"])),
    )
    selected, rejected_count, rejection_reason_counts = select_edges_from_sqlite(
        output / "pair_candidates.sqlite",
        rejected_audit_path=output / "rejected_edges_audit.jsonl",
        max_chosen_degree=int(cfg["max_chosen_degree"]),
        max_rejected_degree=int(cfg["max_rejected_degree"]),
        max_chosen_candidates_per_cluster=int(cfg["max_chosen_candidates_per_cluster"]),
        max_cluster_participation=int(cfg["max_cluster_participation"]),
    )
    by_split = {split: [row for row in selected if row["split"] == split] for split in ("train", "validation")}
    if not by_split["train"] or not by_split["validation"]:
        raise RuntimeError("preference train 或 validation pair 为零，禁止启动 DPO")
    for split, rows in by_split.items():
        minimal = [{"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"]} for row in rows]
        write_jsonl_atomic(output / f"preference_{split}.jsonl", minimal)
        write_jsonl_atomic(output / f"preference_{split}_audit.jsonl", rows)
    write_jsonl_atomic(output / "pair_manifest.jsonl", selected)
    statistics = {
        "num_candidate_edges": edge_count,
        "num_selected": len(selected),
        "num_rejected_by_caps": rejected_count,
        "rejection_reason_counts": rejection_reason_counts,
        "num_train": len(by_split["train"]),
        "num_validation": len(by_split["validation"]),
        "level_counts": dict(Counter(row["level"] for row in selected)),
        "config": cfg,
        "m01": m01,
        "eps12": eps12,
    }
    write_json_atomic(output / "pair_statistics.json", statistics)
    write_json_atomic(output / "config.resolved.json", {"pair_config": cfg, "m01": m01, "eps12": eps12})
    write_json_atomic(
        output / "provenance.json",
        {
            "schema_version": "scafvpa_dpo_preference_provenance_v1",
            "candidate_metrics_sha256": stable_json_sha256(records),
            "pair_config": cfg,
        },
    )
    write_json_atomic(
        output / "_SUCCESS.json",
        {"status": "success", "num_train": len(by_split["train"]), "num_validation": len(by_split["validation"])},
    )
    return statistics
