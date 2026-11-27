"""ScafVPA DPO V2 的双层结构聚类、leakage split 与评价状态。"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import package_versions, stable_json_sha256
from shared.rtmp_preference_mining.dpo_evaluation import query_reference_structures, structure_from_payload


NOVELTY_MATCHER_CONFIG = {
    "comparator": "SpeciesComparator",
    "ltol": 0.2,
    "stol": 0.3,
    "angle_tol": 5.0,
    "primitive_cell": True,
    "scale": True,
    "attempt_supercell": False,
}
UNIQUENESS_MATCHER_CONFIG = dict(NOVELTY_MATCHER_CONFIG)
PREFERENCE_MATCHER_CONFIG = {
    **NOVELTY_MATCHER_CONFIG,
    "primitive_cell": False,
    "scale": False,
}


class UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {str(item): str(item) for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        first, second = self.find(left), self.find(right)
        if first == second:
            return
        smaller, larger = sorted((first, second))
        self.parent[larger] = smaller


def matcher_factory(config: Mapping[str, Any]) -> Any:
    try:
        from pymatgen.analysis.structure_matcher import SpeciesComparator, StructureMatcher
    except ImportError as exc:
        raise RuntimeError("V2 structure matching 需要 pymatgen") from exc
    values = dict(config)
    comparator_name = values.pop("comparator")
    if comparator_name != "SpeciesComparator":
        raise ValueError(f"未批准的 comparator: {comparator_name}")
    return StructureMatcher(comparator=SpeciesComparator(), **values)


def matcher_contracts() -> dict[str, Any]:
    version = package_versions(["pymatgen"])["pymatgen"]
    return {
        "novelty": {**NOVELTY_MATCHER_CONFIG, "package_version": version},
        "leakage_uniqueness": {**UNIQUENESS_MATCHER_CONFIG, "package_version": version},
        "evaluation_uniqueness": {**UNIQUENESS_MATCHER_CONFIG, "package_version": version},
        "preference": {**PREFERENCE_MATCHER_CONFIG, "package_version": version},
    }


def cluster_structures_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    cluster_field: str,
    semantics: str,
    input_predicate_name: str,
    predicate: Callable[[Mapping[str, Any]], bool],
    matcher_config: Mapping[str, Any] = UNIQUENESS_MATCHER_CONFIG,
) -> tuple[dict[str, str | None], dict[str, Any], list[dict[str, Any]]]:
    """按 formula 和 candidate ID 确定性分组，并给未入总体记录返回 null。"""

    matcher = matcher_factory(matcher_config)
    mapping: dict[str, str | None] = {str(row["candidate_id"]): None for row in records}
    by_formula: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    input_ids = []
    for row in sorted(records, key=lambda item: str(item["candidate_id"])):
        if not predicate(row):
            continue
        structure = structure_from_payload(row["s2_structure"])
        candidate_id = str(row["candidate_id"])
        input_ids.append(candidate_id)
        by_formula[structure.composition.reduced_formula].append((candidate_id, structure))
    config_hash = stable_json_sha256(matcher_config)
    predicate_hash = stable_json_sha256(
        {"schema": "scafvpa_cluster_predicate_v2", "name": input_predicate_name}
    )
    clusters = []
    for formula in sorted(by_formula):
        items = by_formula[formula]
        groups = matcher.group_structures([structure for _, structure in items])
        id_by_object = {id(structure): candidate_id for candidate_id, structure in items}
        for group in groups:
            members = sorted(id_by_object[id(structure)] for structure in group)
            cluster_payload = {
                "schema": "scafvpa_structure_cluster_v2",
                "semantics": semantics,
                "matcher_sha256": config_hash,
                "input_predicate_sha256": predicate_hash,
                "members": members,
            }
            cluster_id = "cluster-" + stable_json_sha256(cluster_payload)[:24]
            for member in members:
                mapping[member] = cluster_id
            clusters.append(
                {
                    cluster_field: cluster_id,
                    "semantics": semantics,
                    "input_predicate": input_predicate_name,
                    "reduced_formula": formula,
                    "members": members,
                }
            )
    clusters.sort(key=lambda row: str(row[cluster_field]))
    manifest = {
        "schema": "scafvpa_cluster_manifest_v2",
        "cluster_field": cluster_field,
        "cluster_semantics": semantics,
        "input_predicate": input_predicate_name,
        "input_predicate_sha256": predicate_hash,
        "matcher": dict(matcher_config),
        "matcher_sha256": config_hash,
        "input_candidate_ids": sorted(input_ids),
        "input_manifest_sha256": stable_json_sha256(sorted(input_ids)),
        "num_clusters": len(clusters),
    }
    return mapping, manifest, clusters


def leakage_cluster_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    mapping, manifest, clusters = cluster_structures_v2(
        records,
        cluster_field="leakage_s2_cluster_id",
        semantics="broad_leakage_structure_group",
        input_predicate_name="s2_structure_only_precheck_pass",
        predicate=lambda row: bool(row.get("s2_structure_only_precheck_pass") and row.get("s2_structure")),
    )
    output = []
    for source in records:
        row = dict(source)
        row["leakage_s2_cluster_id"] = mapping[str(row["candidate_id"])]
        output.append(row)
    return output, manifest, clusters


def evaluation_cluster_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    def eligible(row: Mapping[str, Any]) -> bool:
        return bool(
            row.get("execution_tier") == "E0"
            and row.get("normalized_metrics_valid")
            and row.get("evaluation_complete")
            and row.get("mixed_proxy_tier") in {"MH0", "MH1"}
            and row.get("novelty_tier") in {"N0", "N1"}
            and row.get("canonicalized_scaffold")
            and row.get("scaffold_sha256")
            and row.get("s2_structure")
        )

    mapping, manifest, clusters = cluster_structures_v2(
        records,
        cluster_field="evaluation_s2_cluster_id",
        semantics="final_evaluation_uniqueness_group",
        input_predicate_name="evaluation_cluster_input_eligible_v2",
        predicate=eligible,
    )
    output = []
    for source in records:
        row = dict(source)
        cluster_id = mapping[str(row["candidate_id"])]
        token_length = row.get("completion_token_length")
        volume_per_atom = row.get("volume_per_atom")
        positive_token_length = isinstance(token_length, (int, float)) and math.isfinite(
            float(token_length)
        ) and int(token_length) > 0
        positive_volume = isinstance(volume_per_atom, (int, float)) and math.isfinite(
            float(volume_per_atom)
        ) and float(volume_per_atom) > 0
        row["evaluation_s2_cluster_id"] = cluster_id
        row["pair_cap_cluster_id"] = cluster_id
        row["evaluation_cluster_input_eligible"] = eligible(row)
        row["core_candidate_eligible"] = bool(
            eligible(row)
            and cluster_id is not None
            and positive_token_length
            and positive_volume
        )
        output.append(row)
    return output, manifest, clusters


def build_leakage_groups_v2(records: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
    ids = [str(row["candidate_id"]) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("leakage union 发现重复 candidate ID")
    union = UnionFind(ids)
    rules = (
        ("raw_generation_id", "same_raw_generation"),
        ("original_canonical_scaffold_sha256", "same_original_canonical_scaffold"),
        ("leakage_s2_cluster_id", "same_leakage_s2_cluster"),
    )
    for field, _ in rules:
        buckets: dict[str, list[str]] = defaultdict(list)
        for row in records:
            value = row.get(field)
            if value is not None and str(value):
                buckets[str(value)].append(str(row["candidate_id"]))
        for members in buckets.values():
            for member in members[1:]:
                union.union(members[0], member)
    members_by_root: dict[str, list[str]] = defaultdict(list)
    for candidate_id in ids:
        members_by_root[union.find(candidate_id)].append(candidate_id)
    mapping = {}
    groups = []
    for members in members_by_root.values():
        members.sort()
        group_id = "group-" + stable_json_sha256(members)[:24]
        groups.append({"leakage_group_id": group_id, "members": members})
        for member in members:
            mapping[member] = group_id
    groups.sort(key=lambda row: row["leakage_group_id"])
    contract = {
        "schema": "scafvpa_leakage_union_contract_v2",
        "rules": [{"field": field, "semantics": semantics} for field, semantics in rules],
        "group_id_definition": "sha256(canonical sorted candidate IDs)",
        "groups": groups,
        "union_rule_contract_sha256": stable_json_sha256(rules),
    }
    return mapping, contract


def deterministic_weighted_split_v2(
    records: Sequence[Mapping[str, Any]],
    group_mapping: Mapping[str, str],
    *,
    validation_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, Any]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction 必须位于 (0,1)")
    raw_ids_by_group: dict[str, set[str]] = defaultdict(set)
    rows_by_group: dict[str, int] = defaultdict(int)
    for row in records:
        group_id = group_mapping[str(row["candidate_id"])]
        raw_ids_by_group[group_id].add(str(row["raw_generation_id"]))
        rows_by_group[group_id] += 1
    if len(raw_ids_by_group) < 2:
        raise ValueError("至少需要两个 leakage groups")
    total_raw = sum(len(values) for values in raw_ids_by_group.values())
    target = validation_fraction * total_raw
    ordered = sorted(
        raw_ids_by_group,
        key=lambda group_id: (
            -len(raw_ids_by_group[group_id]),
            stable_json_sha256({"seed": seed, "group_id": group_id}),
        ),
    )
    validation: set[str] = set()
    validation_count = 0
    for group_id in ordered:
        size = len(raw_ids_by_group[group_id])
        error_if_validation = abs(validation_count + size - target)
        error_if_train = abs(validation_count - target)
        if error_if_validation < error_if_train:
            validation.add(group_id)
            validation_count += size
    if not validation:
        chosen = min(
            ordered,
            key=lambda group_id: (
                abs(len(raw_ids_by_group[group_id]) - target),
                stable_json_sha256({"seed": seed, "group_id": group_id}),
            ),
        )
        validation.add(chosen)
        validation_count += len(raw_ids_by_group[chosen])
    if len(validation) == len(ordered):
        chosen = min(
            validation,
            key=lambda group_id: (
                abs(validation_count - len(raw_ids_by_group[group_id]) - target),
                stable_json_sha256({"seed": seed, "group_id": group_id}),
            ),
        )
        validation.remove(chosen)
        validation_count -= len(raw_ids_by_group[chosen])
    assignments = {
        group_id: "validation" if group_id in validation else "train" for group_id in ordered
    }
    validation_rows = sum(rows_by_group[group_id] for group_id in validation)
    manifest = {
        "schema": "scafvpa_weighted_split_manifest_v2",
        "seed": seed,
        "target_validation_fraction": validation_fraction,
        "group_order": ordered,
        "assignments": assignments,
        "actual_raw_generation_ratio": validation_count / total_raw,
        "actual_candidate_row_ratio": validation_rows / len(records),
        "actual_group_ratio": len(validation) / len(ordered),
        "group_counts": {
            group_id: {
                "raw_generation_count": len(raw_ids_by_group[group_id]),
                "candidate_row_count": rows_by_group[group_id],
            }
            for group_id in ordered
        },
    }
    return assignments, manifest


def apply_leakage_split_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    candidate_identity_manifest_sha256: str,
    leakage_cluster_manifest_sha256: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups, union_contract = build_leakage_groups_v2(records)
    assignments, split = deterministic_weighted_split_v2(records, groups)
    output = []
    for source in records:
        row = dict(source)
        group_id = groups[str(row["candidate_id"])]
        row["leakage_group_id"] = group_id
        row["group_split"] = assignments[group_id]
        output.append(row)
    split.update(
        {
            "candidate_identity_manifest_sha256": candidate_identity_manifest_sha256,
            "leakage_cluster_manifest_sha256": leakage_cluster_manifest_sha256,
            "union_rule_contract_sha256": union_contract["union_rule_contract_sha256"],
            "union_contract_sha256": stable_json_sha256(union_contract),
        }
    )
    return output, split


def execution_tier_v2(record: Mapping[str, Any]) -> str:
    if not record.get("s0_available") or not record.get("s0_geometry_gate_pass"):
        return "E4"
    if record.get("diffusion_attempt_created") and not record.get("diffusion_runtime_success"):
        return "E3"
    if not record.get("s1_available") or not record.get("s1_geometry_gate_pass"):
        return "E2"
    if not record.get("strict_relax_success") or not record.get("s2_geometry_gate_pass"):
        return "E1"
    if not record.get("c01_normalized_valid") or not record.get("c12_normalized_valid"):
        return "E1"
    return "E0"


def _failure_values(value: Any) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [str(item) for item in value if item]


def _geometry_failure(record: Mapping[str, Any], stage: str) -> tuple[str, list[str]]:
    details = record.get(f"{stage}_geometry")
    details = details if isinstance(details, Mapping) else {}
    fallback = f"{stage}_geometry_gate_failed"
    code = str(details.get("failure_code") or fallback)
    flags = _failure_values(details.get("failure_flags"))
    return code, flags or [code]


def audit_execution_failure_v2(record: Mapping[str, Any], tier: str) -> dict[str, Any]:
    """Explain an already-computed execution tier without changing its predicates.

    The imported funnel fields are retained as source provenance.  The returned
    stage/code/flags describe the final V2 execution tier, while CHGNet's own
    ``primary_failure_code`` and ``failure_flags`` remain untouched.
    """

    if tier not in {"E0", "E1", "E2", "E3", "E4"}:
        raise ValueError(f"unsupported execution tier: {tier}")
    source_stage = record.get("failure_stage")
    source_code = record.get("failure_code")
    base = {
        "source_funnel_failure_stage": source_stage,
        "source_funnel_failure_code": source_code,
    }
    if tier == "E0":
        return {
            **base,
            "failure_stage": None,
            "failure_code": None,
            "execution_failure_flags": [],
        }
    if tier == "E4":
        if not record.get("s0_available"):
            stage = str(source_stage or "s0_build")
            code = str(source_code or "s0_unavailable")
            return {**base, "failure_stage": stage, "failure_code": code, "execution_failure_flags": [code]}
        code, flags = _geometry_failure(record, "s0")
        return {**base, "failure_stage": "s0_geometry", "failure_code": code, "execution_failure_flags": flags}
    if tier == "E3":
        code = str(source_code or "diffusion_runtime_failure")
        return {
            **base,
            "failure_stage": "diffusion_runtime",
            "failure_code": code,
            "execution_failure_flags": [code],
        }
    if tier == "E2":
        if not record.get("s1_available"):
            code = "s1_unavailable"
            return {**base, "failure_stage": "s1_build", "failure_code": code, "execution_failure_flags": [code]}
        code, flags = _geometry_failure(record, "s1")
        return {**base, "failure_stage": "s1_geometry", "failure_code": code, "execution_failure_flags": flags}

    # E1 is the final S2/CHGNet/metric segment of the execution funnel.
    if not record.get("strict_relax_success"):
        flags = _failure_values(record.get("failure_flags"))
        code = str(record.get("primary_failure_code") or (flags[0] if flags else "strict_relaxation_failed"))
        return {
            **base,
            "failure_stage": "chgnet_relaxation",
            "failure_code": code,
            "execution_failure_flags": flags or [code],
        }
    if not record.get("s2_geometry_gate_pass"):
        code, flags = _geometry_failure(record, "s2")
        return {**base, "failure_stage": "s2_geometry", "failure_code": code, "execution_failure_flags": flags}
    metric_flags = []
    if not record.get("c01_normalized_valid"):
        metric_flags.append("c01_metric_unavailable")
    if not record.get("c12_normalized_valid"):
        metric_flags.append("c12_metric_unavailable")
    if not metric_flags:
        raise ValueError("E1 record has no failed S2, CHGNet, C01, or C12 predicate")
    primary = metric_flags[0]
    stage = "c01_metric" if primary.startswith("c01") else "c12_metric"
    return {**base, "failure_stage": stage, "failure_code": primary, "execution_failure_flags": metric_flags}


def validate_execution_failure_audit_v2(record: Mapping[str, Any]) -> None:
    tier = str(record.get("execution_tier"))
    stage = record.get("failure_stage")
    code = record.get("failure_code")
    flags = _failure_values(record.get("execution_failure_flags"))
    if tier == "E0":
        if stage is not None or code is not None or flags:
            raise ValueError("E0 must not contain an execution failure audit")
        return
    if tier not in {"E1", "E2", "E3", "E4"}:
        raise ValueError(f"unsupported execution tier in audit: {tier}")
    if not stage or not code or not flags:
        raise ValueError(f"{tier} requires non-empty failure_stage, failure_code, and execution_failure_flags")
    allowed = {
        "E1": {"chgnet_relaxation", "s2_geometry", "c01_metric", "c12_metric"},
        "E2": {"s1_build", "s1_geometry"},
        "E3": {"diffusion_runtime"},
        # E4 may retain an authoritative upstream funnel stage when S0 never existed.
        "E4": None,
    }
    if allowed[tier] is not None and str(stage) not in allowed[tier]:
        raise ValueError(f"failure_stage {stage!r} is inconsistent with {tier}")


def mixed_proxy_tier(value: float | None) -> str:
    if value is None or not math.isfinite(float(value)):
        return "MHX"
    if float(value) <= 0:
        return "MH0"
    if float(value) <= 0.10:
        return "MH1"
    return "MH2"


def mixed_proxy_v2(
    *,
    final_energy_total_eV: float,
    natom: int,
    composition: Any,
    phase_diagram: Any,
    hull_lock_sha256: str,
    chgnet_checkpoint_sha256: str,
) -> dict[str, Any]:
    if natom <= 0 or not math.isfinite(final_energy_total_eV):
        raise ValueError("mixed proxy 需要 finite total energy 和正 natom")
    elements = {str(element) for element in composition.elements}
    entries = list(getattr(phase_diagram, "all_entries", []))
    covered_elements = {
        str(element)
        for entry in entries
        for element in getattr(getattr(entry, "composition", None), "elements", [])
    }
    chemical_system = "-".join(sorted(elements))
    reference_entries = [
        entry
        for entry in entries
        if {str(element) for element in entry.composition.elements}.issubset(elements)
    ]
    base = {
        "chemical_system": chemical_system,
        "reference_entry_count": len(reference_entries),
        "phase_diagram_type": f"{type(phase_diagram).__module__}.{type(phase_diagram).__qualname__}",
        "hull_lock_sha256": hull_lock_sha256,
        "chgnet_checkpoint_sha256": chgnet_checkpoint_sha256,
    }
    if not elements.issubset(covered_elements):
        return {
            **base,
            "mixed_proxy_valid": False,
            "query_status": "chemical_system_not_covered",
            "failure_reason": f"missing_elements={sorted(elements - covered_elements)}",
            "mixed_proxy_tier": "MHX",
        }
    try:
        reference = float(phase_diagram.get_hull_energy_per_atom(composition))
        candidate = float(final_energy_total_eV) / natom
        proxy = candidate - reference
        if not all(map(math.isfinite, (reference, candidate, proxy))):
            raise ValueError("nonfinite mixed proxy")
        return {
            **base,
            "mixed_proxy_valid": True,
            "query_status": "success",
            "failure_reason": None,
            "chgnet_final_energy_per_atom_eV": candidate,
            "mp_hull_reference_eV_per_atom": reference,
            "mixed_proxy_eV_per_atom": proxy,
            "mixed_proxy_tier": mixed_proxy_tier(proxy),
            "tier_semantics": "chgnet_mp_mixed_proxy_only",
        }
    except Exception as exc:
        return {
            **base,
            "mixed_proxy_valid": False,
            "query_status": "query_failure",
            "failure_reason": str(exc),
            "mixed_proxy_tier": "MHX",
        }


def novelty_against_mp20_v2(structure: Any, index_path: Path | str) -> dict[str, Any]:
    try:
        candidate = structure_from_payload(structure)
        references = query_reference_structures(index_path, candidate.composition.reduced_formula)
        matcher = matcher_factory(NOVELTY_MATCHER_CONFIG)
        matched = [
            row_id
            for row_id, payload in references
            if matcher.fit(candidate, structure_from_payload(payload))
        ]
        return {
            "novelty_valid": True,
            "novelty_tier": "N0" if matched else "N1",
            "matched_reference_row_ids": matched,
            "novelty_matcher_sha256": stable_json_sha256(NOVELTY_MATCHER_CONFIG),
        }
    except Exception as exc:
        return {
            "novelty_valid": False,
            "novelty_tier": "NX",
            "matched_reference_row_ids": [],
            "novelty_failure_reason": str(exc),
            "novelty_matcher_sha256": stable_json_sha256(NOVELTY_MATCHER_CONFIG),
        }
