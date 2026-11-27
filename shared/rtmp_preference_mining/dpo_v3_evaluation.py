"""RTMP_V3 split, scaler and repair-threshold contracts."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from shared.runtime_support.dpo_candidate_io import stable_json_sha256
from shared.rtmp_preference_mining.dpo_v2_evaluation import UNIQUENESS_MATCHER_CONFIG, cluster_structures_v2
from shared.repair_metrics.dpo_v2_metrics import combined_c_metric_v2


class DegenerateRepairScaleError(RuntimeError):
    pass


def evaluation_cluster_records_v3(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Rebuild final uniqueness on the V3-normalized eligible universe.

    The frozen V2 S2 payloads are reused, but V2 cluster IDs are never copied:
    V3 scaler changes can change eligibility, hence the clustering input set.
    """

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
        semantics="final_evaluation_uniqueness_group_v3",
        input_predicate_name="evaluation_cluster_input_eligible_v3",
        predicate=eligible,
        matcher_config=UNIQUENESS_MATCHER_CONFIG,
    )
    manifest = {
        **manifest,
        "schema": "scafvpa_cluster_manifest_v3",
        "algorithm_reuse": "deterministic_pymatgen_group_structures_from_v2_verified_implementation",
        "v2_cluster_ids_reused": False,
    }
    manifest["cluster_manifest_sha256"] = stable_json_sha256(manifest)
    output: list[dict[str, Any]] = []
    for source in records:
        row = dict(source)
        cluster_id = mapping[str(row["candidate_id"])]
        token_length = row.get("completion_token_length")
        volume_per_atom = row.get("volume_per_atom")
        positive_token = isinstance(token_length, (int, float)) and math.isfinite(float(token_length)) and float(token_length) > 0
        positive_vpa = isinstance(volume_per_atom, (int, float)) and math.isfinite(float(volume_per_atom)) and float(volume_per_atom) > 0
        row["evaluation_cluster_input_eligible"] = eligible(row)
        row["evaluation_s2_cluster_id"] = cluster_id
        row["pair_cap_cluster_id"] = cluster_id
        row["core_candidate_eligible"] = bool(eligible(row) and cluster_id and positive_token and positive_vpa)
        row["evaluation_cluster_manifest_sha256"] = manifest["cluster_manifest_sha256"]
        output.append(row)
    return output, manifest, clusters


def group_size_bin_v3(size: int) -> str:
    if size <= 0:
        raise ValueError("group size must be positive")
    if size == 1:
        return "1"
    if size == 2:
        return "2"
    if size <= 4:
        return "3-4"
    if size <= 8:
        return "5-8"
    return ">=9"


def _pack_bin(
    group_ids: Sequence[str],
    sizes: Mapping[str, int],
    *,
    target_fraction: float,
    seed: int,
) -> set[str]:
    ordered = sorted(group_ids, key=lambda gid: stable_json_sha256({"schema": "v3-split-order", "seed": seed, "group_id": gid}))
    target = target_fraction * sum(sizes[gid] for gid in ordered)
    selected: set[str] = set()
    count = 0
    for gid in ordered:
        add_error = abs(count + sizes[gid] - target)
        keep_error = abs(count - target)
        if add_error < keep_error or (add_error == keep_error and count < target):
            selected.add(gid)
            count += sizes[gid]
    return selected


def deterministic_stratified_group_split_v3(
    records: Sequence[Mapping[str, Any]],
    group_mapping: Mapping[str, str],
    *,
    validation_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, Any]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    raw_by_group: dict[str, set[str]] = defaultdict(set)
    rows_by_group: dict[str, int] = defaultdict(int)
    for row in records:
        candidate_id = str(row["candidate_id"])
        if candidate_id not in group_mapping:
            raise KeyError(f"missing leakage group for {candidate_id}")
        gid = str(group_mapping[candidate_id])
        raw_by_group[gid].add(str(row["raw_generation_id"]))
        rows_by_group[gid] += 1
    if len(raw_by_group) < 2:
        raise ValueError("at least two leakage groups are required")
    sizes = {gid: len(values) for gid, values in raw_by_group.items()}
    groups_by_bin: dict[str, list[str]] = defaultdict(list)
    for gid, size in sizes.items():
        groups_by_bin[group_size_bin_v3(size)].append(gid)
    validation: set[str] = set()
    bin_audit: dict[str, Any] = {}
    for bin_name in ("1", "2", "3-4", "5-8", ">=9"):
        gids = groups_by_bin.get(bin_name, [])
        selected = _pack_bin(gids, sizes, target_fraction=validation_fraction, seed=seed) if gids else set()
        validation.update(selected)
        total = sum(sizes[gid] for gid in gids)
        val = sum(sizes[gid] for gid in selected)
        bin_audit[bin_name] = {
            "group_count": len(gids),
            "train_group_count": len(gids) - len(selected),
            "validation_group_count": len(selected),
            "raw_generation_count": total,
            "train_raw_generation_count": total - val,
            "validation_raw_generation_count": val,
            "validation_raw_fraction": val / total if total else None,
        }
    ordered_all = sorted(raw_by_group, key=lambda gid: stable_json_sha256({"schema": "v3-split-order", "seed": seed, "group_id": gid}))
    total_raw = sum(sizes.values())
    target_total = validation_fraction * total_raw
    if not validation:
        validation.add(min(ordered_all, key=lambda gid: (abs(sizes[gid] - target_total), gid)))
    if len(validation) == len(ordered_all):
        validation.remove(min(validation, key=lambda gid: (abs(total_raw - sizes[gid] - target_total), gid)))
    assignments = {gid: ("validation" if gid in validation else "train") for gid in ordered_all}
    val_raw = sum(sizes[gid] for gid in validation)
    val_rows = sum(rows_by_group[gid] for gid in validation)
    train_candidates, validation_candidates = set(), set()
    train_scaffolds, validation_scaffolds = set(), set()
    for row in records:
        candidate_id = str(row["candidate_id"])
        split = assignments[str(group_mapping[candidate_id])]
        (validation_candidates if split == "validation" else train_candidates).add(candidate_id)
        scaffold = row.get("original_canonical_scaffold_sha256") or row.get("scaffold_sha256")
        if scaffold is not None:
            (validation_scaffolds if split == "validation" else train_scaffolds).add(str(scaffold))
    overlaps = {
        "candidate": sorted(train_candidates & validation_candidates),
        "scaffold": sorted(train_scaffolds & validation_scaffolds),
        "leakage_group": [],
    }
    if any(overlaps.values()):
        raise RuntimeError(f"V3 split overlap invariant failed: {overlaps}")
    manifest = {
        "schema": "scafvpa_stratified_group_split_manifest_v3",
        "seed": seed,
        "target_validation_fraction": validation_fraction,
        "group_size_bins": ["1", "2", "3-4", "5-8", ">=9"],
        "assignments": assignments,
        "bin_audit": bin_audit,
        "actual_raw_generation_ratio": val_raw / total_raw,
        "actual_candidate_row_ratio": val_rows / len(records),
        "actual_group_ratio": len(validation) / len(ordered_all),
        "counts": {
            "train_raw_generations": total_raw - val_raw,
            "validation_raw_generations": val_raw,
            "train_candidate_rows": len(records) - val_rows,
            "validation_candidate_rows": val_rows,
            "train_groups": len(ordered_all) - len(validation),
            "validation_groups": len(validation),
        },
        "zero_overlap_audit": overlaps,
        "pair_count_gate_enabled": False,
    }
    manifest["split_manifest_sha256"] = stable_json_sha256(manifest)
    return assignments, manifest


def fit_group_scalers_v3(
    records: Sequence[Mapping[str, Any]],
    *,
    experiment: str,
    zero_atol: float = 1e-12,
) -> dict[str, Any]:
    train = [row for row in records if row.get("group_split") == "train"]
    if not train:
        raise ValueError("no train rows for V3 scaler")
    components: dict[str, Any] = {}
    units = {"dX01": "angstrom", "dG01": "dimensionless", "dX12": "angstrom", "dG12": "dimensionless"}
    for name in ("dX01", "dG01", "dX12", "dG12"):
        if name.endswith("01"):
            eligible = [
                row for row in train
                if row.get("c01_raw_computable", False)
                and row.get("s0_geometry_gate_pass", False)
                and row.get("s1_geometry_gate_pass", False)
            ]
            population = "train c01_raw_computable and S0/S1 geometry pass"
        else:
            eligible = [
                row for row in train
                if row.get("c12_scaler_eligible", False)
                and row.get("strict_relax_success", False)
                and row.get("s1_geometry_gate_pass", False)
                and row.get("s2_geometry_gate_pass", False)
            ]
            population = "train CHGNet strict success and S1/S2 geometry pass"
        values = np.asarray([float(row[name]) for row in eligible if row.get(name) is not None and math.isfinite(float(row[name]))], dtype=float)
        if np.any(values < 0):
            raise ValueError(f"{experiment}: negative repair component in {name} scaler population")
        if values.size == 0 or np.all(np.abs(values) <= zero_atol):
            raise DegenerateRepairScaleError(f"{experiment}: degenerate repair scale {name}")
        scale = float(np.percentile(values, 95, method="linear"))
        if not math.isfinite(scale) or scale <= zero_atol:
            raise DegenerateRepairScaleError(f"{experiment}: invalid P95 repair scale {name}")
        components[name] = {
            "scale": scale,
            "degenerate": False,
            "component_enabled": True,
            "num_values": int(values.size),
            "percentile": 95,
            "method": "linear",
            "zero_atol": zero_atol,
            "unit": units[name],
            "fit_population": population,
        }
    contract = {
        "schema": "scafvpa_group_scaler_contract_v3",
        "experiment": experiment,
        "fit_split": "train",
        "normalization_clip": 2.0,
        "weights": {"dX": 0.5, "dG": 0.5},
        "components": components,
    }
    contract["group_scaler_contract_sha256"] = stable_json_sha256(contract)
    return contract


def apply_group_scalers_v3(row: Mapping[str, Any], contract: Mapping[str, Any]) -> dict[str, Any]:
    output = dict(row)
    components = contract["components"]
    output["c01"] = combined_c_metric_v2(
        {"dX": float(row["dX01"]), "dG": float(row["dG01"])},
        displacement_scale=components["dX01"], gram_scale=components["dG01"],
    )
    output["c12"] = combined_c_metric_v2(
        {"dX": float(row["dX12"]), "dG": float(row["dG12"])},
        displacement_scale=components["dX12"], gram_scale=components["dG12"],
    )
    output["normalized_metrics_valid"] = math.isfinite(output["c01"]) and math.isfinite(output["c12"])
    output["group_scaler_contract_sha256"] = contract["group_scaler_contract_sha256"]
    return output


def freeze_preference_thresholds_v3(records: Sequence[Mapping[str, Any]], *, experiment: str) -> dict[str, Any]:
    train = [row for row in records if row.get("group_split") == "train" and row.get("core_candidate_eligible")]
    c01 = np.asarray([float(row["c01"]) for row in train], dtype=float)
    c12 = np.asarray([float(row["c12"]) for row in train], dtype=float)
    if c01.size < 4 or c12.size < 4 or not np.all(np.isfinite(c01)) or not np.all(np.isfinite(c12)):
        raise ValueError("preference thresholds require at least four finite train Core candidates")
    q25, q75 = (float(value) for value in np.percentile(c01, [25, 75], method="linear"))
    c12_q25, c12_q75 = (float(value) for value in np.percentile(c12, [25, 75], method="linear"))
    iqr01 = q75 - q25
    iqr12 = c12_q75 - c12_q25
    m_adj = float(np.clip(0.20 * iqr01, 0.03, 0.20))
    m_same = float(np.clip(0.20 * iqr01, 0.05, 0.25))
    epsilon12 = float(np.clip(0.20 * iqr12, 0.05, 0.20))
    contract = {
        "schema": "scafvpa_group_preference_contract_v3",
        "experiment": experiment,
        "fit_population": "train core_candidate_eligible",
        "percentile_method": "linear",
        "num_values": int(c01.size),
        "repair_tiers": {"q25": q25, "q75": q75},
        "margins": {"iqr01": iqr01, "m_adj": m_adj, "m_same": m_same},
        "c12": {"iqr12": iqr12, "epsilon12": epsilon12, "u12": 2.0 * epsilon12},
        "pair_count_targets_are_report_only": True,
    }
    contract["group_preference_contract_sha256"] = stable_json_sha256(contract)
    return contract


def repair_tier_v3(c01: float, contract: Mapping[str, Any]) -> str:
    q25 = float(contract["repair_tiers"]["q25"])
    q75 = float(contract["repair_tiers"]["q75"])
    if c01 <= q25:
        return "R0"
    if c01 <= q75:
        return "R1"
    return "R2"


def channel_margin_pass_v3(channel: str, delta_c01: float, contract: Mapping[str, Any]) -> bool:
    if not math.isfinite(delta_c01) or delta_c01 <= 0:
        return False
    if channel == "R0->R2":
        return True
    if channel in {"R0->R1", "R1->R2"}:
        return delta_c01 >= float(contract["margins"]["m_adj"])
    if channel in {"R0->R0", "R1->R1", "R2->R2"}:
        return delta_c01 >= float(contract["margins"]["m_same"])
    return False
