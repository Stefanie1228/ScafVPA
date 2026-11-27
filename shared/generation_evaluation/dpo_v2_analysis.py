"""Fresh-rollout V2 statistics: unconditional yields and conditional repair distributions."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Callable, Mapping, Sequence

import numpy as np


YIELD_PREDICATES = {
    "parser_yield": lambda row: bool(row.get("parser_success")),
    "s1_yield": lambda row: bool(row.get("s1_available") and row.get("s1_geometry_gate_pass")),
    "c01_valid_yield": lambda row: bool(row.get("c01_normalized_valid")),
    "chgnet_strict_yield": lambda row: bool(row.get("strict_relax_success")),
    "core_yield": lambda row: bool(row.get("core_candidate_eligible")),
}

CONDITIONAL_METRICS = {
    "c01": ("c01", lambda row: bool(row.get("c01_normalized_valid"))),
    "dX01_A": ("dX01_A", lambda row: bool(row.get("c01_normalized_valid"))),
    "dG01": ("dG01", lambda row: bool(row.get("c01_normalized_valid"))),
    "c12": ("c12", lambda row: bool(row.get("c12_normalized_valid") and row.get("strict_relax_success"))),
    "dX12_A": ("dX12_A", lambda row: bool(row.get("c12_normalized_valid") and row.get("strict_relax_success"))),
    "dG12": ("dG12", lambda row: bool(row.get("c12_normalized_valid") and row.get("strict_relax_success"))),
}


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))


def summarize_rollout_v2(records: Sequence[Mapping[str, Any]], *, round0_q25: float) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        raise ValueError("rollout records are empty")
    yields = {name: sum(predicate(row) for row in records) / total for name, predicate in YIELD_PREDICATES.items()}
    low_repair = sum(
        bool(row.get("c01_normalized_valid")) and _finite(row.get("c01")) and float(row["c01"]) <= round0_q25
        for row in records
    ) / total
    conditional = {}
    for name, (field, predicate) in CONDITIONAL_METRICS.items():
        values = [float(row[field]) for row in records if predicate(row) and _finite(row.get(field))]
        conditional[name] = {
            "valid_count": len(values),
            "valid_yield": len(values) / total,
            "median": float(np.median(values)) if values else None,
        }
    return {
        "num_raw_generations": total,
        "unconditional_yields": {**yields, "low_repair_yield": low_repair},
        "conditional_repair_distributions": conditional,
    }


def cliffs_delta(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Return P(left > right) - P(left < right) without discarding repeats."""

    if not left or not right:
        return None
    sorted_right = np.sort(np.asarray(right, dtype=float))
    greater = less = 0
    for value in np.asarray(left, dtype=float):
        less += int(np.searchsorted(sorted_right, value, side="left"))
        greater += len(sorted_right) - int(np.searchsorted(sorted_right, value, side="right"))
    return (less - greater) / (len(left) * len(right))


def _groups(records: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        group_id = row.get("leakage_group_id")
        if group_id is None:
            raise ValueError("fresh bootstrap requires fresh-only leakage_group_id")
        grouped[str(group_id)].append(row)
    return [grouped[key] for key in sorted(grouped)]


def _resample_groups(groups: Sequence[Sequence[Mapping[str, Any]]], rng: np.random.Generator) -> list[Mapping[str, Any]]:
    indices = rng.integers(0, len(groups), size=len(groups))
    return [row for index in indices for row in groups[int(index)]]


def compare_round0_fresh_v2(
    round0: Sequence[Mapping[str, Any]],
    fresh: Sequence[Mapping[str, Any]],
    *,
    round0_q25: float,
    bootstrap_replicates: int = 2000,
    seed: int = 42,
    metric_ratio_atol: float = 1e-12,
) -> dict[str, Any]:
    """Independently cluster-resample round0 and fresh, never pair rows across runs."""

    baseline_summary = summarize_rollout_v2(round0, round0_q25=round0_q25)
    fresh_summary = summarize_rollout_v2(fresh, round0_q25=round0_q25)
    baseline_groups, fresh_groups = _groups(round0), _groups(fresh)
    rng = np.random.default_rng(seed)
    bootstrap: dict[str, list[float]] = defaultdict(list)
    yield_names = sorted(baseline_summary["unconditional_yields"])
    for _ in range(bootstrap_replicates):
        baseline_sample = _resample_groups(baseline_groups, rng)
        fresh_sample = _resample_groups(fresh_groups, rng)
        baseline_rep = summarize_rollout_v2(baseline_sample, round0_q25=round0_q25)
        fresh_rep = summarize_rollout_v2(fresh_sample, round0_q25=round0_q25)
        for name in yield_names:
            left = float(baseline_rep["unconditional_yields"][name])
            right = float(fresh_rep["unconditional_yields"][name])
            bootstrap[f"yield:{name}:difference"].append(right - left)
            if left > metric_ratio_atol:
                bootstrap[f"yield:{name}:risk_ratio"].append(right / left)
        for name in CONDITIONAL_METRICS:
            left = baseline_rep["conditional_repair_distributions"][name]["median"]
            right = fresh_rep["conditional_repair_distributions"][name]["median"]
            if left is None or right is None:
                continue
            bootstrap[f"metric:{name}:difference"].append(float(right) - float(left))
            if float(left) > metric_ratio_atol:
                bootstrap[f"metric:{name}:ratio"].append(float(right) / float(left))
                bootstrap[f"metric:{name}:relative_reduction"].append(1.0 - float(right) / float(left))
    ci = {}
    for key, values in bootstrap.items():
        if len(values) < bootstrap_replicates - 10:
            raise RuntimeError(f"bootstrap statistic {key} has only {len(values)} finite replicates")
        ci[key] = {
            "finite_replicates": len(values),
            "percentile_95_ci": [float(value) for value in np.percentile(values, [2.5, 97.5], method="linear")],
        }
    effects = {}
    for name, (field, predicate) in CONDITIONAL_METRICS.items():
        baseline_values = [float(row[field]) for row in round0 if predicate(row) and _finite(row.get(field))]
        fresh_values = [float(row[field]) for row in fresh if predicate(row) and _finite(row.get(field))]
        baseline_median = float(np.median(baseline_values)) if baseline_values else None
        fresh_median = float(np.median(fresh_values)) if fresh_values else None
        effects[name] = {
            "round0_median": baseline_median,
            "fresh_median": fresh_median,
            "difference": None if baseline_median is None or fresh_median is None else fresh_median - baseline_median,
            "ratio": None if baseline_median is None or fresh_median is None or baseline_median <= metric_ratio_atol else fresh_median / baseline_median,
            "relative_reduction": None if baseline_median is None or fresh_median is None or baseline_median <= metric_ratio_atol else 1.0 - fresh_median / baseline_median,
            "cliffs_delta_fresh_minus_round0": cliffs_delta(fresh_values, baseline_values),
            "effect_size_weighting": "raw_attempt_frequency_among_metric_valid_records",
        }
    return {
        "round0": baseline_summary,
        "fresh": fresh_summary,
        "conditional_metric_effects": effects,
        "bootstrap": {
            "cluster_unit": "leakage_group_id",
            "independent_round0_and_fresh_resampling": True,
            "replicates": bootstrap_replicates,
            "percentile_method": "linear",
            "statistics": ci,
        },
    }


def proxy_sun_v2(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        raise ValueError("rollout records are empty")
    stable_novel = [
        row
        for row in records
        if row.get("mixed_proxy_valid")
        and row.get("mixed_proxy_tier") in {"MH0", "MH1"}
        and row.get("novelty_valid")
        and row.get("novelty_tier") == "N1"
        and row.get("evaluation_s2_cluster_id") is not None
    ]
    clusters: dict[str, int] = Counter(str(row["evaluation_s2_cluster_id"]) for row in stable_novel)
    valid = [row for row in records if row.get("mixed_proxy_valid") and row.get("novelty_valid")]
    return {
        "metric_name": "mixed-proxy SUN",
        "strict_thermodynamic_stability_claim": False,
        "distinct_stable_novel_evaluation_clusters": len(clusters),
        "proxy_sun_raw_yield": len(clusters) / total,
        "distinct_clusters_per_valid_candidate": len(clusters) / len(valid) if valid else None,
        "stable_novel_candidate_count": len(stable_novel),
        "cluster_size_distribution": dict(Counter(clusters.values())),
        "denominators": {
            "raw": total,
            "valid": len(valid),
            "mixed_proxy_valid": sum(bool(row.get("mixed_proxy_valid")) for row in records),
            "novelty_valid": sum(bool(row.get("novelty_valid")) for row in records),
            "clustered_stable_novel_candidates": len(stable_novel),
        },
        "cluster_field": "evaluation_s2_cluster_id",
    }
