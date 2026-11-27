"""RTMP_V3 fresh statistics with yield/conditional-distribution separation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import math
import numpy as np

from shared.runtime_support.dpo_candidate_io import read_json, read_jsonl, write_json_atomic
from shared.generation_evaluation.dpo_v2_analysis import compare_round0_fresh_v2, proxy_sun_v2, summarize_rollout_v2
from shared.rtmp_preference_mining.dpo_v3_contracts import EXPECTED_ROLLOUT_SIZE_V3, V3_PATHS


def _analysis_projection(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    projected = []
    for source in records:
        row = dict(source)
        if row.get("dX01_A") is None and row.get("dX01") is not None:
            row["dX01_A"] = row["dX01"]
        if row.get("dX12_A") is None and row.get("dX12") is not None:
            row["dX12_A"] = row["dX12"]
        projected.append(row)
    return projected


def summarize_rollout_v3(records: Sequence[Mapping[str, Any]], *, round0_q25: float) -> dict[str, Any]:
    projected = _analysis_projection(records)
    result = summarize_rollout_v2(projected, round0_q25=round0_q25)
    total = len(projected)
    result["unconditional_yields"].update({
        "execution_e0_yield": sum(row.get("execution_tier") == "E0" for row in projected) / total,
        "evaluation_complete_yield": sum(bool(row.get("evaluation_complete")) for row in projected) / total,
        "mixed_proxy_mh0_mh1_yield": sum(
            bool(row.get("mixed_proxy_valid") and row.get("mixed_proxy_tier") in {"MH0", "MH1"})
            for row in projected
        ) / total,
        "novel_n1_yield": sum(bool(row.get("novelty_valid") and row.get("novelty_tier") == "N1") for row in projected) / total,
    })
    for name, stats in result["conditional_repair_distributions"].items():
        field = "dX01_A" if name == "dX01_A" else "dX12_A" if name == "dX12_A" else name
        values = [
            float(row[field]) for row in projected
            if row.get(field) is not None and isinstance(row.get(field), (int, float))
            and math.isfinite(float(row[field]))
            and (
                bool(row.get("c01_normalized_valid")) if name in {"c01", "dX01_A", "dG01"}
                else bool(row.get("c12_normalized_valid") and row.get("strict_relax_success"))
            )
        ]
        stats["q75"] = float(np.percentile(values, 75, method="linear")) if values else None
        stats["q90"] = float(np.percentile(values, 90, method="linear")) if values else None
        if name == "c01":
            ordered = sorted(values)
            stats["empirical_cdf"] = [
                {"value": value, "cumulative_fraction": (index + 1) / len(ordered)}
                for index, value in enumerate(ordered)
            ]
    result["schema"] = "scafvpa_rollout_summary_v3"
    result["failure_imputation"] = "forbidden"
    result["continuous_metrics_are_conditional_on_validity"] = True
    return result


def proxy_sun_v3(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result = proxy_sun_v2(records)
    result["schema"] = "scafvpa_mixed_proxy_sun_v3"
    result["leakage_clusters_used_for_uniqueness"] = False
    return result


def compare_rollout_records_v3(
    round0: Sequence[Mapping[str, Any]],
    fresh: Sequence[Mapping[str, Any]],
    *,
    round0_q25: float,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    projected_round0, projected_fresh = _analysis_projection(round0), _analysis_projection(fresh)
    result = compare_round0_fresh_v2(
        projected_round0,
        projected_fresh,
        round0_q25=round0_q25,
        bootstrap_replicates=bootstrap_replicates,
    )
    result["schema"] = "scafvpa_round0_vs_fresh_analysis_v3"
    result["round0"] = summarize_rollout_v3(projected_round0, round0_q25=round0_q25)
    result["fresh"] = summarize_rollout_v3(projected_fresh, round0_q25=round0_q25)
    result["conditional_metric_effect_direction"] = "negative difference/delta means lower fresh repair burden"
    result["round0_proxy_sun"] = proxy_sun_v3(projected_round0)
    result["fresh_proxy_sun"] = proxy_sun_v3(projected_fresh)
    return result


def compare_round0_fresh_v3(experiment: str) -> dict[str, Any]:
    metrics_root = V3_PATHS.prepare_root / "candidate_metrics" / experiment
    fresh_root = V3_PATHS.fresh_root / experiment / "DPO_V3_evaluation"
    round0_path = metrics_root / "candidate_metrics_v3.jsonl"
    fresh_path = fresh_root / "candidate_metrics" / "candidate_metrics_v3.jsonl"
    contract_path = metrics_root / "group_preference_contract_v3.json"
    missing = [str(path) for path in (round0_path, fresh_path, contract_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing V3 fresh-analysis inputs: {missing}")
    round0, fresh = list(read_jsonl(round0_path)), list(read_jsonl(fresh_path))
    for label, rows in (("round0", round0), ("fresh", fresh)):
        raw_ids = [str(row.get("raw_generation_id", "")) for row in rows]
        if (
            len(rows) != EXPECTED_ROLLOUT_SIZE_V3
            or "" in raw_ids
            or len(set(raw_ids)) != EXPECTED_ROLLOUT_SIZE_V3
        ):
            raise RuntimeError(
                f"{experiment}: {label} analysis requires exactly "
                f"{EXPECTED_ROLLOUT_SIZE_V3} unique raw generations"
            )
    q25 = float(read_json(contract_path)["repair_tiers"]["q25"])
    result = compare_rollout_records_v3(round0, fresh, round0_q25=q25)
    result["experiment"] = experiment
    result["round0_scaler_refit_for_fresh"] = False
    analysis_root = fresh_root / "analysis"
    analysis_root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(analysis_root / "round0_vs_fresh_v3.json", result)
    return result
