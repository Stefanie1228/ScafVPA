"""汇总三组候选、结构簇、preference data 与 DPO 结果。"""

from __future__ import annotations

import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from shared.runtime_support.dpo_candidate_io import read_json, read_jsonl, write_csv_atomic, write_json_atomic, write_text_atomic
from shared.runtime_support.dpo_pipeline import EXPERIMENTS, EXP_ROOT, METRICS_ROOT, PREFERENCE_ROOT


DPO_EXP_ROOT = EXP_ROOT / "adapter_native"

def safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


def distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "q75": None, "q90": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "q75": float(np.percentile(array, 75)),
        "q90": float(np.percentile(array, 90)),
    }


def sun_raw_yield(rows: Sequence[Mapping[str, Any]], raw_denominator: int) -> dict[str, Any]:
    clusters = {
        row["s2_cluster_id"]
        for row in rows
        if row.get("eligibility_tier") == "E0"
        and row.get("stability_tier") == "H0"
        and row.get("novelty_tier") == "N1"
        and row.get("s2_cluster_id")
    }
    return {"sun_cluster_count": len(clusters), "sun_raw_yield": safe_rate(len(clusters), raw_denominator)}


def bootstrap_cluster_rate(
    rows: Sequence[Mapping[str, Any]],
    predicate: Callable[[Mapping[str, Any]], bool],
    *,
    replicates: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | None]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        group = str(row.get("s2_cluster_id") or row.get("leakage_group_id") or row["candidate_id"])
        buckets[group].append(row)
    groups = sorted(buckets)
    if not groups:
        return {"replicates": 0, "lower": None, "upper": None}
    rng = random.Random(seed)
    values = []
    for _ in range(replicates):
        sampled = [rng.choice(groups) for _ in groups]
        sample_rows = [row for group in sampled for row in buckets[group]]
        values.append(sum(predicate(row) for row in sample_rows) / len(sample_rows))
    return {
        "replicates": replicates,
        "lower": float(np.percentile(values, 2.5)),
        "upper": float(np.percentile(values, 97.5)),
    }


def summarize_experiment(key: str) -> dict[str, Any]:
    metrics_dir = METRICS_ROOT / key
    preference_dir = PREFERENCE_ROOT / key
    dpo_dir = DPO_EXP_ROOT / key
    required = [
        metrics_dir / "prepare_candidates_summary.json",
        metrics_dir / "candidate_metrics_all.jsonl",
        metrics_dir / "scale_and_thresholds.json",
        preference_dir / "pair_statistics.json",
        dpo_dir / "_SUCCESS.json",
        dpo_dir / "heldout_evaluation" / "heldout_summary.json",
        metrics_dir / "s2_clusters.jsonl",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"experiment": key, "status": "incomplete", "missing": missing}
    prepare = read_json(required[0])
    rows = list(read_jsonl(required[1]))
    clusters = list(read_jsonl(metrics_dir / "s2_clusters.jsonl"))
    scales = read_json(required[2])
    pairs = read_json(required[3])
    dpo = read_json(required[4])
    heldout = read_json(required[5])
    raw = int(prepare["num_raw_generation"])
    valid = [row for row in rows if row.get("metrics_valid")]
    result = {
        "experiment": key,
        "status": "complete",
        "raw_denominator": raw,
        "candidate_rows": len(rows),
        "s1_available": sum(bool(row.get("s1_available")) for row in rows),
        "s1_geometry_valid": sum(bool(row.get("s1_geometry_valid")) for row in rows),
        "relax_success": sum(bool(row.get("relax_success")) for row in rows),
        "e0_count": sum(row.get("eligibility_tier") == "E0" for row in rows),
        "h0_count": sum(row.get("stability_tier") == "H0" for row in rows),
        "h01_count": sum(row.get("stability_tier") in {"H0", "H1"} for row in rows),
        "n1_count": sum(row.get("novelty_tier") == "N1" for row in rows),
        "s2_cluster_count": len(clusters),
        "singleton_cluster_count": sum(len(row.get("members", [])) == 1 for row in clusters),
        "c01": distribution([float(row["c01"]) for row in valid]),
        "c12": distribution([float(row["c12"]) for row in valid]),
        "dx01_A": distribution([float(row["c01_raw"]["dX"]) for row in valid]),
        "dg01": distribution([float(row["c01_raw"]["dG"]) for row in valid]),
        "dx12_A": distribution([float(row["c12_raw"]["dX"]) for row in valid]),
        "dg12": distribution([float(row["c12_raw"]["dG"]) for row in valid]),
        "pair_statistics": pairs,
        "dpo": {"training": dpo, "heldout": heldout},
        "scale_and_thresholds": scales,
    }
    for field in ("s1_available", "s1_geometry_valid", "relax_success", "e0_count", "h0_count", "h01_count", "n1_count"):
        result[field.replace("_count", "") + "_raw_rate"] = safe_rate(int(result[field]), raw)
    result.update(sun_raw_yield(rows, raw))
    tau = float(scales["thresholds"]["tau01"])
    result["low_repair_raw_yield"] = safe_rate(
        sum(row.get("eligibility_tier") == "E0" and row.get("c01", float("inf")) <= tau for row in rows),
        raw,
    )
    result["e0_cluster_bootstrap"] = bootstrap_cluster_rate(rows, lambda row: row.get("eligibility_tier") == "E0")
    return result


def common_analysis_scale(all_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, float]:
    fields = {"x01": ("c01_raw", "dX"), "g01": ("c01_raw", "dG"), "x12": ("c12_raw", "dX"), "g12": ("c12_raw", "dG")}
    result = {}
    for name, (record_field, value_field) in fields.items():
        values = [
            float(row[record_field][value_field])
            for rows in all_rows.values()
            for row in rows
            if row.get("metrics_valid")
        ]
        if not values:
            raise RuntimeError(f"共同分析尺度 {name} 没有有效值")
        result[name] = float(np.percentile(values, 95))
    return result


def analyze(output_dir: Path | str = DPO_EXP_ROOT / "comparison") -> dict[str, Any]:
    output = Path(output_dir)
    summaries = [summarize_experiment(key) for key in EXPERIMENTS]
    complete = all(row["status"] == "complete" for row in summaries)
    report: dict[str, Any] = {
        "schema_version": "scafvpa_three_experiment_comparison_v1",
        "status": "complete" if complete else "incomplete",
        "experiments": summaries,
        "结论边界": [
            "三组各自标准化 C01/C12 只适合组内解释；横向比较优先使用原始 dX/dG。",
            "held-out preference accuracy 不证明 DPO 后新生成晶体的物理质量提高。",
            "每组只有一个 DPO seed，不能据此估计训练随机性。",
        ],
    }
    if complete:
        all_rows = {key: list(read_jsonl(METRICS_ROOT / key / "candidate_metrics_all.jsonl")) for key in EXPERIMENTS}
        report["common_analysis_scale"] = common_analysis_scale(all_rows)
        write_json_atomic(output / "common_analysis_scale.json", report["common_analysis_scale"])
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "report.json", report)
    flat = []
    for row in summaries:
        flat.append(
            {
                "experiment": row["experiment"],
                "status": row["status"],
                "raw_denominator": row.get("raw_denominator"),
                "e0_raw_rate": row.get("e0_raw_rate"),
                "relax_success_raw_rate": row.get("relax_success_raw_rate"),
                "h0_raw_rate": row.get("h0_raw_rate"),
                "n1_raw_rate": row.get("n1_raw_rate"),
                "sun_raw_yield": row.get("sun_raw_yield"),
                "low_repair_raw_yield": row.get("low_repair_raw_yield"),
            }
        )
    write_csv_atomic(output / "candidate_comparison.csv", flat, list(flat[0]))
    cluster_flat = [
        {
            "experiment": row["experiment"],
            "status": row["status"],
            "s2_cluster_count": row.get("s2_cluster_count"),
            "singleton_cluster_count": row.get("singleton_cluster_count"),
            "sun_cluster_count": row.get("sun_cluster_count"),
            "sun_raw_yield": row.get("sun_raw_yield"),
        }
        for row in summaries
    ]
    pair_flat = [
        {
            "experiment": row["experiment"],
            "status": row["status"],
            "num_candidate_edges": (row.get("pair_statistics") or {}).get("num_candidate_edges"),
            "num_selected": (row.get("pair_statistics") or {}).get("num_selected"),
            "num_train": (row.get("pair_statistics") or {}).get("num_train"),
            "num_validation": (row.get("pair_statistics") or {}).get("num_validation"),
        }
        for row in summaries
    ]
    dpo_flat = [
        {
            "experiment": row["experiment"],
            "status": row["status"],
            "policy_preference_accuracy": ((row.get("dpo") or {}).get("heldout") or {}).get("policy_preference_accuracy"),
            "reference_preference_accuracy": ((row.get("dpo") or {}).get("heldout") or {}).get("reference_preference_accuracy"),
            "preference_accuracy_delta": ((row.get("dpo") or {}).get("heldout") or {}).get("preference_accuracy_delta"),
            "policy_mean_logp_margin": ((row.get("dpo") or {}).get("heldout") or {}).get("policy_mean_logp_margin"),
            "reference_mean_logp_margin": ((row.get("dpo") or {}).get("heldout") or {}).get("reference_mean_logp_margin"),
            "mean_logp_margin_delta": ((row.get("dpo") or {}).get("heldout") or {}).get("mean_logp_margin_delta"),
        }
        for row in summaries
    ]
    write_csv_atomic(output / "cluster_comparison.csv", cluster_flat, list(cluster_flat[0]))
    write_csv_atomic(output / "pair_comparison.csv", pair_flat, list(pair_flat[0]))
    write_csv_atomic(output / "dpo_comparison.csv", dpo_flat, list(dpo_flat[0]))
    write_json_atomic(
        output / "bootstrap_intervals.json",
        {row["experiment"]: row.get("e0_cluster_bootstrap") for row in summaries},
    )
    markdown = [
        "# 三组 Preference Data 与 DPO 实验比较",
        "",
        f"总体状态：`{report['status']}`",
        "",
        "| 实验 | E0/raw | CHGNet收敛/raw | H0/raw | N1/raw | SUN/raw |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in flat:
        def show(value: Any) -> str:
            return "NA" if value is None else f"{float(value):.6f}"
        markdown.append(f"| {row['experiment']} | {show(row['e0_raw_rate'])} | {show(row['relax_success_raw_rate'])} | {show(row['h0_raw_rate'])} | {show(row['n1_raw_rate'])} | {show(row['sun_raw_yield'])} |")
    markdown.extend(["", "注意：held-out preference 指标不等价于新生成晶体物理质量。"])
    write_text_atomic(output / "report.md", "\n".join(markdown) + "\n")
    if complete:
        write_json_atomic(output / "_SUCCESS.json", {"status": "success"})
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="汇总三组 ScafVPA preference data 与 DPO 结果")
    parser.add_argument("--output-dir", type=Path, default=Path("/yourpath"), help="三组 adapter-native DPO 比较输出目录")
    args = parser.parse_args()
    print(json.dumps(analyze(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
