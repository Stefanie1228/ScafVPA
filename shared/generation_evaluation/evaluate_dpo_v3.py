"""Fixed held-out evaluation for ScafVPA RTMP_V3 preference pairs.

V3 intentionally reuses the verified V2 completion-log-probability helper.
Only artifact schemas and names change; this prevents a held-out metric change
from being confused with an RTMP_V2-to-V3 mining improvement.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np

from shared.runtime_support.dpo_candidate_io import file_fingerprint, stable_json_sha256, write_json_atomic, write_jsonl_atomic
from shared.dpo_policy_optimization.dpo_v2_runtime import heldout_pair_margin_v2, trl_loss_source_contract
from shared.dpo_policy_optimization.load_dpo_model import ADAPTER_NATIVE_REFERENCE, load_dpo_model, load_sft_policy
from shared.generation_evaluation.margin_preflight_v3 import load_bound_validation_v3, preflight_margin_validation_v3


def _evaluate_model_v3(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], prefix: str
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        margin = heldout_pair_margin_v2(model, tokenizer, row)
        output.append({
            f"{prefix}_chosen_sequence_logp_sum": margin["chosen_sequence_logp_sum"],
            f"{prefix}_rejected_sequence_logp_sum": margin["rejected_sequence_logp_sum"],
            f"{prefix}_sequence_logp_margin": margin["sequence_logp_margin"],
            f"{prefix}_chosen_per_token_mean_logp": margin["chosen_per_token_mean_logp"],
            f"{prefix}_rejected_per_token_mean_logp": margin["rejected_per_token_mean_logp"],
            f"{prefix}_pairwise_correct": margin["sequence_logp_margin"] > 0,
        })
    return output


def evaluate_v3(
    *,
    adapter_path: Path,
    validation_jsonl: Path,
    validation_sidecar_jsonl: Path,
    output_dir: Path,
    reference_path: Path = ADAPTER_NATIVE_REFERENCE,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # A failed rerun must never leave a previous success marker that can be
    # mistaken for the current result.  The new marker is written last.
    success_path = output_dir / "_SUCCESS.json"
    if success_path.is_file():
        success_path.unlink()
    # The GPU entry point repeats the CPU preflight so an input changed between
    # shell precheck and model loading cannot silently enter the margin result.
    preflight = preflight_margin_validation_v3(
        adapter_path=adapter_path,
        validation_jsonl=validation_jsonl,
        validation_sidecar_jsonl=validation_sidecar_jsonl,
        reference_path=reference_path,
        output_dir=output_dir,
    )
    rows, sidecars = load_bound_validation_v3(validation_jsonl, validation_sidecar_jsonl)
    if file_fingerprint(validation_jsonl)["sha256"] != preflight["inputs"]["validation"]["sha256"]:
        raise RuntimeError("validation JSONL changed after margin preflight")
    if file_fingerprint(validation_sidecar_jsonl)["sha256"] != preflight["inputs"]["validation_sidecar"]["sha256"]:
        raise RuntimeError("validation sidecar changed after margin preflight")
    trl_contract = trl_loss_source_contract()
    dpo_model, dpo_tokenizer, dpo_load_audit = load_dpo_model(adapter_path, reference_path=reference_path)
    dpo_results = _evaluate_model_v3(dpo_model, dpo_tokenizer, rows, "dpo_policy")
    del dpo_model
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    sft_model, sft_tokenizer, sft_provenance = load_sft_policy(
        reference_path=reference_path, is_trainable=False, device_map="auto"
    )
    if len(sft_tokenizer) != len(dpo_tokenizer):
        raise RuntimeError("DPO and SFT tokenizer vocab sizes differ")
    sft_results = _evaluate_model_v3(sft_model, sft_tokenizer, rows, "sft_policy")
    del sft_model
    gc.collect()
    torch.cuda.empty_cache()

    reference_state_sha256 = stable_json_sha256(sft_provenance["reference"])
    output_rows = []
    for index, (sidecar, dpo, sft) in enumerate(zip(sidecars, dpo_results, sft_results)):
        output_rows.append({
            "row_index": index,
            "pair_id": sidecar["pair_id"],
            "pair_content_key": sidecar["pair_content_key"],
            "signal_type": sidecar.get("signal_type"),
            "matching_level": sidecar.get("matching_level"),
            "repair_channel": sidecar.get("repair_channel"),
            "delta_c01": sidecar.get("delta_c01"),
            **sft,
            **dpo,
            "reference_policy_sequence_logp_margin": sft["sft_policy_sequence_logp_margin"],
            "reference_policy_pairwise_correct": sft["sft_policy_pairwise_correct"],
            "reference_and_sft_same_state_sha256": True,
            "reference_state_sha256": reference_state_sha256,
            "sft_state_sha256": reference_state_sha256,
            "dpo_minus_sft_margin_improvement": (
                dpo["dpo_policy_sequence_logp_margin"] - sft["sft_policy_sequence_logp_margin"]
            ),
        })
    count = len(output_rows)
    def stratified(field: str) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in output_rows:
            groups.setdefault(str(row.get(field)), []).append(row)
        return {
            key: {
                "num_pairs": len(values),
                "sft_pairwise_accuracy": sum(item["sft_policy_pairwise_correct"] for item in values) / len(values),
                "dpo_pairwise_accuracy": sum(item["dpo_policy_pairwise_correct"] for item in values) / len(values),
                "mean_margin_improvement": sum(item["dpo_minus_sft_margin_improvement"] for item in values) / len(values),
            }
            for key, values in sorted(groups.items())
        }

    delta_values = np.asarray([float(row["delta_c01"]) for row in output_rows], dtype=float)
    delta_bins = np.percentile(delta_values, [0, 25, 50, 75, 100], method="linear").tolist()
    for row in output_rows:
        row["delta_c01_quartile_bin"] = int(np.searchsorted(delta_bins[1:-1], float(row["delta_c01"]), side="right"))
    summary = {
        "schema": "scafvpa_heldout_summary_v3",
        "contract_version": "v3",
        "num_pairs": count,
        "primary_reduction": "completion sequence log-probability sum including EOS; prompt and padding excluded",
        "sft_policy_pairwise_accuracy": sum(row["sft_policy_pairwise_correct"] for row in output_rows) / count,
        "reference_policy_pairwise_accuracy": sum(row["reference_policy_pairwise_correct"] for row in output_rows) / count,
        "dpo_policy_pairwise_accuracy": sum(row["dpo_policy_pairwise_correct"] for row in output_rows) / count,
        "mean_margin_improvement": sum(row["dpo_minus_sft_margin_improvement"] for row in output_rows) / count,
        "stratified": {
            "signal_type": stratified("signal_type"),
            "matching_level": stratified("matching_level"),
            "repair_channel": stratified("repair_channel"),
            "delta_c01_quartile": stratified("delta_c01_quartile_bin"),
            "delta_c01_bin_edges": delta_bins,
        },
        "reference_and_sft_same_state_sha256": True,
        "reference_state_sha256": reference_state_sha256,
        "sft_state_sha256": reference_state_sha256,
        "trl_loss_source_contract": trl_contract,
        "dpo_load_audit": dpo_load_audit,
        "sft_provenance": sft_provenance,
        "inputs": {
            "validation": preflight["inputs"]["validation"],
            "sidecar": preflight["inputs"]["validation_sidecar"],
        },
        "margin_runtime_preflight_sha256": preflight["scientific_content_sha256"],
        "margin_runtime_sources_sha256": preflight["runtime_sources"]["runtime_sources_sha256"],
        "interpretation_boundary": "Held-out preference ranking is not fresh physical C01/C12 evidence.",
    }
    metrics_path = output_dir / "heldout_pair_metrics_v3.jsonl"
    summary_path = output_dir / "heldout_summary_v3.json"
    write_jsonl_atomic(metrics_path, output_rows)
    write_json_atomic(summary_path, summary)
    success = {
        "schema": "scafvpa_margin_validation_success_v3",
        "status": "success",
        "num_pairs": count,
        "margin_runtime_preflight_sha256": preflight["scientific_content_sha256"],
        "pair_metrics": file_fingerprint(metrics_path),
        "summary": file_fingerprint(summary_path),
    }
    success["scientific_content_sha256"] = stable_json_sha256(success)
    write_json_atomic(success_path, success)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ScafVPA DPO V3 held-out pairs")
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--validation-sidecar-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-path", type=Path, default=ADAPTER_NATIVE_REFERENCE)
    args = parser.parse_args()
    print(json.dumps(evaluate_v3(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
