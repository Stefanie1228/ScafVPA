"""64-bin Origin-only RTMP_V3 preparation pipeline.

This module reuses the established V3 mathematical kernels while keeping all
64-bin state, audits, recall review and golden data separate from historical
three-group V3 outputs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import read_json, read_jsonl, stable_json_sha256, write_json_atomic, write_jsonl_atomic
from shared.repair_metrics.dpo_v2_metrics import combined_c_metric_v2
from diffusion.preference_mining.dpo_v3_64bin_origin_contracts import DIFFUSION_STEPS_64BIN_ORIGIN, EXPECTED_ROLLOUT_SIZE_64BIN_ORIGIN, FROZEN_RECALL_MODE_64BIN_ORIGIN, PAIR_CONFIG_64BIN_ORIGIN_SHA256, RECALL_CONFIG_64BIN_ORIGIN, RECALL_CONFIG_64BIN_ORIGIN_SHA256, V3_64BIN_ORIGIN_EXPERIMENT, V3_64BIN_ORIGIN_PATHS, source_paths_64bin_origin
from shared.runtime_support.dpo_v3_audits import element_balance_audit_v3, export_gate_v3, nuisance_audit_v3, overlap_audit_v3, preference_statistics_v3
from shared.rtmp_preference_mining.dpo_v3_evaluation import deterministic_stratified_group_split_v3, evaluation_cluster_records_v3, fit_group_scalers_v3, freeze_preference_thresholds_v3, repair_tier_v3
from shared.runtime_support.dpo_v3_golden import approve_and_verify_golden_v3, build_golden_pending_v3, jsonl_artifact_snapshot_v3, verify_complete_formal_pair_replay_v3, verify_golden_outputs_v3, verify_golden_v3
from shared.rtmp_preference_mining.dpo_v3_preferences import candidate_pair_keys_v3, evaluate_candidate_pair_v3, export_dpo_and_sidecar_v3, materialize_edge_sqlite_v3, read_edge_sqlite_v3, select_edges_v3
from shared.runtime_support.dpo_v3_source_import import SourceContractError, assert_source_group_complete, candidate_source_projection, capture_file_snapshot, verify_file_snapshot
from shared.runtime_support.scafvpa_64bin_contract import ADAPTER_NATIVE_REFERENCE, MATERIALIZATION_ROOT, validate_64bin_sft_assets


RECALL_APPROVAL_TOKEN_64BIN_ORIGIN = "APPROVE_SCAF_V3_64BIN_ORIGIN_RECALL"
MANUAL_REVIEW_TOKEN_64BIN_ORIGIN = "APPROVE_SCAF_V3_64BIN_ORIGIN_MANUAL_REVIEW"
GOLDEN_APPROVAL_TOKEN_64BIN_ORIGIN = "APPROVE_SCAF_V3_64BIN_ORIGIN_GOLDEN"

IMPLEMENTATION_FILES_64BIN_ORIGIN = (
    'diffusion/preference_mining/dpo_v3_64bin_origin_contracts.py', 'diffusion/preference_mining/dpo_v3_64bin_origin.py', 'shared/runtime_support/scafvpa_64bin_contract.py',
    'shared/runtime_support/dpo_candidate_io.py', 'shared/repair_metrics/dpo_v2_metrics.py', 'shared/rtmp_preference_mining/dpo_v2_evaluation.py', 'shared/rtmp_preference_mining/dpo_v2_preferences.py',
    'shared/rtmp_preference_mining/dpo_v3_contracts.py', 'shared/runtime_support/dpo_v3_source_import.py', 'shared/rtmp_preference_mining/dpo_v3_evaluation.py', 'shared/rtmp_preference_mining/dpo_v3_preferences.py',
    'shared/runtime_support/dpo_v3_audits.py', 'shared/runtime_support/dpo_v3_golden.py', 'shared/dpo_policy_optimization/dpo_v2_runtime.py', 'shared/llm_sampling/dpo_tokenizer_contract.py',
    'shared/dpo_policy_optimization/load_dpo_model.py', 'shared/dpo_policy_optimization/prepare_adapter_native_reference.py',
)


def _paths() -> dict[str, Path]:
    return {
        "source": V3_64BIN_ORIGIN_PATHS.source,
        "metrics": V3_64BIN_ORIGIN_PATHS.metrics,
        "preference": V3_64BIN_ORIGIN_PATHS.preference,
        "contracts": V3_64BIN_ORIGIN_PATHS.contracts,
        "golden": V3_64BIN_ORIGIN_PATHS.golden,
    }


def _rows(path: Path) -> list[dict[str, Any]]:
    return [dict(row) for row in read_jsonl(path)]


def _unique_by_id(rows: Sequence[Mapping[str, Any]], *, label: str) -> dict[str, Mapping[str, Any]]:
    output = {str(row.get("candidate_id", "")): row for row in rows}
    if "" in output or len(output) != len(rows):
        raise SourceContractError(f"64-bin Origin-only {label} has missing or duplicate candidate_id")
    return output


def _manifest_hash(payload: Mapping[str, Any], field: str) -> str:
    return stable_json_sha256({key: value for key, value in payload.items() if key != field})


def _freeze_implementation_manifest() -> dict[str, Any]:
    code_root = Path("/yourpath")
    records = [{"relative_path": name, **capture_file_snapshot(code_root / name)} for name in IMPLEMENTATION_FILES_64BIN_ORIGIN]
    manifest = {
        "schema": "scafvpa_64bin_origin_implementation_manifest_v1",
        "files": records,
        "implementation_sha256": stable_json_sha256([
            {"relative_path": row["relative_path"], "byte_count": row["byte_count"], "sha256": row["sha256"]}
            for row in records
        ]),
    }
    write_json_atomic(_paths()["contracts"] / "implementation_manifest_64bin_origin_v3.json", manifest)
    return manifest


def _verify_implementation_manifest() -> dict[str, Any]:
    path = _paths()["contracts"] / "implementation_manifest_64bin_origin_v3.json"
    if not path.is_file():
        raise RuntimeError("verify-source-64bin-origin-v3 must run before this command")
    manifest = read_json(path)
    for record in manifest.get("files", []):
        verify_file_snapshot(record["path"], record)
    observed = stable_json_sha256([
        {"relative_path": row["relative_path"], "byte_count": row["byte_count"], "sha256": row["sha256"]}
        for row in manifest["files"]
    ])
    if observed != manifest.get("implementation_sha256"):
        raise RuntimeError("64-bin Origin-only implementation manifest hash mismatch")
    return manifest


def _validate_materialized_audit(audit: Mapping[str, Any], source: Mapping[str, Path]) -> None:
    if audit.get("schema") != "scafvpa_64bin_candidate_materialization_audit_v1" or audit.get("status") != "success":
        raise SourceContractError("64-bin materialization audit is not successful")
    if audit.get("experiment") != V3_64BIN_ORIGIN_EXPERIMENT:
        raise SourceContractError("64-bin materialization audit is not Origin D7")
    if Path(str(audit.get("output_root", ""))) != MATERIALIZATION_ROOT:
        raise SourceContractError("64-bin materialization audit points to a different output root")
    bins = audit.get("sft_asset_contract", {}).get("bin_counts")
    if bins != {"coord_bins": 64, "ratio_bins": 16, "volume_bins": 32}:
        raise SourceContractError("64-bin materialization audit has the wrong codec bins")
    lineage = audit.get("upstream_lineage", {})
    if lineage.get("expected_rows") != EXPECTED_ROLLOUT_SIZE_64BIN_ORIGIN:
        raise SourceContractError("64-bin materialization audit does not bind exactly 10,000 samples")
    if lineage.get("diffusion", {}).get("diff_steps") != DIFFUSION_STEPS_64BIN_ORIGIN:
        raise SourceContractError(
            "64-bin materialization audit has a different Diffusion step: "
            f"expected={DIFFUSION_STEPS_64BIN_ORIGIN}, "
            f"observed={lineage.get('diffusion', {}).get('diff_steps')}"
        )
    outputs = audit.get("outputs", {})
    audit_names = {
        "raw_metrics": "raw_metrics_v2.jsonl",
        "prescaler_metrics": "candidate_metrics_prescaler_64bin.jsonl",
        "projection": "candidate_projection_64bin.jsonl",
    }
    for role, name in audit_names.items():
        expected = outputs.get(name)
        observed = capture_file_snapshot(source[role])
        if not isinstance(expected, Mapping) or expected.get("bytes") != observed["byte_count"] or expected.get("sha256") != observed["sha256"]:
            raise SourceContractError(f"64-bin materialization audit does not bind current {name}")


def verify_source() -> dict[str, Any]:
    """Create the independent Origin-only source snapshot from prescaler data."""

    assets = validate_64bin_sft_assets()
    source = source_paths_64bin_origin()
    missing = [str(path) for path in source.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"64-bin Origin-only source is incomplete: {missing}")
    audit = read_json(source["lineage_audit"])
    _validate_materialized_audit(audit, source)
    raw, prescaler, projection = (_rows(source[key]) for key in ("raw_metrics", "prescaler_metrics", "projection"))
    raw_by_id, prescaler_by_id, projection_by_id = (
        _unique_by_id(rows, label=label) for rows, label in ((raw, "raw metrics"), (prescaler, "prescaler metrics"), (projection, "projection"))
    )
    if set(raw_by_id) != set(prescaler_by_id) or set(prescaler_by_id) != set(projection_by_id):
        raise SourceContractError("64-bin raw/prescaler/projection candidate universes differ")
    if len(prescaler) != EXPECTED_ROLLOUT_SIZE_64BIN_ORIGIN:
        raise SourceContractError(f"64-bin Origin-only source must contain 10,000 rows, observed {len(prescaler)}")
    for candidate_id, row in prescaler_by_id.items():
        if row.get("experiment") != V3_64BIN_ORIGIN_EXPERIMENT:
            raise SourceContractError(f"64-bin source has foreign experiment row: {candidate_id}")
        if row.get("scaler_status") != "not_fitted_by_request":
            raise SourceContractError(f"64-bin source is not prescaler-only: {candidate_id}")
        if row.get("c01_normalized_valid") is not False or row.get("c12_normalized_valid") is not False:
            raise SourceContractError(f"64-bin source already contains fitted C01/C12 values: {candidate_id}")
        projected = projection_by_id[candidate_id]
        for field in ("dX01", "dG01", "dX12", "dG12", "c01_raw_computable", "c12_raw_computable", "strict_relax_success", "s2_structure"):
            if stable_json_sha256(row.get(field)) != stable_json_sha256(projected.get(field)):
                raise SourceContractError(f"64-bin source projection disagrees with prescaler field {field}: {candidate_id}")
    raw_ids = {str(row.get("raw_generation_id", "")) for row in prescaler}
    if "" in raw_ids or len(raw_ids) != EXPECTED_ROLLOUT_SIZE_64BIN_ORIGIN:
        raise SourceContractError("64-bin source does not have one non-empty raw_generation_id per candidate")
    raw_metric_audit = assert_source_group_complete(
        prescaler, experiment=V3_64BIN_ORIGIN_EXPERIMENT, expected_raw_generation_ids=raw_ids,
    )
    processing_hashes = {str(row.get("processing_contract_sha256", "")) for row in prescaler}
    if "" in processing_hashes or len(processing_hashes) != 1:
        raise SourceContractError("64-bin source has missing or inconsistent processing contracts")
    projected_rows = []
    for row in prescaler:
        item = candidate_source_projection(row)
        for field in ("scaler_status", "c01_normalized_valid", "c12_normalized_valid", "normalized_metrics_valid"):
            item.pop(field, None)
        item["source_projection_schema"] = "scafvpa_64bin_origin_prescaler_projection_v1"
        projected_rows.append(item)
    projected_rows.sort(key=lambda row: str(row["candidate_id"]))
    fingerprints = {name: capture_file_snapshot(path) for name, path in source.items()}
    implementation = _freeze_implementation_manifest()
    manifest = {
        "schema": "scafvpa_64bin_origin_source_audit_v1",
        "experiment": V3_64BIN_ORIGIN_EXPERIMENT,
        "experiments": list((V3_64BIN_ORIGIN_EXPERIMENT,)),
        "three_group_shared_mode_required": False,
        "source_root": str(MATERIALIZATION_ROOT),
        "candidate_count": len(projected_rows),
        "raw_generation_count": len(raw_ids),
        "processing_contract_sha256": next(iter(processing_hashes)),
        "materialization_audit_sha256": audit.get("scientific_content_sha256"),
        "raw_metric_source_audit": raw_metric_audit,
        "64bin_sft_asset_contract": assets,
        "source_files": fingerprints,
        "implementation_sha256": implementation["implementation_sha256"],
        "source_integrity_pass": True,
    }
    manifest["source_audit_sha256"] = _manifest_hash(manifest, "source_audit_sha256")
    root = _paths()["source"]
    write_jsonl_atomic(root / "candidate_raw_projection_64bin_origin_v3.jsonl", projected_rows)
    write_json_atomic(root / "source_audit_64bin_origin_v3.json", manifest)
    write_json_atomic(_paths()["contracts"] / "pair_config_historical_v3_binding.json", {
        "historical_pair_config_sha256": PAIR_CONFIG_64BIN_ORIGIN_SHA256,
        "unchanged_numeric_matching_rules": True,
    })
    write_json_atomic(_paths()["contracts"] / "recall_config_64bin_origin.json", {
        **RECALL_CONFIG_64BIN_ORIGIN,
        "recall_config_sha256": RECALL_CONFIG_64BIN_ORIGIN_SHA256,
    })
    return manifest


def build_split() -> dict[str, Any]:
    _verify_implementation_manifest()
    source_root, metrics_root = _paths()["source"], _paths()["metrics"]
    rows = _rows(source_root / "candidate_raw_projection_64bin_origin_v3.jsonl")
    mapping = {str(row["candidate_id"]): str(row.get("leakage_group_id", "")) for row in rows}
    if "" in mapping.values():
        raise SourceContractError("64-bin Origin-only split requires a leakage_group_id for every candidate")
    assignments, manifest = deterministic_stratified_group_split_v3(rows, mapping, validation_fraction=0.20, seed=42)
    source_audit = read_json(source_root / "source_audit_64bin_origin_v3.json")
    manifest.update({
        "experiment": V3_64BIN_ORIGIN_EXPERIMENT,
        "split_scope": "64bin_origin_only",
        "source_audit_sha256": source_audit["source_audit_sha256"],
        "leakage_union_source": "64-bin materialization leakage groups; V3 stratified split recomputed",
    })
    manifest["split_manifest_sha256"] = _manifest_hash(manifest, "split_manifest_sha256")
    split_rows = []
    for row in rows:
        item = dict(row)
        item["group_split"] = assignments[mapping[str(item["candidate_id"])]]
        split_rows.append(item)
    write_jsonl_atomic(metrics_root / "candidate_split_64bin_origin_v3.jsonl", split_rows)
    write_json_atomic(metrics_root / "split_manifest_64bin_origin_v3.json", manifest)
    return manifest


def fit_finalize_and_freeze_thresholds() -> dict[str, Any]:
    _verify_implementation_manifest()
    root = _paths()["metrics"]
    split_rows = _rows(root / "candidate_split_64bin_origin_v3.jsonl")
    scaler = fit_group_scalers_v3(split_rows, experiment=V3_64BIN_ORIGIN_EXPERIMENT)
    scaler["split_manifest_sha256"] = read_json(root / "split_manifest_64bin_origin_v3.json")["split_manifest_sha256"]
    scaler["group_scaler_contract_sha256"] = _manifest_hash(scaler, "group_scaler_contract_sha256")
    write_json_atomic(root / "group_scaler_contract_64bin_origin_v3.json", scaler)
    from shared.rtmp_preference_mining.dpo_v2_evaluation import audit_execution_failure_v2, execution_tier_v2, validate_execution_failure_audit_v2

    output = []
    for source in split_rows:
        row = dict(source)
        row["c01_normalized_valid"] = False
        row["c12_normalized_valid"] = False
        if row.get("c01_raw_computable") and row.get("dX01") is not None and row.get("dG01") is not None:
            row["c01"] = combined_c_metric_v2({"dX": row["dX01"], "dG": row["dG01"]}, displacement_scale=scaler["components"]["dX01"], gram_scale=scaler["components"]["dG01"])
            row["c01_normalized_valid"] = math.isfinite(row["c01"])
        if row.get("strict_relax_success") and row.get("c12_raw_computable") and row.get("dX12") is not None and row.get("dG12") is not None:
            row["c12"] = combined_c_metric_v2({"dX": row["dX12"], "dG": row["dG12"]}, displacement_scale=scaler["components"]["dX12"], gram_scale=scaler["components"]["dG12"])
            row["c12_normalized_valid"] = math.isfinite(row["c12"])
        row["normalized_metrics_valid"] = bool(row["c01_normalized_valid"] and row["c12_normalized_valid"])
        row["execution_tier"] = execution_tier_v2(row)
        row.update(audit_execution_failure_v2(row, row["execution_tier"]))
        validate_execution_failure_audit_v2(row)
        row["evaluation_complete"] = bool(row.get("mixed_proxy_valid") and row.get("novelty_valid"))
        row["group_scaler_contract_sha256"] = scaler["group_scaler_contract_sha256"]
        output.append(row)
    clustered, cluster_manifest, clusters = evaluation_cluster_records_v3(output)
    write_jsonl_atomic(root / "candidate_metrics_64bin_origin_v3.jsonl", clustered)
    write_json_atomic(root / "evaluation_cluster_manifest_64bin_origin_v3.json", cluster_manifest)
    write_jsonl_atomic(root / "evaluation_clusters_64bin_origin_v3.jsonl", clusters)
    preference = freeze_preference_thresholds_v3(clustered, experiment=V3_64BIN_ORIGIN_EXPERIMENT)
    counts = Counter()
    for row in clustered:
        row["repair_tier"] = repair_tier_v3(float(row["c01"]), preference) if row.get("core_candidate_eligible") else None
        if row["repair_tier"]:
            counts[row["repair_tier"]] += 1
    preference["repair_tiers"]["counts"] = dict(counts)
    preference["disabled_repair_channels"] = [
        channel for channel in ("R0->R0", "R0->R1", "R0->R2", "R1->R1", "R1->R2", "R2->R2")
        if not counts[channel.split("->")[0]] or not counts[channel.split("->")[1]]
    ]
    preference["repair_tier_degenerate"] = float(preference["repair_tiers"]["q25"]) >= float(preference["repair_tiers"]["q75"])
    preference["group_preference_contract_sha256"] = _manifest_hash(preference, "group_preference_contract_sha256")
    write_json_atomic(root / "group_preference_contract_64bin_origin_v3.json", preference)
    write_jsonl_atomic(root / "candidate_metrics_with_repair_tier_64bin_origin_v3.jsonl", clustered)
    return {
        "experiment": V3_64BIN_ORIGIN_EXPERIMENT,
        "num_records": len(clustered),
        "num_core": sum(bool(row["core_candidate_eligible"]) for row in clustered),
        "scaler_contract_sha256": scaler["group_scaler_contract_sha256"],
        "preference_contract_sha256": preference["group_preference_contract_sha256"],
        "evaluation_cluster_manifest_sha256": cluster_manifest["cluster_manifest_sha256"],
    }


def _edge_universe() -> tuple[Any, dict[str, Any], list[dict[str, Any]], Mapping[str, Any], str]:
    root = _paths()["metrics"]
    rows = _rows(root / "candidate_metrics_with_repair_tier_64bin_origin_v3.jsonl")
    preference = read_json(root / "group_preference_contract_64bin_origin_v3.json")
    group_hash = stable_json_sha256({
        "schema": "scafvpa_64bin_origin_group_mining_contract_v1",
        "experiment": V3_64BIN_ORIGIN_EXPERIMENT,
        "scaler": read_json(root / "group_scaler_contract_64bin_origin_v3.json")["group_scaler_contract_sha256"],
        "preference": preference["group_preference_contract_sha256"],
        "evaluation_cluster": read_json(root / "evaluation_cluster_manifest_64bin_origin_v3.json")["cluster_manifest_sha256"],
        "historical_pair_config": PAIR_CONFIG_64BIN_ORIGIN_SHA256,
        "origin_recall_config": RECALL_CONFIG_64BIN_ORIGIN_SHA256,
        "recall_mode": FROZEN_RECALL_MODE_64BIN_ORIGIN,
    })
    by_id = {str(row["candidate_id"]): row for row in rows}
    audit: dict[str, Any] = {
        "recalled": 0, "legal": 0,
        "reasons": {"train": Counter(), "validation": Counter()},
        "legal_signal_counts": {"train": Counter(), "validation": Counter()},
    }

    def scan() -> Any:
        for left_id, right_id in candidate_pair_keys_v3(rows, recall_mode=FROZEN_RECALL_MODE_64BIN_ORIGIN):
            edge, reason = evaluate_candidate_pair_v3(
                by_id[left_id], by_id[right_id], preference_contract=preference,
                recall_mode=FROZEN_RECALL_MODE_64BIN_ORIGIN, group_contract_sha256=group_hash,
            )
            split = str(by_id[left_id].get("group_split"))
            audit["recalled"] += 1
            audit["reasons"][split][reason] += 1
            if edge:
                audit["legal"] += 1
                audit["legal_signal_counts"][split][str(edge["signal_type"])] += 1
                yield edge

    return scan(), audit, rows, preference, group_hash


def _reasons(audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"split": split, "reason": reason, "count": int(count)} for split, values in audit["reasons"].items() for reason, count in sorted(values.items())]


def _dry_hash(report: Mapping[str, Any]) -> str:
    return stable_json_sha256({key: value for key, value in report.items() if key not in {"dry_run_report_sha256", "runtime_artifact_paths"}})


def _verify_dry_report(report: Mapping[str, Any]) -> None:
    if report.get("experiment") != V3_64BIN_ORIGIN_EXPERIMENT or report.get("recall_mode") != FROZEN_RECALL_MODE_64BIN_ORIGIN:
        raise RuntimeError("64-bin Origin-only dry-run report scope/mode mismatch")
    if report.get("dry_run_report_sha256") != _dry_hash(report):
        raise RuntimeError("64-bin Origin-only dry-run report hash mismatch")
    for role in ("candidate_metrics", "selected_edges"):
        binding = report.get("complete_artifacts", {}).get(role)
        path = report.get("runtime_artifact_paths", {}).get(role)
        if not isinstance(binding, Mapping) or not isinstance(path, str):
            raise RuntimeError(f"64-bin Origin-only dry-run lacks {role} binding")
        observed = jsonl_artifact_snapshot_v3(Path(path), role=role, expected_experiment=V3_64BIN_ORIGIN_EXPERIMENT)
        if observed != dict(binding):
            raise RuntimeError(f"64-bin Origin-only dry-run {role} changed")


def dry_run_preferences() -> dict[str, Any]:
    implementation = _verify_implementation_manifest()
    root = _paths()["preference"] / "dry_run" / FROZEN_RECALL_MODE_64BIN_ORIGIN
    candidate_path = _paths()["metrics"] / "candidate_metrics_with_repair_tier_64bin_origin_v3.jsonl"
    candidate_snapshot = jsonl_artifact_snapshot_v3(candidate_path, role="candidate_metrics", expected_experiment=V3_64BIN_ORIGIN_EXPERIMENT)
    edges, edge_audit, rows, _, group_hash = _edge_universe()
    sqlite = materialize_edge_sqlite_v3(root / "candidate_edges_64bin_origin_v3.sqlite", edges)
    authoritative, stream_hash = read_edge_sqlite_v3(root / "candidate_edges_64bin_origin_v3.sqlite")
    if sqlite["num_legal_edges"] != edge_audit["legal"] or sqlite["canonical_row_stream_sha256"] != stream_hash:
        raise RuntimeError("64-bin Origin-only edge materialization mismatch")
    selected, rejected = select_edges_v3(authoritative)
    selected_path = root / "selected_edges_64bin_origin_v3.jsonl"
    write_jsonl_atomic(root / "candidate_edges_64bin_origin_v3.jsonl", authoritative)
    write_jsonl_atomic(selected_path, selected)
    write_jsonl_atomic(root / "selection_rejected_64bin_origin_v3.jsonl", rejected)
    records = {str(row["candidate_id"]): row for row in rows}
    elements = sorted({element for row in rows for element in (row.get("composition") or {})})
    report = {
        "schema": "scafvpa_64bin_origin_preference_dry_run_v1",
        "experiment": V3_64BIN_ORIGIN_EXPERIMENT,
        "experiments": list((V3_64BIN_ORIGIN_EXPERIMENT,)),
        "three_group_shared_mode": False,
        "recall_mode": FROZEN_RECALL_MODE_64BIN_ORIGIN,
        "automatic_mode_switch_used": False,
        "edge_universe_exhausted": True,
        "reservoir_truncated": False,
        "recalled_candidate_pairs": edge_audit["recalled"], "legal_edges": edge_audit["legal"],
        "selected_train_pairs": sum(row["split"] == "train" for row in selected),
        "selected_validation_pairs": sum(row["split"] == "validation" for row in selected),
        "pair_count_hard_gate": False,
        "nuisance": nuisance_audit_v3(selected, records, supported_elements=elements),
        "element_balance": element_balance_audit_v3(selected, records),
        "overlap": overlap_audit_v3([row for row in selected if row["split"] == "train"], [row for row in selected if row["split"] == "validation"]),
        "preference_statistics": preference_statistics_v3(selected, rows, _reasons(edge_audit), rejected),
        "group_contract_sha256": group_hash, "edge_sqlite": sqlite,
        "implementation_sha256": implementation["implementation_sha256"],
        "complete_artifacts": {
            "candidate_metrics": candidate_snapshot,
            "selected_edges": jsonl_artifact_snapshot_v3(selected_path, role="selected_edges", expected_experiment=V3_64BIN_ORIGIN_EXPERIMENT),
        },
        "runtime_artifact_paths": {"candidate_metrics": str(candidate_path), "selected_edges": str(selected_path)},
    }
    report["dry_run_report_sha256"] = _dry_hash(report)
    write_json_atomic(root / "dry_run_report_64bin_origin_v3.json", report)
    return report


def freeze_recall_contract(*, review_token: str) -> dict[str, Any]:
    if review_token != RECALL_APPROVAL_TOKEN_64BIN_ORIGIN:
        raise PermissionError("explicit 64-bin Origin-only recall review token is required")
    implementation = _verify_implementation_manifest()
    report = read_json(_paths()["preference"] / "dry_run" / FROZEN_RECALL_MODE_64BIN_ORIGIN / "dry_run_report_64bin_origin_v3.json")
    _verify_dry_report(report)
    if report.get("implementation_sha256") != implementation["implementation_sha256"]:
        raise RuntimeError("64-bin Origin-only recall report uses a different implementation")
    contract = {
        "schema": "scafvpa_64bin_origin_recall_contract_v1", "experiment": V3_64BIN_ORIGIN_EXPERIMENT,
        "experiments": list((V3_64BIN_ORIGIN_EXPERIMENT,)), "mode": FROZEN_RECALL_MODE_64BIN_ORIGIN,
        "human_approved": True, "automatic_mode_switch_used": False, "automatic_mode_switch_forbidden": True,
        "three_group_shared_mode": False, "dry_run_reports": {V3_64BIN_ORIGIN_EXPERIMENT: report["dry_run_report_sha256"]},
        "complete_artifacts": {V3_64BIN_ORIGIN_EXPERIMENT: report["complete_artifacts"]},
        "implementation_sha256": implementation["implementation_sha256"],
    }
    contract["recall_contract_sha256"] = _manifest_hash(contract, "recall_contract_sha256")
    write_json_atomic(_paths()["contracts"] / "recall_contract_64bin_origin_v3.json", contract)
    return contract


def approve_manual_review(*, review_token: str) -> dict[str, Any]:
    if review_token != MANUAL_REVIEW_TOKEN_64BIN_ORIGIN:
        raise PermissionError("explicit 64-bin Origin-only manual-review token is required")
    implementation = _verify_implementation_manifest()
    report = read_json(_paths()["preference"] / "dry_run" / FROZEN_RECALL_MODE_64BIN_ORIGIN / "dry_run_report_64bin_origin_v3.json")
    _verify_dry_report(report)
    if report.get("implementation_sha256") != implementation["implementation_sha256"]:
        raise RuntimeError("64-bin Origin-only manual review report uses a different implementation")
    if report.get("nuisance", {}).get("linear_nuisance_gate") != "PASS":
        raise RuntimeError("64-bin Origin-only linear nuisance hard gate failed or was not evaluable")
    contract = {
        "schema": "scafvpa_64bin_origin_manual_review_contract_v1", "status": "APPROVED",
        "experiment": V3_64BIN_ORIGIN_EXPERIMENT, "experiments": list((V3_64BIN_ORIGIN_EXPERIMENT,)),
        "reports": {V3_64BIN_ORIGIN_EXPERIMENT: report["dry_run_report_sha256"]},
        "complete_artifacts": {V3_64BIN_ORIGIN_EXPERIMENT: report["complete_artifacts"]},
        "implementation_sha256": implementation["implementation_sha256"],
    }
    contract["manual_review_contract_sha256"] = _manifest_hash(contract, "manual_review_contract_sha256")
    write_json_atomic(_paths()["contracts"] / "manual_review_contract_64bin_origin_v3.json", contract)
    return contract


def build_golden() -> dict[str, Any]:
    implementation = _verify_implementation_manifest()
    recall = read_json(_paths()["contracts"] / "recall_contract_64bin_origin_v3.json")
    manual = read_json(_paths()["contracts"] / "manual_review_contract_64bin_origin_v3.json")
    report = read_json(_paths()["preference"] / "dry_run" / FROZEN_RECALL_MODE_64BIN_ORIGIN / "dry_run_report_64bin_origin_v3.json")
    _verify_dry_report(report)
    if recall.get("dry_run_reports", {}).get(V3_64BIN_ORIGIN_EXPERIMENT) != report.get("dry_run_report_sha256"):
        raise RuntimeError("64-bin Origin-only recall contract does not bind the current dry-run")
    if recall.get("implementation_sha256") != implementation["implementation_sha256"]:
        raise RuntimeError("64-bin Origin-only recall contract uses a different implementation")
    if manual.get("status") != "APPROVED" or manual.get("reports") != recall.get("dry_run_reports"):
        raise RuntimeError("64-bin Origin-only manual review is not bound to active recall")
    if manual.get("implementation_sha256") != implementation["implementation_sha256"]:
        raise RuntimeError("64-bin Origin-only manual review uses a different implementation")
    source = read_json(_paths()["source"] / "source_audit_64bin_origin_v3.json")
    return build_golden_pending_v3(
        candidate_paths=[_paths()["metrics"] / "candidate_metrics_with_repair_tier_64bin_origin_v3.jsonl"],
        pair_paths=[_paths()["preference"] / "dry_run" / FROZEN_RECALL_MODE_64BIN_ORIGIN / "selected_edges_64bin_origin_v3.jsonl"],
        output_dir=_paths()["golden"], source_contract_sha256=source["source_audit_sha256"],
        processing_contract_sha256=source["processing_contract_sha256"], recall_contract_sha256=recall["recall_contract_sha256"],
        implementation_sha256=implementation["implementation_sha256"],
    )


def approve_and_verify_golden(*, review_token: str) -> dict[str, Any]:
    if review_token != GOLDEN_APPROVAL_TOKEN_64BIN_ORIGIN:
        raise PermissionError("explicit 64-bin Origin-only golden review token is required")
    return approve_and_verify_golden_v3(output_dir=_paths()["golden"], review_token="APPROVE_SCAF_V3_GOLDEN")


def build_preferences() -> dict[str, Any]:
    implementation = _verify_implementation_manifest()
    from shared.dpo_policy_optimization.load_dpo_model import validate_reference

    validate_reference(ADAPTER_NATIVE_REFERENCE)
    contracts = _paths()["contracts"]
    recall = read_json(contracts / "recall_contract_64bin_origin_v3.json")
    manual = read_json(contracts / "manual_review_contract_64bin_origin_v3.json")
    report = read_json(_paths()["preference"] / "dry_run" / FROZEN_RECALL_MODE_64BIN_ORIGIN / "dry_run_report_64bin_origin_v3.json")
    _verify_dry_report(report)
    if recall.get("implementation_sha256") != implementation["implementation_sha256"] or manual.get("implementation_sha256") != implementation["implementation_sha256"]:
        raise RuntimeError("64-bin Origin-only approval contracts use a different implementation")
    if manual.get("status") != "APPROVED" or manual.get("reports") != recall.get("dry_run_reports"):
        raise RuntimeError("64-bin Origin-only manual review is not bound to active recall")
    if report["dry_run_report_sha256"] != recall.get("dry_run_reports", {}).get(V3_64BIN_ORIGIN_EXPERIMENT):
        raise RuntimeError("64-bin Origin-only dry-run changed after recall review")
    golden = verify_golden_v3(output_dir=_paths()["golden"])
    if not golden.get("passed"):
        raise RuntimeError("64-bin Origin-only golden verification failed")
    approved = read_json(_paths()["golden"] / "golden.approved.manifest.json")
    source = read_json(_paths()["source"] / "source_audit_64bin_origin_v3.json")
    if approved.get("recall_contract_sha256") != recall.get("recall_contract_sha256"):
        raise RuntimeError("64-bin Origin-only golden is not bound to active recall")
    if approved.get("source_contract_sha256") != source.get("source_audit_sha256"):
        raise RuntimeError("64-bin Origin-only golden is not bound to active source audit")
    if approved.get("implementation_sha256") != implementation["implementation_sha256"]:
        raise RuntimeError("64-bin Origin-only golden uses a different implementation")
    edges, edge_audit, rows, _, group_hash = _edge_universe()
    output = _paths()["preference"] / "formal"
    sqlite = materialize_edge_sqlite_v3(output / "candidate_edges_64bin_origin_v3.sqlite", edges)
    authoritative, stream_hash = read_edge_sqlite_v3(output / "candidate_edges_64bin_origin_v3.sqlite")
    if sqlite["num_legal_edges"] != edge_audit["legal"] or sqlite["canonical_row_stream_sha256"] != stream_hash:
        raise RuntimeError("64-bin Origin-only formal edge materialization mismatch")
    selected, rejected = select_edges_v3(authoritative)
    complete_replay = verify_complete_formal_pair_replay_v3(output_dir=_paths()["golden"], experiment=V3_64BIN_ORIGIN_EXPERIMENT, pair_rows=selected)
    fixture = verify_golden_outputs_v3(output_dir=_paths()["golden"], experiment=V3_64BIN_ORIGIN_EXPERIMENT, candidate_rows=rows, pair_rows=selected)
    train, validation = ([row for row in selected if row["split"] == "train"], [row for row in selected if row["split"] == "validation"])
    records = {str(row["candidate_id"]): row for row in rows}
    elements = sorted({element for row in rows for element in (row.get("composition") or {})})
    nuisance = nuisance_audit_v3(selected, records, supported_elements=elements)
    overlap = overlap_audit_v3(train, validation)
    gate = export_gate_v3(
        selected_train=train, selected_validation=validation,
        linear_auc=float(nuisance.get("linear", {}).get("oof_roc_auc", float("nan"))),
        source_integrity=True, overlap_free=overlap["zero_overlap"], reservoir_truncated=False,
        recall_approved=True, golden_approved=True, manual_review=manual["status"],
    )
    if gate["failures"]:
        raise RuntimeError(f"64-bin Origin-only export gate failed: {gate['failures']}")
    if not train or not validation:
        raise RuntimeError("64-bin Origin-only RTMP produced an empty train or validation split")
    from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer
    from shared.dpo_policy_optimization.dpo_v2_runtime import audit_preference_lengths_v3, prompt_contract_v3

    tokenizer, _ = load_scafvpa_tokenizer(ADAPTER_NATIVE_REFERENCE, padding_side="right")
    length_audit = audit_preference_lengths_v3(tokenizer, selected)
    prompt_contract = prompt_contract_v3(tokenizer, trl_version="1.0.0")
    write_jsonl_atomic(output / "selected_edges_64bin_origin_v3.jsonl", selected)
    write_jsonl_atomic(output / "selection_rejected_64bin_origin_v3.jsonl", rejected)
    write_json_atomic(output / "edge_sqlite_manifest_64bin_origin_v3.json", sqlite)
    write_json_atomic(output / "preference_length_audit_64bin_origin_v3.json", length_audit)
    write_json_atomic(output / "prompt_contract_64bin_origin_v3.json", prompt_contract)
    export = export_dpo_and_sidecar_v3(
        output, selected, metric_sha256=stable_json_sha256(rows),
        prompt_contract_sha256=prompt_contract["prompt_contract_sha256"], group_contract_sha256=group_hash,
    )
    write_json_atomic(output / "pair_statistics_64bin_origin_v3.json", {
        "experiment": V3_64BIN_ORIGIN_EXPERIMENT, "export_gate": gate, "nuisance": nuisance,
        "element_balance": element_balance_audit_v3(selected, records), "overlap": overlap,
        "preference_statistics": preference_statistics_v3(selected, rows, _reasons(edge_audit), rejected),
        "complete_formal_pair_replay": complete_replay, "formal_golden_verification": fixture,
        "preference_length_audit": length_audit, "prompt_contract": prompt_contract,
        "export_manifest": export, "reference_policy_path": str(ADAPTER_NATIVE_REFERENCE),
    })
    return {"experiment": V3_64BIN_ORIGIN_EXPERIMENT, "train_pairs": len(train), "validation_pairs": len(validation), "export_manifest_sha256": export["export_manifest_sha256"]}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ScafVPA 64-bin Origin-only RTMP_V3 pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify-source-64bin-origin-v3").set_defaults(function=lambda _: verify_source())
    sub.add_parser("build-split-64bin-origin-v3").set_defaults(function=lambda _: build_split())
    sub.add_parser("fit-finalize-freeze-64bin-origin-v3").set_defaults(function=lambda _: fit_finalize_and_freeze_thresholds())
    sub.add_parser("dry-run-preferences-64bin-origin-v3").set_defaults(function=lambda _: dry_run_preferences())
    recall = sub.add_parser("freeze-recall-64bin-origin-v3"); recall.add_argument("--review-token", required=True); recall.set_defaults(function=lambda args: freeze_recall_contract(review_token=args.review_token))
    manual = sub.add_parser("approve-manual-review-64bin-origin-v3"); manual.add_argument("--review-token", required=True); manual.set_defaults(function=lambda args: approve_manual_review(review_token=args.review_token))
    sub.add_parser("build-golden-pending-64bin-origin-v3").set_defaults(function=lambda _: build_golden())
    golden = sub.add_parser("approve-and-verify-golden-64bin-origin-v3"); golden.add_argument("--review-token", required=True); golden.set_defaults(function=lambda args: approve_and_verify_golden(review_token=args.review_token))
    sub.add_parser("build-preferences-64bin-origin-v3").set_defaults(function=lambda _: build_preferences())
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command != "verify-source-64bin-origin-v3":
        _verify_implementation_manifest()
    print(json.dumps(args.function(args), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
