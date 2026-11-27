"""Flow-specific RTMP_V3 preference preparation from the SFT Round0 only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from rfm.preference_mining.balance_flowdpo64_preferences import balance_selected_preferences
import rfm.llm_sampling.scafdpo64_flowllm_common as common


EXPERIMENT = "flowdpo64_round0"
SEED = 42
VALIDATION_FRACTION = 0.20
RECALL_MODE = "L4b"


def add_scaf_source() -> None:
    source = str(common.SCAF_ROOT)
    if source not in sys.path:
        sys.path.insert(0, source)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_formal_preference_grammar(
    formal_dir: Path,
    *,
    expected_prompt: str,
) -> dict[str, Any]:
    """Reparse every chosen/rejected completion with the frozen 64-bin grammar."""

    counts: dict[str, int] = {}
    seen_pairs: set[tuple[str, str, str]] = set()
    for split in ("train", "validation"):
        path = formal_dir / f"preference_{split}.jsonl"
        rows = read_jsonl(path)
        counts[split] = len(rows)
        for index, row in enumerate(rows):
            prompt = str(row.get("prompt", ""))
            chosen = str(row.get("chosen", ""))
            rejected = str(row.get("rejected", ""))
            if prompt != expected_prompt:
                raise RuntimeError(f"{path}:{index} prompt differs from the frozen 64-bin prompt")
            if not chosen or not rejected or chosen == rejected:
                raise RuntimeError(f"{path}:{index} has an empty or identical preference pair")
            common.decode_scaffold(chosen)
            common.decode_scaffold(rejected)
            identity = (prompt, chosen, rejected)
            if identity in seen_pairs:
                raise RuntimeError(f"duplicate formal preference pair: {path}:{index}")
            seen_pairs.add(identity)
    return {
        "schema": "flowdpo64_formal_grammar_audit_v1",
        "representation": dict(common.EXPECTED_BINS),
        "counts": counts,
        "duplicates": 0,
        "chosen_equals_rejected": 0,
        "status": "PASS",
    }


def require_round0_rows(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if len(rows) != 10_000:
        raise RuntimeError(f"{path} has {len(rows)} rows, expected 10000")
    candidate_ids = {str(row.get("candidate_id")) for row in rows}
    if len(candidate_ids) != len(rows):
        raise RuntimeError("candidate IDs are not unique")
    if {str(row.get("experiment")) for row in rows} != {EXPERIMENT}:
        raise RuntimeError("preference input contains a non-Round0 experiment")
    if {str(row.get("policy_role")) for row in rows} != {"sft_round0"}:
        raise RuntimeError("preference input contains a non-SFT policy")
    return rows


def require_output_dir(output_dir: Path, *, formal: bool = False) -> Path:
    expected = (common.DEFAULT_RUN_ROOT / "preference" / ("formal" if formal else "")).resolve()
    observed = output_dir.resolve()
    if observed != expected:
        raise ValueError(f"preference output must be {expected}, got {observed}")
    return observed


def assert_zero_split_leakage(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Prove that every frozen leakage identity is disjoint across the split."""

    fields = (
        "raw_generation_id",
        "original_canonical_scaffold_sha256",
        "leakage_s2_cluster_id",
        "leakage_group_id",
    )
    by_split: dict[str, dict[str, set[str]]] = {
        split: {field: set() for field in fields}
        for split in ("train", "validation")
    }
    for row in rows:
        split = str(row.get("group_split"))
        if split not in by_split:
            raise RuntimeError(f"invalid group_split during leakage audit: {split!r}")
        for field in fields:
            value = row.get(field)
            if field != "leakage_s2_cluster_id" and (value is None or not str(value)):
                raise RuntimeError(f"candidate {row.get('candidate_id')} is missing {field}")
            if value is not None and str(value):
                by_split[split][field].add(str(value))
    if not all(by_split[split]["leakage_group_id"] for split in by_split):
        raise RuntimeError("train and validation must both contain at least one leakage group")
    intersections = {
        field: sorted(by_split["train"][field] & by_split["validation"][field])
        for field in fields
    }
    nonzero = {field: values for field, values in intersections.items() if values}
    if nonzero:
        preview = {field: values[:10] for field, values in nonzero.items()}
        raise RuntimeError(f"train/validation leakage detected: {preview}")
    return {
        "schema": "flowdpo64_split_leakage_audit_v1",
        "relations": list(fields),
        "overlap_counts": {field: 0 for field in fields},
        "train_identity_counts": {
            field: len(by_split["train"][field]) for field in fields
        },
        "validation_identity_counts": {
            field: len(by_split["validation"][field]) for field in fields
        },
    }


def build_leakage_union_groups(
    rows: list[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build the frozen V2 three-relation union after exposing ScafVPA code."""

    add_scaf_source()
    from shared.rtmp_preference_mining.dpo_v2_evaluation import build_leakage_groups_v2

    return build_leakage_groups_v2(rows)


def build_split(input_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir = require_output_dir(output_dir)
    add_scaf_source()
    from shared.runtime_support.dpo_candidate_io import stable_json_sha256
    from shared.rtmp_preference_mining.dpo_v2_evaluation import leakage_cluster_records
    from shared.rtmp_preference_mining.dpo_v3_evaluation import deterministic_stratified_group_split_v3

    rows = require_round0_rows(input_path)
    prepared = []
    for source in rows:
        row = dict(source)
        row["s2_structure_only_precheck_pass"] = bool(
            row.get("s2_structure")
            and row.get("strict_relax_success")
            and row.get("s2_geometry_gate_pass")
        )
        prepared.append(row)
    clustered, cluster_manifest, clusters = leakage_cluster_records(prepared)
    for row in clustered:
        for field in (
            "candidate_id",
            "raw_generation_id",
            "original_canonical_scaffold_sha256",
        ):
            if row.get(field) is None or not str(row[field]):
                raise RuntimeError(
                    f"candidate {row.get('candidate_id')} is missing leakage identity {field}"
                )
    mapping, leakage_union_contract = build_leakage_union_groups(clustered)
    assignments, manifest = deterministic_stratified_group_split_v3(
        clustered,
        mapping,
        validation_fraction=VALIDATION_FRACTION,
        seed=SEED,
    )
    output = []
    for source in clustered:
        row = dict(source)
        group_id = mapping[str(row["candidate_id"])]
        row["leakage_group_id"] = group_id
        row["group_split"] = assignments[group_id]
        output.append(row)
    split_leakage_audit = assert_zero_split_leakage(output)
    manifest.update(
        {
            "experiment": EXPERIMENT,
            "source_sha256": common.sha256_file(input_path),
            "leakage_cluster_manifest": cluster_manifest,
            "leakage_clusters_sha256": stable_json_sha256(clusters),
            "leakage_union_contract": leakage_union_contract,
            "leakage_union_contract_sha256": stable_json_sha256(
                leakage_union_contract
            ),
            "split_leakage_audit": split_leakage_audit,
        }
    )
    manifest["flow_split_manifest_sha256"] = stable_json_sha256(manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "candidate_metrics_split.jsonl", output)
    common.json_dump_atomic(output_dir / "group_split_manifest_v3.json", manifest)
    write_jsonl(output_dir / "leakage_clusters_v3.jsonl", clusters)
    print(
        "FLOWDPO64_GROUP_SPLIT=PASS "
        f"train={sum(row['group_split']=='train' for row in output)} "
        f"validation={sum(row['group_split']=='validation' for row in output)}",
        flush=True,
    )
    return manifest


def fit_contracts(split_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir = require_output_dir(output_dir)
    add_scaf_source()
    from shared.runtime_support.dpo_candidate_io import stable_json_sha256
    from shared.rtmp_preference_mining.dpo_v2_evaluation import execution_tier_v2, mixed_proxy_tier
    from shared.rtmp_preference_mining.dpo_v3_evaluation import apply_group_scalers_v3, evaluation_cluster_records_v3, fit_group_scalers_v3, freeze_preference_thresholds_v3, repair_tier_v3
    from rfm.generation_evaluation.scafdpo64_metrics_contract import load_benchmark_scaler_contract

    rows = require_round0_rows(split_path)
    if any(row.get("group_split") not in {"train", "validation"} for row in rows):
        raise RuntimeError("split input contains an invalid group_split")
    scaler = fit_group_scalers_v3(rows, experiment=EXPERIMENT)
    scaled = []
    for source in rows:
        row = dict(source)
        complete = all(
            isinstance(row.get(name), (int, float)) and math.isfinite(float(row[name]))
            for name in ("dX01", "dG01", "dX12", "dG12")
        )
        row["s0_available"] = bool(row.get("s0_structure"))
        row["s1_available"] = bool(row.get("s1_structure"))
        row["diffusion_attempt_created"] = False
        if complete:
            row = apply_group_scalers_v3(row, scaler)
            row["c01_flowpref"] = row["c01"]
            row["c12_flowpref"] = row["c12"]
            row["c01_normalized_valid"] = bool(row["normalized_metrics_valid"])
            row["c12_normalized_valid"] = bool(row["normalized_metrics_valid"])
        else:
            row.update(
                c01=None,
                c12=None,
                c01_flowpref=None,
                c12_flowpref=None,
                normalized_metrics_valid=False,
                c01_normalized_valid=False,
                c12_normalized_valid=False,
                group_scaler_contract_sha256=scaler["group_scaler_contract_sha256"],
            )
        row["mixed_proxy_tier"] = mixed_proxy_tier(row.get("mixed_proxy_eV_per_atom"))
        row["evaluation_complete"] = bool(
            row.get("mixed_proxy_valid")
            and row.get("novelty_valid")
            and row.get("mixed_proxy_tier") in {"MH0", "MH1"}
            and row.get("novelty_tier") in {"N0", "N1"}
        )
        row["execution_tier"] = execution_tier_v2(row)
        scaled.append(row)
    clustered, evaluation_manifest, evaluation_clusters = evaluation_cluster_records_v3(scaled)
    preference = freeze_preference_thresholds_v3(clustered, experiment=EXPERIMENT)
    final_rows = []
    for source in clustered:
        row = dict(source)
        row["repair_tier"] = (
            repair_tier_v3(float(row["c01"]), preference)
            if row.get("core_candidate_eligible")
            else None
        )
        row["preference_contract_sha256"] = preference["group_preference_contract_sha256"]
        final_rows.append(row)

    # The benchmark scaler is a read-only cross-model reporting contract.  It
    # is copied as provenance and is never passed to the preference miner.
    benchmark_scaler = load_benchmark_scaler_contract()
    benchmark_preference = read_json(common.PREFERENCE_CONTRACT)
    if scaler["group_scaler_contract_sha256"] == benchmark_scaler.get(
        "group_scaler_contract_sha256"
    ):
        raise RuntimeError(
            "Flow preference scaler must be fitted on Flow Round0 train and cannot "
            "equal the common64 reporting scaler"
        )
    benchmark_snapshot = {
        "schema": "flowdpo64_benchmark_scaler_snapshot_v1",
        "role": "cross_model_reporting_only",
        "preference_mining_forbidden": True,
        "source_path": str(common.SCALER_CONTRACT),
        "source_file_sha256": common.sha256_file(common.SCALER_CONTRACT),
        "contract": benchmark_scaler,
    }
    benchmark_snapshot["snapshot_sha256"] = stable_json_sha256(benchmark_snapshot)
    benchmark_threshold_snapshot = {
        "schema": "flowdpo64_benchmark_threshold_snapshot_v1",
        "role": "cross_model_reporting_only",
        "preference_mining_forbidden": True,
        "source_path": str(common.PREFERENCE_CONTRACT),
        "source_file_sha256": common.sha256_file(common.PREFERENCE_CONTRACT),
        "contract": benchmark_preference,
    }
    benchmark_threshold_snapshot["snapshot_sha256"] = stable_json_sha256(
        benchmark_threshold_snapshot
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    common.json_dump_atomic(output_dir / "flow_preference_scaler_v3.json", scaler)
    common.json_dump_atomic(output_dir / "flow_preference_contract_v3.json", preference)
    common.json_dump_atomic(output_dir / "benchmark_scaler_scafvpa64_frozen.json", benchmark_snapshot)
    common.json_dump_atomic(
        output_dir / "benchmark_threshold_scafvpa64_frozen.json",
        benchmark_threshold_snapshot,
    )
    common.json_dump_atomic(output_dir / "evaluation_cluster_manifest_v3.json", evaluation_manifest)
    write_jsonl(output_dir / "evaluation_clusters_v3.jsonl", evaluation_clusters)
    write_jsonl(output_dir / "candidate_metrics_with_repair_tier_v3.jsonl", final_rows)
    result = {
        "schema": "flowdpo64_preference_contract_fit_v1",
        "preference_scaler_sha256": scaler["group_scaler_contract_sha256"],
        "preference_threshold_sha256": preference["group_preference_contract_sha256"],
        "benchmark_snapshot_sha256": benchmark_snapshot["snapshot_sha256"],
        "benchmark_threshold_snapshot_sha256": benchmark_threshold_snapshot["snapshot_sha256"],
        "core_candidates": sum(bool(row.get("core_candidate_eligible")) for row in final_rows),
        "train_core_candidates": sum(
            bool(row.get("core_candidate_eligible")) and row.get("group_split") == "train"
            for row in final_rows
        ),
    }
    common.json_dump_atomic(output_dir / "fit_summary.json", result)
    print(f"FLOWDPO64_PREFERENCE_CONTRACTS=PASS {result}", flush=True)
    return result


def build_preferences(candidate_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir = require_output_dir(output_dir, formal=True)
    add_scaf_source()
    from shared.runtime_support.dpo_candidate_io import stable_json_sha256, write_json_atomic
    from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer
    from shared.dpo_policy_optimization.dpo_v2_runtime import audit_preference_lengths_v3, prompt_contract_v3
    from shared.dpo_policy_optimization.dpo_v2_runtime import expected_input_ids
    from shared.runtime_support.dpo_v3_audits import element_balance_audit_v3, nuisance_audit_v3, overlap_audit_v3
    from shared.rtmp_preference_mining.dpo_v3_contracts import PAIR_CONFIG_V3, PAIR_CONFIG_V3_SHA256, RECALL_CONFIG_V3_SHA256
    from shared.rtmp_preference_mining.dpo_v3_preferences import candidate_pair_keys_v3, evaluate_candidate_pair_v3, export_dpo_and_sidecar_v3, materialize_edge_sqlite_v3, read_edge_sqlite_v3, select_edges_v3

    rows = require_round0_rows(candidate_path)
    if not rows or any(not row.get("group_scaler_contract_sha256") for row in rows):
        raise RuntimeError("candidate metrics are not bound to the Flow preference scaler")
    preference_path = candidate_path.parent / "flow_preference_contract_v3.json"
    scaler_path = candidate_path.parent / "flow_preference_scaler_v3.json"
    preference = read_json(preference_path)
    scaler = read_json(scaler_path)
    reporting_scaler = read_json(common.SCALER_CONTRACT)
    active_scaler_sha = scaler.get("group_scaler_contract_sha256")
    if {row.get("group_scaler_contract_sha256") for row in rows} != {
        active_scaler_sha
    }:
        raise RuntimeError("candidate rows do not all reference the active Flow preference scaler")
    if active_scaler_sha == reporting_scaler.get("group_scaler_contract_sha256"):
        raise RuntimeError("common64 reporting scaler is forbidden for preference mining")
    if any("c01_flowpref" not in row or "c12_flowpref" not in row for row in rows):
        raise RuntimeError("candidate rows are missing explicit Flow preference metric aliases")
    if {row.get("preference_contract_sha256") for row in rows} != {
        preference.get("group_preference_contract_sha256")
    }:
        raise RuntimeError("candidate metrics are not bound to the active preference contract")
    group_hash = stable_json_sha256(
        {
            "schema": "flowdpo64_group_mining_contract_v1",
            "experiment": EXPERIMENT,
            "scaler": scaler["group_scaler_contract_sha256"],
            "preference": preference["group_preference_contract_sha256"],
            "pair_config": PAIR_CONFIG_V3_SHA256,
            "recall_config": RECALL_CONFIG_V3_SHA256,
            "recall_mode": RECALL_MODE,
        }
    )
    by_id = {str(row["candidate_id"]): row for row in rows}
    reason_counts: Counter[str] = Counter()
    recalled = 0

    def legal_edges() -> Iterable[dict[str, Any]]:
        nonlocal recalled
        for left_id, right_id in candidate_pair_keys_v3(rows, recall_mode=RECALL_MODE):
            recalled += 1
            edge, reason = evaluate_candidate_pair_v3(
                by_id[left_id],
                by_id[right_id],
                preference_contract=preference,
                recall_mode=RECALL_MODE,
                group_contract_sha256=group_hash,
                metric_version="flowdpo64_preference_metric_v1",
            )
            reason_counts[reason] += 1
            if edge is not None:
                yield edge

    output_dir.mkdir(parents=True, exist_ok=True)
    sqlite_manifest = materialize_edge_sqlite_v3(
        output_dir / "candidate_edges_v3.sqlite",
        legal_edges(),
    )
    edges, stream_sha = read_edge_sqlite_v3(output_dir / "candidate_edges_v3.sqlite")
    if stream_sha != sqlite_manifest["canonical_row_stream_sha256"]:
        raise RuntimeError("edge SQLite stream changed after materialization")
    elements = sorted({element for row in rows for element in (row.get("composition") or {})})
    initial_selected, rejected = select_edges_v3(edges, config=PAIR_CONFIG_V3)
    selected, balance_excluded, nuisance_balance = balance_selected_preferences(
        initial_selected, by_id, elements,
        PAIR_CONFIG_V3["quota"],
    )
    rejected.extend(balance_excluded)
    replay_initial, replay_rejected = select_edges_v3(edges, config=PAIR_CONFIG_V3)
    replay_selected, replay_excluded, replay_balance = balance_selected_preferences(
        replay_initial, by_id, elements,
        PAIR_CONFIG_V3["quota"],
    )
    replay_rejected.extend(replay_excluded)
    if replay_selected != selected or replay_rejected != rejected or replay_balance != nuisance_balance:
        raise RuntimeError("complete RTMP selection replay is not deterministic")
    balance_sha256 = stable_json_sha256(nuisance_balance)
    complete_replay = {
        "schema": "flowdpo64_complete_formal_pair_replay_v1",
        "passed": True,
        "formal_pair_count": len(selected),
        "approved_pair_count": len(replay_selected),
        "complete_pair_rows_match": True,
        "selected_sha256": stable_json_sha256(selected),
        "rejected_sha256": stable_json_sha256(rejected),
        "nuisance_balance_sha256": balance_sha256,
    }
    golden_fixture = {
        "schema": "flowdpo64_run_local_golden_fixture_v2",
        "experiment": EXPERIMENT,
        "scope": "first 200 pairs in deterministic selected order",
        "formal_pair_count": len(selected),
        "nuisance_balance_sha256": balance_sha256,
        "fixture_rows": selected[:200],
    }
    golden_fixture["fixture_sha256"] = stable_json_sha256(golden_fixture)
    golden_path = output_dir / "flowdpo64_golden_fixture_v2.json"
    if golden_path.is_file():
        if read_json(golden_path) != golden_fixture:
            raise RuntimeError("run-local FlowDPO64 Golden fixture changed on replay")
    else:
        write_json_atomic(golden_path, golden_fixture)
    formal_golden = {
        "schema": "flowdpo64_formal_golden_verification_v1",
        "passed": read_json(golden_path) == golden_fixture,
        "formal_pair_count": len(selected),
        "fixture_pair_count": len(golden_fixture["fixture_rows"]),
        "fixture_sha256": golden_fixture["fixture_sha256"],
    }
    if not formal_golden["passed"]:
        raise RuntimeError("FlowDPO64 formal Golden verification failed")
    if not selected or not any(row["split"] == "train" for row in selected) or not any(
        row["split"] == "validation" for row in selected
    ):
        raise RuntimeError("RTMP_V3 selection did not produce both train and validation pairs")
    split_counts = Counter((row["split"], row["family"]) for row in selected)
    for split in ("train", "validation"):
        total = sum(count for (row_split, _), count in split_counts.items() if row_split == split)
        core = split_counts[(split, "core")] / total
        single = split_counts[(split, "single_aux")] / total
        dual = split_counts[(split, "dual_aux")] / total
        if core < 0.60 or single > 0.30 or dual > 0.10:
            raise RuntimeError(
                f"{split} family quota failed: core={core}, single={single}, dual={dual}"
            )

    train = [row for row in selected if row["split"] == "train"]
    validation = [row for row in selected if row["split"] == "validation"]
    overlap = overlap_audit_v3(train, validation)
    if not overlap.get("zero_overlap"):
        raise RuntimeError(f"preference train/validation overlap: {overlap}")
    print(
        "FLOWDPO64_NUISANCE_BALANCE="
        f"train_core={nuisance_balance['counts_after'].get('train:core', 0)} "
        f"excluded={nuisance_balance['excluded_count']}",
        flush=True,
    )
    nuisance = nuisance_audit_v3(selected, by_id, supported_elements=elements)
    if nuisance.get("linear_nuisance_gate") != "PASS":
        raise RuntimeError(f"linear nuisance hard gate failed: {nuisance}")
    element_balance = element_balance_audit_v3(selected, by_id)

    assets = common.validate_assets("sft_round0")
    tokenizer, _ = load_scafvpa_tokenizer(
        common.TOKENIZER,
        padding_side="right",
        meta=assets["meta"],
    )
    length_audit = audit_preference_lengths_v3(tokenizer, selected)
    lengths = np.asarray(
        [
            max(
                len(expected_input_ids(tokenizer, str(row["prompt"]), str(row["chosen"]))),
                len(expected_input_ids(tokenizer, str(row["prompt"]), str(row["rejected"]))),
            )
            for row in selected
        ],
        dtype=np.int64,
    )
    length_distribution = dict(length_audit)
    length_distribution["schema"] = "flowdpo64_preference_length_distribution_v1"
    length_distribution["percentiles"] = {
        name: float(np.percentile(lengths, percentile, method="linear"))
        for name, percentile in (("p50", 50), ("p90", 90), ("p95", 95), ("p99", 99))
    }
    length_distribution["number_over_1024"] = int(np.sum(lengths > 1024))
    prompt_contract = prompt_contract_v3(tokenizer, trl_version="1.0.0")
    frozen_prompt_contract = read_json(common.PROMPT_CONTRACT)
    if prompt_contract != frozen_prompt_contract:
        raise RuntimeError(
            "new formal prompt/tokenizer contract differs from the approved 64-bin contract"
        )
    write_json_atomic(output_dir / "preference_length_audit_v3.json", length_audit)
    write_json_atomic(
        output_dir / "preference_length_distribution_v3.json",
        length_distribution,
    )
    write_json_atomic(output_dir / "prompt_contract_v3.json", prompt_contract)
    write_jsonl(output_dir / "selected_edges_v3.jsonl", selected)
    write_jsonl(output_dir / "selection_rejected_v3.jsonl", rejected)
    manifest = export_dpo_and_sidecar_v3(
        output_dir,
        selected,
        metric_sha256=common.sha256_file(candidate_path),
        prompt_contract_sha256=prompt_contract["prompt_contract_sha256"],
        group_contract_sha256=group_hash,
    )
    grammar_audit = audit_formal_preference_grammar(
        output_dir,
        expected_prompt=str(assets["prompt"]).rstrip() + "\n",
    )
    write_json_atomic(output_dir / "formal_grammar_audit_v3.json", grammar_audit)
    report = {
        "schema": "flowdpo64_preference_build_v1",
        "experiment": EXPERIMENT,
        "recall_mode": RECALL_MODE,
        "recalled_candidate_pairs": recalled,
        "legal_edges": int(sqlite_manifest["num_legal_edges"]),
        "selected_train_pairs": len(train),
        "selected_validation_pairs": len(validation),
        "reason_counts": dict(sorted(reason_counts.items())),
        "family_counts": {f"{key[0]}:{key[1]}": value for key, value in sorted(split_counts.items())},
        "overlap": overlap,
        "nuisance": nuisance,
        "nuisance_balance": nuisance_balance,
        "element_balance": element_balance,
        "edge_sqlite": sqlite_manifest,
        "complete_formal_pair_replay": complete_replay,
        "formal_golden_verification": formal_golden,
        "export_manifest": manifest,
        "formal_grammar_audit": grammar_audit,
        "preference_length_audit": length_audit,
        "length_distribution": length_distribution,
        "prompt_contract": prompt_contract,
        "group_contract_sha256": group_hash,
    }
    write_json_atomic(output_dir / "pair_statistics_v3.json", report)
    print(
        f"FLOWDPO64_PREFERENCES=PASS train={len(train)} validation={len(validation)}",
        flush=True,
    )
    return report


def audit_formal_preference(formal_dir: Path) -> dict[str, Any]:
    """Revalidate the exact FlowDPO64 formal export immediately before training."""

    formal_dir = require_output_dir(formal_dir, formal=True)
    add_scaf_source()
    from shared.runtime_support.dpo_candidate_io import stable_json_sha256

    paths = {
        "manifest": formal_dir / "export_manifest_v3.json",
        "statistics": formal_dir / "pair_statistics_v3.json",
        "length_audit": formal_dir / "preference_length_audit_v3.json",
        "length_distribution": formal_dir / "preference_length_distribution_v3.json",
        "prompt_contract": formal_dir / "prompt_contract_v3.json",
        "grammar_audit": formal_dir / "formal_grammar_audit_v3.json",
        "golden_fixture": formal_dir / "flowdpo64_golden_fixture_v2.json",
        "selected_edges": formal_dir / "selected_edges_v3.jsonl",
    }
    for split in ("train", "validation"):
        paths[f"{split}_dpo"] = formal_dir / f"preference_{split}.jsonl"
        paths[f"{split}_sidecar"] = formal_dir / f"preference_{split}.sidecar.jsonl"
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"FlowDPO64 formal preference export is incomplete: {missing}")

    manifest = read_json(paths["manifest"])
    if manifest.get("schema") != "scafvpa_dpo_export_manifest_v3":
        raise RuntimeError("unexpected FlowDPO64 export manifest schema")
    manifest_hash = manifest.get("export_manifest_sha256")
    manifest_payload = {
        key: value for key, value in manifest.items()
        if key != "export_manifest_sha256"
    }
    if manifest_hash != stable_json_sha256(manifest_payload):
        raise RuntimeError("FlowDPO64 export manifest hash mismatch")
    split_contracts = manifest.get("splits")
    if not isinstance(split_contracts, Mapping) or set(split_contracts) != {
        "train", "validation"
    }:
        raise RuntimeError("FlowDPO64 manifest must contain train and validation only")

    all_pair_ids: set[str] = set()
    content_keys: dict[str, set[str]] = {"train": set(), "validation": set()}
    counts: dict[str, int] = {}
    for split in ("train", "validation"):
        contract = split_contracts[split]
        if not isinstance(contract, Mapping):
            raise RuntimeError(f"FlowDPO64 manifest {split} contract must be an object")
        expected_count = contract.get("num_rows")
        if not isinstance(expected_count, int) or expected_count <= 0:
            raise RuntimeError(f"FlowDPO64 manifest has invalid {split} count: {expected_count!r}")
        dpo_path = paths[f"{split}_dpo"]
        sidecar_path = paths[f"{split}_sidecar"]
        if sha256_file(dpo_path) != contract.get("dpo_sha256"):
            raise RuntimeError(f"FlowDPO64 {split} DPO SHA256 mismatch")
        if sha256_file(sidecar_path) != contract.get("sidecar_sha256"):
            raise RuntimeError(f"FlowDPO64 {split} sidecar SHA256 mismatch")
        rows = read_jsonl(dpo_path)
        sidecars = read_jsonl(sidecar_path)
        if len(rows) != expected_count or len(sidecars) != expected_count:
            raise RuntimeError(
                f"FlowDPO64 {split} row count mismatch: manifest={expected_count}, "
                f"dpo={len(rows)}, sidecar={len(sidecars)}"
            )
        for index, (row, sidecar) in enumerate(zip(rows, sidecars)):
            if set(row) != {"prompt", "chosen", "rejected"}:
                raise RuntimeError(f"FlowDPO64 {split}:{index} is not minimal DPO schema")
            if row["chosen"] == row["rejected"]:
                raise RuntimeError(f"FlowDPO64 {split}:{index} has identical chosen/rejected")
            if sidecar.get("row_index") != index:
                raise RuntimeError(f"FlowDPO64 {split}:{index} sidecar index mismatch")
            if sidecar.get("minimal_dpo_row_sha256") != stable_json_sha256(row):
                raise RuntimeError(f"FlowDPO64 {split}:{index} sidecar binding mismatch")
            pair_id = sidecar.get("pair_id")
            content_key = sidecar.get("pair_content_key")
            if not isinstance(pair_id, str) or not pair_id or pair_id in all_pair_ids:
                raise RuntimeError(f"FlowDPO64 duplicate or missing pair_id at {split}:{index}")
            if (
                not isinstance(content_key, str)
                or not content_key
                or content_key in content_keys[split]
            ):
                raise RuntimeError(
                    f"FlowDPO64 duplicate or missing pair_content_key at {split}:{index}"
                )
            all_pair_ids.add(pair_id)
            content_keys[split].add(content_key)
        counts[split] = expected_count
    if content_keys["train"] & content_keys["validation"]:
        raise RuntimeError("FlowDPO64 train/validation pair_content_key overlap")

    total = counts["train"] + counts["validation"]
    statistics = read_json(paths["statistics"])
    if statistics.get("experiment") != EXPERIMENT:
        raise RuntimeError("formal statistics does not belong to FlowDPO64 Round0")
    if statistics.get("export_manifest") != manifest:
        raise RuntimeError("formal statistics does not bind the current export manifest")
    replay = statistics.get("complete_formal_pair_replay")
    golden = statistics.get("formal_golden_verification")
    if not isinstance(replay, Mapping) or replay.get("passed") is not True:
        raise RuntimeError("complete formal pair replay is not approved")
    if not isinstance(golden, Mapping) or golden.get("passed") is not True:
        raise RuntimeError("formal Golden verification is not approved")
    if replay.get("formal_pair_count") != total or replay.get("approved_pair_count") != total:
        raise RuntimeError("complete replay count differs from exported pair count")
    if golden.get("formal_pair_count") != total:
        raise RuntimeError("Golden verification count differs from exported pair count")
    balance = statistics.get("nuisance_balance")
    if not isinstance(balance, Mapping) or balance.get("schema") != "flowdpo64_nuisance_balance_v1":
        raise RuntimeError("formal statistics lacks the approved nuisance balance contract")
    if statistics.get("nuisance", {}).get("linear_nuisance_gate") != "PASS":
        raise RuntimeError("formal preference linear nuisance hard gate is not PASS")
    balance_sha256 = stable_json_sha256(balance)
    if replay.get("nuisance_balance_sha256") != balance_sha256:
        raise RuntimeError("complete replay does not bind the nuisance balance contract")
    selected_rows = read_jsonl(paths["selected_edges"])
    if len(selected_rows) != total or stable_json_sha256(selected_rows) != replay.get("selected_sha256"):
        raise RuntimeError("selected edge export differs from the complete replay")
    if {row["pair_id"] for row in selected_rows} != all_pair_ids:
        raise RuntimeError("selected edge IDs differ from formal DPO sidecars")
    if balance.get("balanced_selected_pair_keys_sha256") != stable_json_sha256(
        [row["pair_unique_key"] for row in selected_rows]
    ):
        raise RuntimeError("selected edge export differs from nuisance balance")

    fixture = read_json(paths["golden_fixture"])
    fixture_hash = fixture.get("fixture_sha256")
    fixture_payload = {
        key: value for key, value in fixture.items()
        if key != "fixture_sha256"
    }
    if fixture_hash != stable_json_sha256(fixture_payload):
        raise RuntimeError("FlowDPO64 Golden fixture hash mismatch")
    if fixture_hash != golden.get("fixture_sha256"):
        raise RuntimeError("formal statistics does not bind the current Golden fixture")
    if fixture.get("nuisance_balance_sha256") != balance_sha256:
        raise RuntimeError("Golden fixture does not bind nuisance balance")
    fixture_rows = fixture.get("fixture_rows")
    if not isinstance(fixture_rows, list) or len(fixture_rows) != min(200, total):
        raise RuntimeError("FlowDPO64 Golden fixture row count is invalid")
    if fixture_rows != selected_rows[:200]:
        raise RuntimeError("FlowDPO64 Golden fixture differs from selected edge rows")

    length_audit = read_json(paths["length_audit"])
    expected_length_fields = {
        "schema": "scafvpa_preference_length_audit_v3",
        "contract_version": "v3",
        "num_rows": total,
        "max_length": 1024,
        "offending_rows": [],
        "truncated_token_count": 0,
        "scientific_truncation_policy": "forbidden_by_preflight",
    }
    observed_length_fields = {
        key: length_audit.get(key) for key in expected_length_fields
    }
    if observed_length_fields != expected_length_fields:
        raise RuntimeError(
            "FlowDPO64 formal no-truncation audit mismatch: "
            f"expected={expected_length_fields}, observed={observed_length_fields}"
        )
    observed_max = length_audit.get("observed_max_length")
    if not isinstance(observed_max, int) or not 0 < observed_max <= 1024:
        raise RuntimeError(f"invalid formal observed_max_length: {observed_max!r}")

    distribution = read_json(paths["length_distribution"])
    if distribution.get("number_over_1024") != 0:
        raise RuntimeError("FlowDPO64 length distribution contains rows over 1024 tokens")
    if any(
        distribution.get(key) != value
        for key, value in length_audit.items()
        if key != "schema"
    ):
        raise RuntimeError("length distribution does not bind the formal length audit")
    grammar = read_json(paths["grammar_audit"])
    if grammar.get("status") != "PASS" or grammar.get("duplicates") != 0:
        raise RuntimeError("FlowDPO64 formal grammar audit is not clean")
    if grammar.get("counts") != counts:
        raise RuntimeError("grammar audit counts differ from exported pair counts")

    prompt_contract = read_json(paths["prompt_contract"])
    if prompt_contract != read_json(common.PROMPT_CONTRACT):
        raise RuntimeError("formal prompt contract differs from approved 64-bin contract")
    prompt_hash = prompt_contract.get("prompt_contract_sha256")
    prompt_payload = {
        key: value for key, value in prompt_contract.items()
        if key != "prompt_contract_sha256"
    }
    if prompt_hash != stable_json_sha256(prompt_payload):
        raise RuntimeError("formal prompt contract hash mismatch")
    if statistics.get("preference_length_audit") != length_audit:
        raise RuntimeError("formal statistics does not bind the current length audit")
    if statistics.get("length_distribution") != distribution:
        raise RuntimeError("formal statistics does not bind the current length distribution")
    if statistics.get("formal_grammar_audit") != grammar:
        raise RuntimeError("formal statistics does not bind the current grammar audit")
    if statistics.get("prompt_contract") != prompt_contract:
        raise RuntimeError("formal statistics does not bind the current prompt contract")

    result = {
        "schema": "flowdpo64_formal_preference_training_preflight_v1",
        "status": "PASS",
        "experiment": EXPERIMENT,
        "pair_counts": counts,
        "total_pairs": total,
        "export_manifest_sha256": manifest_hash,
        "prompt_contract_sha256": prompt_hash,
        "golden_fixture_sha256": fixture_hash,
    }
    common.json_dump_atomic(formal_dir / "formal_training_preflight.json", result)
    print(
        f"FLOWDPO64_FORMAL_PREFLIGHT=PASS train={counts['train']} "
        f"validation={counts['validation']}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("build-split")
    split.add_argument("--input", type=Path, required=True)
    split.add_argument("--output-dir", type=Path, required=True)
    fit = sub.add_parser("fit-contracts")
    fit.add_argument("--input", type=Path, required=True)
    fit.add_argument("--output-dir", type=Path, required=True)
    build = sub.add_parser("build-preferences")
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    audit = sub.add_parser("audit-formal")
    audit.add_argument("--formal-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build-split":
        build_split(args.input, args.output_dir)
    elif args.command == "fit-contracts":
        fit_contracts(args.input, args.output_dir)
    elif args.command == "build-preferences":
        build_preferences(args.input, args.output_dir)
    else:
        audit_formal_preference(args.formal_dir)


if __name__ == "__main__":
    main()
