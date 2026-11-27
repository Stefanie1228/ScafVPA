"""Stage-oriented command line pipeline for the ScafVPA DPO V2 experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import file_fingerprint, package_versions, read_json, read_jsonl, stable_json_sha256, write_json_atomic, write_jsonl_atomic
from shared.runtime_support.dpo_pipeline import EXPERIMENTS, MP20_STRUCTURES, SFT_META, TOKENIZER_PATH, _refined_structure, _stage2_structure, _torch_load, experiment_config
from shared.runtime_support.scafvpa_64bin_contract import CODE_ROOT as CONTRACT_CODE_ROOT, PARSER_CONTRACT, REFERENCE_TRAIN, SFT_ROOT
from shared.repair_metrics.dpo_v2_contracts import approve_hull_lock, assert_identity_projection_consistent, assert_one_candidate_row_per_generation, build_candidate_identity, build_processing_attempt, canonical_sha256, engineering_threshold, inspect_hull_lock, load_verified_phase_diagram, normalize_parser_geometry_contract, scientific_content
from shared.rtmp_preference_mining.dpo_v2_evaluation import apply_leakage_split_v2, audit_execution_failure_v2, evaluation_cluster_records, execution_tier_v2, leakage_cluster_records, matcher_contracts, mixed_proxy_v2, novelty_against_mp20_v2, validate_execution_failure_audit_v2
from shared.repair_metrics.dpo_v2_metrics import combined_c_metric_v2, fit_p95_v2, fit_preference_contract_v2, geometry_gate_v2, metric_contract_v2, raw_structure_difference_v2
from shared.rtmp_preference_mining.dpo_v2_mh01_calibration import MH01_CONFIG_V2, disabled_calibration_contract_v2, freeze_mh01_calibration_contract_v2
from shared.rtmp_preference_mining.dpo_v2_preferences import build_preference_outputs_v2, iter_edges_v2, repair_tier
from shared.dpo_policy_optimization.dpo_v2_runtime import prompt_contract_v2
from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer


CODE_ROOT = CONTRACT_CODE_ROOT
PREPARE_ROOT = SFT_ROOT / "dpo_metrics"
LOG_ROOT = SFT_ROOT / "logs" / "dpo_metrics"
ADAPTER_ROOT = SFT_ROOT / "dpo_adapter_v2"
_FRESH_ROOT_OVERRIDE = os.environ.get("SCAFVPA_DPO_V2_FRESH_ROOT", "").strip()
FRESH_ROOT = Path(
    _FRESH_ROOT_OVERRIDE
    or "/yourpath"
)
if _FRESH_ROOT_OVERRIDE and not FRESH_ROOT.is_absolute():
    raise ValueError("SCAFVPA_DPO_V2_FRESH_ROOT must be an absolute path")
GOLDEN_ROOT = PREPARE_ROOT / "golden_v2"
HULL_PATH = Path("/yourpath")
PARSER_CONTRACT_PATH = PARSER_CONTRACT
REFERENCE_TRAIN_JSONL = REFERENCE_TRAIN
MP20_INDEX = PREPARE_ROOT / "base_contracts" / "mp20_structure_index.sqlite"
BASE_DIR = PREPARE_ROOT / "base_contracts"
HULL_PENDING = BASE_DIR / "hull_lock.pending.json"
HULL_APPROVED = BASE_DIR / "hull_lock.approved.json"
BASE_CONTRACT = BASE_DIR / "base_contract_v2.json"
CHGNET_CHECKPOINT_SHA256 = "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1"


def experiment_paths(experiment: str, dataset_tag: str = "round0") -> dict[str, Path]:
    experiment_config(experiment)
    if dataset_tag not in {"round0", "fresh"}:
        raise ValueError(f"unsupported dataset_tag: {dataset_tag}")
    if dataset_tag == "fresh":
        root = FRESH_ROOT / experiment / "DPO_V2_evaluation"
        return {
            "candidate": root / "candidate_manifest",
            "chgnet": root / "chgnet",
            "metrics": root / "candidate_metrics",
            "preference": root / "not_applicable_preference",
            "analysis": root / "analysis",
            "dpo": ADAPTER_ROOT / experiment,
            "fresh": FRESH_ROOT / experiment,
            "log": LOG_ROOT / "fresh" / experiment,
        }
    return {
        "candidate": PREPARE_ROOT / "candidate_manifests" / experiment,
        "chgnet": PREPARE_ROOT / "chgnet" / experiment,
        "metrics": PREPARE_ROOT / "candidate_metrics" / experiment,
        "preference": PREPARE_ROOT / "preference_data" / experiment,
        "analysis": PREPARE_ROOT / "analysis" / experiment,
        "dpo": ADAPTER_ROOT / experiment,
        "fresh": FRESH_ROOT / experiment,
        "log": LOG_ROOT / experiment,
    }


def require_files(**paths: Path) -> None:
    missing = {name: str(path) for name, path in paths.items() if not path.exists()}
    if missing:
        raise FileNotFoundError(f"missing required V2 inputs: {missing}")


def _code_contract() -> dict[str, Any]:
    names = (
        'shared/runtime_support/dpo_candidate_io.py',
        'shared/repair_metrics/dpo_v2_contracts.py',
        'shared/repair_metrics/dpo_v2_metrics.py',
        'shared/rtmp_preference_mining/dpo_v2_evaluation.py',
        'shared/rtmp_preference_mining/dpo_v2_preferences.py',
        'shared/runtime_support/dpo_v2_pipeline.py',
        'shared/physical_relaxation/dpo_chgnet_relax.py',
        'shared/scaffold_decompiler/Decompiler.py',
        "diff_refinement.py",
    )
    root = Path("/yourpath")
    files = {name: file_fingerprint(root / name) for name in names}
    payload = {
        "schema": "scafvpa_processing_contract_v2",
        "files": files,
        "python": platform.python_version(),
        "packages": package_versions(["numpy", "scipy", "pymatgen", "ase", "chgnet", "torch"]),
        "stage2_interface_schema": "scafvpa_stage2_diffusion_v1",
    }
    return {**payload, "processing_contract_sha256": stable_json_sha256(payload)}


def inspect_hull() -> dict[str, Any]:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    return inspect_hull_lock(HULL_PATH, HULL_PENDING)


def approve_hull() -> dict[str, Any]:
    require_files(pending=HULL_PENDING)
    return approve_hull_lock(HULL_PENDING, HULL_APPROVED)


def freeze_base_contracts() -> dict[str, Any]:
    require_files(hull=HULL_PATH, hull_lock=HULL_APPROVED, parser=PARSER_CONTRACT_PATH, reference_train=REFERENCE_TRAIN_JSONL, mp20_standardized=MP20_STRUCTURES)
    _, hull_audit = load_verified_phase_diagram(HULL_PATH, HULL_APPROVED)
    raw_parser = read_json(PARSER_CONTRACT_PATH)
    parser_geometry = normalize_parser_geometry_contract(raw_parser)
    vpa_values = []
    for row in read_jsonl(MP20_STRUCTURES):
        payload = row.get("model_cell") or row.get("structure") or {}
        value = payload.get("volume_per_atom") if isinstance(payload, Mapping) else None
        if isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) > 0:
            vpa_values.append(float(value))
    if not vpa_values:
        raise RuntimeError("MP20 standardized train contains no finite positive model-cell volume_per_atom")
    row_order_contract = {
        "schema": "scafvpa_row_order_contract_v2",
        "candidate_jsonl": ["candidate_id"],
        "cluster_members": ["candidate_id"],
        "edge_representatives": [
            "split",
            "matching_level_priority",
            "nuisance_sort_key",
            "negative_delta_c01_sort_key",
            "repair_channel_priority",
            "pair_unique_key",
        ],
        "sqlite_canonical_stream": {
            "select_columns": "explicit schema-ordered columns; SELECT * forbidden",
            "order_by": ["split", "pair_unique_key"],
            "physical_database_bytes_are_not_scientific": True,
        },
    }
    contract = {
        "schema": "scafvpa_base_contract_v2",
        "canonical_json_version": "python-json-sort-keys-compact-utf8-v1",
        "float_serialization_policy": "finite IEEE-754 binary64 serialized by frozen Python JSON runtime",
        "row_order_contract": row_order_contract,
        "row_order_contract_sha256": stable_json_sha256(row_order_contract),
        "runtime_python": platform.python_version(),
        "hull": hull_audit,
        "parser_source": file_fingerprint(PARSER_CONTRACT_PATH),
        "parser_geometry_contract": parser_geometry,
        "mp20_volume_per_atom_domain_support_A3": {
            "min": min(vpa_values), "max": max(vpa_values), "num_values": len(vpa_values),
            "semantics": "domain-support audit only; not a physical hard gate",
            "source": file_fingerprint(MP20_STRUCTURES),
        },
        "reference_train_jsonl": file_fingerprint(REFERENCE_TRAIN_JSONL),
        "metric_contract": metric_contract_v2(),
        "matcher_contracts": matcher_contracts(),
        "processing_contract": _code_contract(),
        "thresholds": {
            "p95_quantile": engineering_threshold(0.95, unit="quantile", scope="four group repair scalers"),
            "normalization_clip": engineering_threshold(2.0, unit="dimensionless", scope="C01/C12 normalized components"),
            "metric_weights": engineering_threshold({"dX": 0.5, "dG": 0.5}, unit="dimensionless", scope="C01/C12 weighted sum"),
            "iqr_coefficient": engineering_threshold(0.2, unit="dimensionless", scope="m01 and epsilon12"),
            "m01_clip": engineering_threshold([0.05, 0.25], unit="normalized C01", scope="RTMP margin"),
            "epsilon12_clip": engineering_threshold([0.05, 0.20], unit="normalized C12", scope="RTMP Q relation"),
            "u12_multiplier": engineering_threshold(2.0, unit="epsilon12 multiples", scope="RTMP Qplus bound"),
            "minimum_periodic_distance_A": engineering_threshold(0.5, unit="angstrom", scope="S0/S1/S2 round0 and fresh"),
            "mixed_proxy_MH1_upper": engineering_threshold(0.10, unit="eV/atom", scope="MH tier"),
            "mixed_proxy_pair_caliper": engineering_threshold(0.02, unit="eV/atom", scope="RTMP same-tier pairs"),
            "token_relative_caliper": engineering_threshold(0.10, unit="relative difference", scope="L1/L2/L3 matching"),
            "l1_vpa_relative_caliper": engineering_threshold(0.05, unit="relative difference", scope="L1 matching"),
            "l2_l3_vpa_relative_caliper": engineering_threshold(0.10, unit="relative difference", scope="L2/L3 matching"),
            "composition_tv_caliper": engineering_threshold(0.25, unit="dimensionless", scope="L3 matching"),
            "family_quota": engineering_threshold({"min_core_fraction": 0.60, "max_single_aux_fraction": 0.30, "max_dual_aux_fraction": 0.10, "max_triple_aux_fraction": 0.05, "max_stability_aux_fraction": 0.10}, unit="fraction", scope="split-specific RTMP selection"),
            "degree_caps": engineering_threshold({"candidate_chosen": 4, "candidate_rejected": 8, "candidate_total": 10, "scaffold_chosen": 4, "scaffold_rejected": 8, "scaffold_total": 10, "chosen_unique_candidates_per_cluster": 4, "cluster_participation": 20}, unit="selected edges", scope="split-specific RTMP selection"),
            "validation_pairs": engineering_threshold(500, unit="pairs", scope="DPO export operational gate"),
            "validation_unique_candidates": engineering_threshold(100, unit="candidates", scope="DPO export operational gate"),
            "validation_leakage_groups": engineering_threshold(50, unit="groups", scope="DPO export operational gate"),
            "nuisance_auc": engineering_threshold(0.60, unit="ROC AUC", scope="train core export operational gate"),
            "mh01_endpoint_alpha": engineering_threshold(0.05, unit="miscoverage probability", scope="strict MH01 conformal endpoint"),
            "mh01_mathematical_min_samples": engineering_threshold(19, unit="calibration rows", scope="finite 95% conformal order statistic"),
            "mh01_recommended_min_samples": engineering_threshold(100, unit="calibration rows", scope="formal MH01 activation gate"),
            "mh01_preferred_target": engineering_threshold([500, 1000], unit="calibration rows", scope="recommended DFT calibration target"),
            "mh01_max_fraction": engineering_threshold(0.10, unit="selected pair fraction", scope="split-specific RTMP stability auxiliary quota"),
            "triple_aux_max_fraction": engineering_threshold(0.05, unit="selected pair fraction", scope="split-specific RTMP triple auxiliary quota"),
        },
        "mh01_contract_config": MH01_CONFIG_V2,
    }
    contract["scientific_content_sha256"] = stable_json_sha256(scientific_content(contract))
    write_json_atomic(BASE_CONTRACT, contract)
    return contract


def prepare_mp20_index() -> dict[str, Any]:
    from shared.rtmp_preference_mining.dpo_evaluation import build_mp20_index

    require_files(mp20=MP20_STRUCTURES)
    manifest = build_mp20_index(MP20_STRUCTURES, MP20_INDEX)
    write_json_atomic(MP20_INDEX.with_suffix(".manifest.json"), manifest)
    return manifest


def smoke_test_chgnet_elements(gpu: str) -> dict[str, Any]:
    """Use deterministic real MP20 structures to verify every observed element."""

    from shared.physical_relaxation.dpo_chgnet_relax import load_worker_model
    from shared.rtmp_preference_mining.dpo_evaluation import structure_from_payload
    from pymatgen.io.ase import AseAtomsAdaptor

    require_files(mp20=MP20_STRUCTURES, base=BASE_CONTRACT)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    _, calculator, weight_info = load_worker_model(device="cuda")
    best: dict[int, tuple[tuple[int, str], int, Any, str]] = {}
    for row_id, row in enumerate(read_jsonl(MP20_STRUCTURES)):
        payload = row.get("model_cell") or row.get("structure")
        if not isinstance(payload, Mapping):
            continue
        try:
            structure = structure_from_payload(payload)
        except Exception:
            continue
        row_hash = stable_json_sha256({"row_id": row_id, "structure": payload})
        key = (len(structure), row_hash)
        for element in structure.composition.elements:
            z = int(element.Z)
            if z not in best or key < best[z][0]:
                best[z] = (key, row_id, structure, row_hash)
    if not best:
        raise RuntimeError("no real MP20 smoke-test templates could be selected")
    results = []
    for z in sorted(best):
        _, row_id, structure, structure_hash = best[z]
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = calculator
        try:
            energy = float(atoms.get_potential_energy())
            forces = atoms.get_forces()
            passed = math.isfinite(energy) and all(math.isfinite(float(value)) for value in forces.flat)
            error = None
        except Exception as exc:
            passed, energy, error = False, None, f"{type(exc).__name__}: {exc}"
        results.append({
            "atomic_number": z, "element": str(next(element for element in structure.composition.elements if int(element.Z) == z)),
            "template_row_id": row_id, "template_structure_sha256": structure_hash,
            "template_natom": len(structure), "single_point_energy_total_eV": energy,
            "passed": passed, "error": error,
        })
    failed = [row for row in results if not row["passed"]]
    output = {
        "schema": "scafvpa_chgnet_element_smoke_v2",
        "template_source": file_fingerprint(MP20_STRUCTURES),
        "selection": "minimum natom then row identity hash per element",
        "operation": "single point energy/force; no relaxation",
        "chgnet_weight": weight_info,
        "results": results,
        "supported_atomic_numbers": [row["atomic_number"] for row in results if row["passed"]],
        "all_passed": not failed,
    }
    write_json_atomic(BASE_DIR / "chgnet_element_smoke_v2.json", output)
    if failed:
        raise RuntimeError(f"CHGNet element smoke test failed: {failed}")
    return output


def _stage_structure_dict(structure: Any) -> dict[str, Any]:
    return structure.as_dict()


def import_candidates(experiment: str, *, dataset_tag: str = "round0", upstream_root: Path | None = None) -> dict[str, Any]:
    require_files(base=BASE_CONTRACT)
    if dataset_tag == "fresh" and upstream_root is None:
        raise ValueError("fresh import requires --upstream-root pointing to the new policy rollout")
    config = experiment_config(experiment)
    if upstream_root is not None:
        from dataclasses import replace

        config = replace(config, upstream_root=Path(upstream_root))
    artifacts = config.artifacts()
    require_files(**artifacts, sft_meta=SFT_META, tokenizer=TOKENIZER_PATH)
    paths = experiment_paths(experiment, dataset_tag)
    paths["candidate"].mkdir(parents=True, exist_ok=True)
    base = read_json(BASE_CONTRACT)
    parser_geometry = base["parser_geometry_contract"]
    vpa_domain = base["mp20_volume_per_atom_domain_support_A3"]
    sft_meta = read_json(SFT_META)
    prompt = str(sft_meta["prompt"])
    if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != sft_meta.get("prompt_sha256"):
        raise RuntimeError("SFT prompt text/hash mismatch")
    tokenizer, tokenizer_audit = load_scafvpa_tokenizer(
        TOKENIZER_PATH, padding_side="right", meta=sft_meta
    )
    raw_rows = list(read_jsonl(artifacts["raw"]))
    funnel_all = {str(row["sample_id"]): row for row in read_jsonl(artifacts["funnel_all"])}
    funnel_success = {str(row["sample_id"]): row for row in read_jsonl(artifacts["funnel_success"])}
    refined_rows = list(read_jsonl(artifacts["refined"]))
    refined_by_sample: dict[str, list[Mapping[str, Any]]] = {}
    for row in refined_rows:
        refined_by_sample.setdefault(str(row["sample_id"]), []).append(row)
    if any(len(values) > 1 for values in refined_by_sample.values()):
        raise RuntimeError("V2 main experiment asserts one eval per raw generation")
    stage2_payload = _torch_load(artifacts["stage2_data"])
    stage2_by_sample = {str(row["sample_id"]): row for row in stage2_payload["records"]}
    diffusion_payload = _torch_load(artifacts["stage2_diffusion"])
    eval_ids = list(map(int, diffusion_payload.get("eval_ids", [0])))
    if len(eval_ids) != 1:
        raise RuntimeError(f"V2 main experiment requires one diffusion eval ID, observed {eval_ids}")
    processing = base["processing_contract"]
    funnel_hash = stable_json_sha256({name: file_fingerprint(path) for name, path in artifacts.items() if "funnel" in name})
    stage2_hash = stable_json_sha256({name: file_fingerprint(path) for name, path in artifacts.items() if name in {"stage2_data", "stage2_diffusion", "refined"}})
    rows = []
    for raw in raw_rows:
        raw_generation_id = str(raw["sample_id"])
        identity = build_candidate_identity(experiment, raw_generation_id)
        funnel = funnel_all.get(raw_generation_id, {})
        success = funnel_success.get(raw_generation_id)
        stage2 = stage2_by_sample.get(raw_generation_id)
        refined_list = refined_by_sample.get(raw_generation_id, [])
        refined = refined_list[0] if refined_list else None
        attempt_created = stage2 is not None
        eval_id = eval_ids[0] if attempt_created else None
        raw_record_hash = canonical_sha256({"schema": "scafvpa_raw_record_v2", "record": raw})
        stage2_input_hash = None if stage2 is None else canonical_sha256({"schema": "scafvpa_stage2_input_v2", "record": stage2})
        attempt = build_processing_attempt(
            candidate_id=identity["candidate_id"], eval_id=eval_id, raw_record_sha256=raw_record_hash,
            stage2_input_sha256=stage2_input_hash, funnel_contract_sha256=funnel_hash,
            stage2_contract_sha256=stage2_hash, processing_contract_sha256=processing["processing_contract_sha256"],
        )
        canonical_scaffold = success.get("canonicalized_scaffold") if success else None
        row = {
            **identity,
            **attempt,
            "sample_id": raw_generation_id,
            "eval_id": eval_id,
            "prompt": prompt,
            "prompt_sha256": sft_meta["prompt_sha256"],
            "raw_generation": raw.get("raw_generation"),
            "extract_success": bool(funnel.get("extract_success")),
            "parser_success": bool(funnel.get("parser_success")),
            "bin_success": bool(funnel.get("bin_success")),
            "decompiler_success": bool(funnel.get("decompiler_success")),
            "canonical_raw_completion_sha256": stable_json_sha256(str(raw.get("raw_generation", ""))),
            "canonicalized_scaffold": canonical_scaffold,
            "scaffold_sha256": None if canonical_scaffold is None else hashlib.sha256(canonical_scaffold.encode("utf-8")).hexdigest(),
            "original_canonical_scaffold_sha256": None if canonical_scaffold is None else hashlib.sha256(canonical_scaffold.encode("utf-8")).hexdigest(),
            "completion_token_length": None if canonical_scaffold is None else len(tokenizer(canonical_scaffold, add_special_tokens=False)["input_ids"]),
            "diffusion_attempt_created": attempt_created,
            "stage2_interface_success": stage2 is not None,
            "diffusion_runtime_success": refined is not None,
            "downstream_attempted": attempt_created,
            "s0_available": False,
            "s1_available": False,
            "failure_stage": funnel.get("failed_stage"),
            "failure_code": funnel.get("failure_type"),
        }
        if stage2 is not None:
            try:
                s0 = _stage2_structure(stage2)
                row["s0_structure"] = _stage_structure_dict(s0)
                row["s0_available"] = True
                s0_gate = geometry_gate_v2(s0, parser_contract=parser_geometry, mp20_vpa_range=(vpa_domain["min"], vpa_domain["max"]))
                row["s0_geometry"] = s0_gate
                row["s0_geometry_gate_pass"] = s0_gate["physical_geometry_gate_pass"]
            except Exception as exc:
                row.update({"s0_geometry_gate_pass": False, "s0_error": str(exc)})
        if refined is not None:
            try:
                s1 = _refined_structure(refined)
                row.update({
                    "s1_structure": _stage_structure_dict(s1), "s1_available": True,
                    "natom": len(s1), "composition": s1.composition.as_dict(),
                    "reduced_formula": s1.composition.reduced_formula,
                    "chemical_system": "-".join(sorted(str(element) for element in s1.composition.elements)),
                    "volume_per_atom": float(s1.volume / len(s1)),
                })
                s1_gate = geometry_gate_v2(s1, parser_contract=parser_geometry, mp20_vpa_range=(vpa_domain["min"], vpa_domain["max"]))
                row["s1_geometry"] = s1_gate
                row["s1_geometry_gate_pass"] = s1_gate["physical_geometry_gate_pass"]
                row["basis_contract_01"] = {
                    "status": "preserved",
                    "source": "stage2 arrays use a common row-vector Lattice.from_parameters convention",
                    "basis_contract_sha256": stage2_hash,
                }
            except Exception as exc:
                row.update({"s1_geometry_gate_pass": False, "s1_error": str(exc)})
        rows.append(row)
    assert_one_candidate_row_per_generation(rows)
    assert_identity_projection_consistent(rows)
    rows.sort(key=lambda row: row["candidate_id"])
    identity_manifest = {
        "schema": "scafvpa_candidate_identity_manifest_v2",
        "experiment": experiment,
        "dataset_tag": dataset_tag,
        "candidate_ids": [row["candidate_id"] for row in rows],
        "source_bundle": {name: file_fingerprint(path) for name, path in artifacts.items()},
    }
    identity_manifest["scientific_content_sha256"] = stable_json_sha256(identity_manifest)
    write_jsonl_atomic(paths["candidate"] / "candidate_manifest_imported.jsonl", rows)
    write_json_atomic(paths["candidate"] / "candidate_identity_manifest.json", identity_manifest)
    write_json_atomic(paths["candidate"] / "tokenizer_audit.json", tokenizer_audit)
    return {"experiment": experiment, "dataset_tag": dataset_tag, "num_raw_generations": len(raw_rows), "num_candidate_rows": len(rows), "candidate_identity_manifest_sha256": identity_manifest["scientific_content_sha256"]}


def relax_chgnet(experiment: str, gpu: str, *, resume: bool = False, dataset_tag: str = "round0") -> dict[str, Any]:
    from shared.physical_relaxation.dpo_chgnet_relax import run_relaxation

    paths = experiment_paths(experiment, dataset_tag)
    source = paths["candidate"] / "candidate_manifest_imported.jsonl"
    require_files(candidates=source)
    records = [row for row in read_jsonl(source) if row.get("s1_geometry_gate_pass") and row.get("s1_structure")]
    resume_preparation = None
    if dataset_tag == "fresh" and resume:
        resume_preparation = prepare_fresh_chgnet_resume(records, paths)
        if resume_preparation["reset"]:
            print(
                "[fresh-resume] archived incompatible CHGNet-derived state to "
                f"{resume_preparation['archive_path']}",
                flush=True,
            )
        else:
            print(
                "[fresh-resume] CHGNet lineage audit passed; "
                f"reusing {resume_preparation['audit']['matched_count']} work records",
                flush=True,
            )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    result = run_relaxation(records, output_dir=paths["chgnet"], device="cuda", resume=resume)
    if resume_preparation is not None:
        result["fresh_resume_preparation"] = resume_preparation
    return result


def prepare_fresh_chgnet_resume(
    records: Sequence[Mapping[str, Any]],
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    """Preserve and reset incompatible fresh CHGNet-derived state."""

    from shared.physical_relaxation.dpo_chgnet_relax import audit_relaxation_resume_state

    required = ("candidate", "chgnet", "metrics", "analysis")
    missing_keys = [key for key in required if key not in paths]
    if missing_keys:
        raise KeyError(f"fresh resume paths are missing keys: {missing_keys}")
    resolved = {key: Path(paths[key]).resolve() for key in required}
    evaluation_root = resolved["chgnet"].parent
    if any(resolved[key].parent != evaluation_root for key in ("candidate", "metrics", "analysis")):
        raise ValueError("fresh resume derived paths must share one DPO_V2_evaluation root")

    audit = audit_relaxation_resume_state(records, output_dir=resolved["chgnet"])
    if audit["duplicate_expected_candidate_ids"]:
        raise RuntimeError(
            "current fresh candidate manifest contains duplicate CHGNet candidate IDs: "
            f"{audit['duplicate_expected_candidate_ids'][:10]}"
        )
    if audit["compatible"]:
        return {"schema": "scafvpa_fresh_chgnet_resume_preparation_v2", "reset": False, "audit": audit}

    archive_root = evaluation_root / "_stale_downstream_archive"
    runtime_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + f"-{os.getpid()}"
    archive_path = archive_root / runtime_id
    archive_path.mkdir(parents=True, exist_ok=False)
    moved: dict[str, str] = {}
    destinations = {
        "chgnet": "chgnet",
        "metrics": "candidate_metrics",
        "analysis": "analysis",
    }
    for key, destination_name in destinations.items():
        source_path = resolved[key]
        if source_path.exists():
            destination = archive_path / destination_name
            shutil.move(str(source_path), str(destination))
            moved[key] = str(destination)

    manifest = {
        "schema": "scafvpa_fresh_stale_downstream_archive_v2",
        "reason": "incompatible_chgnet_resume_lineage",
        "archive_path": str(archive_path),
        "moved": moved,
        "candidate_manifest_preserved": str(resolved["candidate"]),
        "audit": audit,
    }
    write_json_atomic(archive_path / "archive_manifest.json", manifest)
    return {
        "schema": "scafvpa_fresh_chgnet_resume_preparation_v2",
        "reset": True,
        "archive_path": str(archive_path),
        "audit": audit,
    }


def precheck_cluster_split(experiment: str, *, dataset_tag: str = "round0") -> dict[str, Any]:
    from shared.physical_relaxation.dpo_chgnet_relax import relaxation_failure_state_v2

    paths = experiment_paths(experiment, dataset_tag)
    candidate_path = paths["candidate"] / "candidate_manifest_imported.jsonl"
    relax_path = paths["chgnet"] / "chgnet_relax_records_all.jsonl"
    require_files(base=BASE_CONTRACT, candidates=candidate_path, chgnet=relax_path)
    base = read_json(BASE_CONTRACT)
    parser_geometry = base["parser_geometry_contract"]
    vpa_domain = base["mp20_volume_per_atom_domain_support_A3"]
    identity_manifest = read_json(paths["candidate"] / "candidate_identity_manifest.json")
    relax = {str(row["candidate_id"]): row for row in read_jsonl(relax_path)}
    rows = []
    for source in read_jsonl(candidate_path):
        row = dict(source)
        result = relax.get(str(row["candidate_id"]))
        if result is None:
            row.update({"strict_relax_success": False, "s2_geometry_gate_pass": False, "s2_structure_only_precheck_pass": False})
            rows.append(row)
            continue
        compact = result.get("s2_structure") or {}
        s2_payload = compact.get("pymatgen_structure") or compact
        row["s2_structure"] = s2_payload
        try:
            s2_gate = geometry_gate_v2(s2_payload, parser_contract=parser_geometry, mp20_vpa_range=(vpa_domain["min"], vpa_domain["max"]))
        except Exception as exc:
            s2_gate = {"physical_geometry_gate_pass": False, "failure_code": "s2_geometry_exception", "error": str(exc)}
        row["s2_geometry"] = s2_gate
        row["s2_geometry_gate_pass"] = bool(s2_gate.get("physical_geometry_gate_pass"))
        row["s2_structure_only_precheck_pass"] = row["s2_geometry_gate_pass"]
        failure = relaxation_failure_state_v2(
            runtime_success=bool(result.get("runtime_success")),
            unsupported_element="unsupported_element" in result.get("failure_flags", []),
            optimizer_converged=bool(result.get("optimizer_converged")),
            optimizer_steps=int(result.get("optimizer_steps", -1)),
            configured_steps=int(result.get("config", {}).get("steps", 500)),
            max_force_eV_per_A=result.get("max_force_eV_per_A"),
            fmax_eV_per_A=float(result.get("config", {}).get("fmax_eV_per_A", 0.1)),
            final_geometry_gate_pass=row["s2_geometry_gate_pass"],
            natom_preserved=bool(result.get("natom_preserved")),
            composition_preserved=bool(result.get("composition_preserved")),
            species_index_preserved=bool(result.get("species_index_preserved")),
            finite_energy_and_forces=bool(result.get("finite_energy_and_forces")),
            relax_cell=bool(result.get("config", {}).get("relax_cell", True)),
            stress_available=bool(result.get("stress_available")),
            stress_finite=bool(result.get("stress_finite")),
        )
        row.update(failure)
        row.update({
            "final_energy_total_eV": result.get("final_energy_total_eV"),
            "max_force_eV_per_A": result.get("max_force_eV_per_A"),
            "basis_contract_12": {
                "status": "preserved",
                "source": "ASE/CHGNet in-place optimization preserves atoms ordering and row-vector cell basis",
                "basis_contract_sha256": stable_json_sha256(result.get("config", {})),
            },
        })
        rows.append(row)
    clustered, cluster_manifest, clusters = leakage_cluster_records(rows)
    if dataset_tag == "round0":
        split_rows, split_manifest = apply_leakage_split_v2(
            clustered,
            candidate_identity_manifest_sha256=identity_manifest["scientific_content_sha256"],
            leakage_cluster_manifest_sha256=stable_json_sha256(cluster_manifest),
        )
    else:
        from shared.rtmp_preference_mining.dpo_v2_evaluation import build_leakage_groups_v2

        group_mapping, union_contract = build_leakage_groups_v2(clustered)
        split_rows = []
        for source in clustered:
            row = dict(source)
            row["leakage_group_id"] = group_mapping[str(row["candidate_id"])]
            row["group_split"] = "fresh"
            split_rows.append(row)
        split_manifest = {
            "schema": "scafvpa_fresh_leakage_manifest_v2",
            "dataset_tag": "fresh",
            "split_performed": False,
            "candidate_identity_manifest_sha256": identity_manifest["scientific_content_sha256"],
            "leakage_cluster_manifest_sha256": stable_json_sha256(cluster_manifest),
            "union_contract_sha256": stable_json_sha256(union_contract),
        }
    paths["metrics"].mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(paths["metrics"] / "candidate_split_input.jsonl", split_rows)
    write_jsonl_atomic(paths["metrics"] / "leakage_s2_clusters.jsonl", clusters)
    write_json_atomic(paths["metrics"] / "leakage_cluster_manifest.json", cluster_manifest)
    write_json_atomic(paths["metrics"] / "split_manifest.json", split_manifest)
    return {"experiment": experiment, "dataset_tag": dataset_tag, "num_candidates": len(split_rows), "num_leakage_clusters": len(clusters), "actual_raw_generation_ratio": split_manifest.get("actual_raw_generation_ratio")}


def compute_raw_metrics(experiment: str, *, dataset_tag: str = "round0") -> dict[str, Any]:
    paths = experiment_paths(experiment, dataset_tag)
    source_path = paths["metrics"] / "candidate_split_input.jsonl"
    require_files(candidates=source_path)
    rows, c01_count, c12_count = [], 0, 0
    for source in read_jsonl(source_path):
        row = dict(source)
        row.update({"c01_raw_computable": False, "c12_raw_computable": False, "c12_scaler_eligible": False})
        if row.get("s0_geometry_gate_pass") and row.get("s1_geometry_gate_pass"):
            try:
                raw = raw_structure_difference_v2(
                    row["s0_structure"], row["s1_structure"], candidate_id=row["candidate_id"],
                    source_stage="S0", basis_contract=row["basis_contract_01"], hungarian_audit=False,
                )
                row.update({"c01_raw": raw, "c01_raw_computable": True})
                c01_count += 1
            except Exception as exc:
                row["c01_raw_error"] = str(exc)
        if row.get("s1_geometry_gate_pass") and row.get("s2_geometry_gate_pass") and row.get("s2_structure"):
            try:
                raw = raw_structure_difference_v2(
                    row["s1_structure"], row["s2_structure"], candidate_id=row["candidate_id"],
                    source_stage="S1", basis_contract=row["basis_contract_12"], hungarian_audit=True,
                )
                row.update({"c12_raw": raw, "c12_raw_computable": True, "c12_scaler_eligible": bool(row.get("strict_relax_success"))})
                c12_count += 1
            except Exception as exc:
                row["c12_raw_error"] = str(exc)
        rows.append(row)
    write_jsonl_atomic(paths["metrics"] / "raw_metrics_v2.jsonl", rows)
    return {"experiment": experiment, "num_c01_raw_computable": c01_count, "num_c12_raw_computable": c12_count}


def freeze_group_scalers(experiment: str) -> dict[str, Any]:
    paths = experiment_paths(experiment)
    source = paths["metrics"] / "raw_metrics_v2.jsonl"
    require_files(raw_metrics=source, base=BASE_CONTRACT, split=paths["metrics"] / "split_manifest.json")
    rows = list(read_jsonl(source))
    c01_pool = [row for row in rows if row.get("group_split") == "train" and row.get("c01_raw_computable") and row.get("s0_geometry_gate_pass") and row.get("s1_geometry_gate_pass")]
    c12_pool = [row for row in rows if row.get("group_split") == "train" and row.get("c12_scaler_eligible") and row.get("s1_geometry_gate_pass") and row.get("s2_geometry_gate_pass")]
    scales = {
        "dX01": fit_p95_v2([row["c01_raw"]["dX"] for row in c01_pool], component="dX01", unit="angstrom", zero_atol=1e-12),
        "dG01": fit_p95_v2([row["c01_raw"]["dG"] for row in c01_pool], component="dG01", unit="dimensionless", zero_atol=1e-12),
        "dX12": fit_p95_v2([row["c12_raw"]["dX"] for row in c12_pool], component="dX12", unit="angstrom", zero_atol=1e-12),
        "dG12": fit_p95_v2([row["c12_raw"]["dG"] for row in c12_pool], component="dG12", unit="dimensionless", zero_atol=1e-12),
    }
    contract = {
        "schema": "scafvpa_group_scaler_contract_v2", "experiment": experiment,
        "scales": scales, "percentile_method": "linear", "normalization_clip": 2.0,
        "split_manifest_sha256": stable_json_sha256(read_json(paths["metrics"] / "split_manifest.json")),
        "geometry_contract_sha256": read_json(BASE_CONTRACT)["scientific_content_sha256"],
        "input_manifest_sha256": stable_json_sha256(rows),
    }
    contract["group_scaler_contract_sha256"] = stable_json_sha256(contract)
    write_json_atomic(paths["metrics"] / "group_scaler_contract_v2.json", contract)
    return contract


def finalize_candidate_metrics(experiment: str, *, dataset_tag: str = "round0") -> dict[str, Any]:
    paths = experiment_paths(experiment, dataset_tag)
    raw_path = paths["metrics"] / "raw_metrics_v2.jsonl"
    scaler_path = (
        paths["metrics"] / "group_scaler_contract_v2.json"
        if dataset_tag == "round0"
        else experiment_paths(experiment, "round0")["metrics"] / "group_scaler_contract_v2.json"
    )
    require_files(raw=raw_path, scaler=scaler_path, base=BASE_CONTRACT, hull_lock=HULL_APPROVED, mp20_index=MP20_INDEX)
    rows = list(read_jsonl(raw_path))
    scaler = read_json(scaler_path)
    diagram, _ = load_verified_phase_diagram(HULL_PATH, HULL_APPROVED)
    for row in rows:
        row["c01_normalized_valid"] = False
        row["c12_normalized_valid"] = False
        if row.get("c01_raw_computable"):
            row["c01"] = combined_c_metric_v2(row["c01_raw"], displacement_scale=scaler["scales"]["dX01"], gram_scale=scaler["scales"]["dG01"])
            row["c01_normalized_valid"] = True
        if row.get("c12_raw_computable") and row.get("strict_relax_success"):
            row["c12"] = combined_c_metric_v2(row["c12_raw"], displacement_scale=scaler["scales"]["dX12"], gram_scale=scaler["scales"]["dG12"])
            row["c12_normalized_valid"] = True
        row["normalized_metrics_valid"] = bool(row["c01_normalized_valid"] and row["c12_normalized_valid"])
        row["execution_tier"] = execution_tier_v2(row)
        row.update(audit_execution_failure_v2(row, row["execution_tier"]))
        validate_execution_failure_audit_v2(row)
        if row.get("s2_structure") and row.get("final_energy_total_eV") is not None:
            try:
                from pymatgen.core import Structure

                structure = Structure.from_dict(row["s2_structure"])
                row.update(mixed_proxy_v2(
                    final_energy_total_eV=float(row["final_energy_total_eV"]), natom=len(structure),
                    composition=structure.composition, phase_diagram=diagram,
                    hull_lock_sha256=read_json(HULL_APPROVED)["sha256"],
                    chgnet_checkpoint_sha256=CHGNET_CHECKPOINT_SHA256,
                ))
                row.update(novelty_against_mp20_v2(structure, MP20_INDEX))
            except Exception as exc:
                row.update({"mixed_proxy_valid": False, "mixed_proxy_tier": "MHX", "novelty_valid": False, "novelty_tier": "NX", "evaluation_error": str(exc)})
        else:
            row.update({"mixed_proxy_valid": False, "mixed_proxy_tier": "MHX", "novelty_valid": False, "novelty_tier": "NX"})
        row["evaluation_complete"] = bool(row.get("mixed_proxy_valid") and row.get("novelty_valid"))
    evaluated, cluster_manifest, clusters = evaluation_cluster_records(rows)
    write_jsonl_atomic(paths["metrics"] / "candidate_metrics_v2.jsonl", evaluated)
    write_jsonl_atomic(paths["metrics"] / "evaluation_s2_clusters.jsonl", clusters)
    write_json_atomic(paths["metrics"] / "evaluation_cluster_manifest.json", cluster_manifest)
    return {"experiment": experiment, "dataset_tag": dataset_tag, "num_records": len(evaluated), "num_execution_e0": sum(row["execution_tier"] == "E0" for row in evaluated), "num_core": sum(bool(row["core_candidate_eligible"]) for row in evaluated), "num_evaluation_clusters": len(clusters)}


def freeze_preference_contract(experiment: str) -> dict[str, Any]:
    paths = experiment_paths(experiment)
    metrics_path = paths["metrics"] / "candidate_metrics_v2.jsonl"
    require_files(metrics=metrics_path, scaler=paths["metrics"] / "group_scaler_contract_v2.json")
    rows = list(read_jsonl(metrics_path))
    pool = [row for row in rows if row.get("group_split") == "train" and row.get("core_candidate_eligible")]
    contract = fit_preference_contract_v2([row["c01"] for row in pool], [row["c12"] for row in pool])
    contract.update({
        "schema": "scafvpa_group_preference_contract_v2", "experiment": experiment,
        "stability_signal_source": "chgnet_mp_mixed_proxy_with_optional_strict_dft_calibration",
        "mh01_activation_owned_by": "group_mh01_calibration_contract_v2.json",
        "core_train_candidate_count": len(pool),
        "group_scaler_contract_sha256": read_json(paths["metrics"] / "group_scaler_contract_v2.json")["group_scaler_contract_sha256"],
    })
    contract["group_preference_contract_sha256"] = stable_json_sha256(contract)
    q25, q75 = contract["repair_tiers"]["q25"], contract["repair_tiers"]["q75"]
    for row in rows:
        row["repair_tier"] = repair_tier(float(row["c01"]), q25, q75) if row.get("core_candidate_eligible") else None
    provisional_group_hash = stable_json_sha256(
        {
            "experiment": experiment,
            "scaler": contract["group_scaler_contract_sha256"],
            "preference": contract["group_preference_contract_sha256"],
        }
    )
    # Use the same authoritative generator in count-only mode before writing the
    # formal SQLite graph.
    pairability = {}
    for split in ("train", "validation"):
        pairability[split] = sum(
            1
            for _ in iter_edges_v2(
                [row for row in rows if row.get("group_split") == split],
                preference_contract=contract,
                mh01_calibration_contract=disabled_calibration_contract_v2(experiment, reason="missing"),
                group_contract_sha256=provisional_group_hash,
                metric_version="scafvpa_metric_v2",
                count_only=True,
            )
        )
    contract["baseline_12_class_pairability_precheck"] = pairability
    if pairability["train"] == 0 or pairability["validation"] == 0:
        raise RuntimeError(f"preference contract is not pairable in both splits: {pairability}")
    contract["group_preference_contract_sha256"] = stable_json_sha256(
        {key: value for key, value in contract.items() if key != "group_preference_contract_sha256"}
    )
    write_json_atomic(paths["metrics"] / "group_preference_contract_v2.json", contract)
    write_jsonl_atomic(paths["metrics"] / "candidate_metrics_with_repair_tier_v2.jsonl", rows)
    return contract


def freeze_mh01_calibration(
    experiment: str,
    *,
    no_calibration: bool,
    calibration_jsonl: Path | None,
) -> dict[str, Any]:
    """Freeze the explicit strict-calibration state used by preference mining."""

    paths = experiment_paths(experiment)
    metrics_path = paths["metrics"] / "candidate_metrics_with_repair_tier_v2.jsonl"
    require_files(metrics=metrics_path, hull_lock=HULL_APPROVED)
    formal_rows = list(read_jsonl(metrics_path))
    if no_calibration:
        calibration_rows = None
        calibration_source = None
    else:
        if calibration_jsonl is None:
            raise ValueError("calibration_jsonl is required unless --no-calibration is explicit")
        require_files(calibration_jsonl=calibration_jsonl)
        calibration_rows = list(read_jsonl(calibration_jsonl))
        fingerprint = file_fingerprint(calibration_jsonl)
        calibration_source = {
            "path": fingerprint["path"],
            "byte_count": int(fingerprint["bytes"]),
            "sha256": fingerprint["sha256"],
        }
    contract = freeze_mh01_calibration_contract_v2(
        experiment=experiment,
        calibration_rows=calibration_rows,
        formal_candidate_rows=formal_rows,
        expected_chgnet_checkpoint_sha256=CHGNET_CHECKPOINT_SHA256,
        expected_hull_lock_sha256=read_json(HULL_APPROVED)["sha256"],
        calibration_source=calibration_source,
    )
    write_json_atomic(paths["metrics"] / "group_mh01_calibration_contract_v2.json", contract)
    return contract


def build_preferences(experiment: str, *, supported_atomic_numbers: Sequence[int] | None = None) -> dict[str, Any]:
    paths = experiment_paths(experiment)
    metrics_path = paths["metrics"] / "candidate_metrics_with_repair_tier_v2.jsonl"
    preference_path = paths["metrics"] / "group_preference_contract_v2.json"
    scaler_path = paths["metrics"] / "group_scaler_contract_v2.json"
    calibration_path = paths["metrics"] / "group_mh01_calibration_contract_v2.json"
    require_files(metrics=metrics_path, preference_contract=preference_path, scaler=scaler_path, mh01_calibration=calibration_path)
    if supported_atomic_numbers is None:
        smoke_path = BASE_DIR / "chgnet_element_smoke_v2.json"
        require_files(chgnet_element_smoke=smoke_path)
        smoke = read_json(smoke_path)
        if not smoke.get("all_passed"):
            raise RuntimeError("CHGNet element smoke contract did not pass")
        supported_atomic_numbers = list(map(int, smoke["supported_atomic_numbers"]))
    preference_contract = read_json(preference_path)
    calibration_contract = read_json(calibration_path)
    group_contract = {
        "schema": "scafvpa_group_contract_v2",
        "experiment": experiment,
        "scaler_contract_sha256": read_json(scaler_path)["group_scaler_contract_sha256"],
        "preference_contract_sha256": preference_contract["group_preference_contract_sha256"],
        "mh01_calibration_contract_sha256": calibration_contract["mh01_calibration_contract_sha256"],
        "base_contract_sha256": read_json(BASE_CONTRACT)["scientific_content_sha256"],
    }
    group_hash = stable_json_sha256(group_contract)
    write_json_atomic(paths["metrics"] / "group_contract_v2.json", {**group_contract, "group_contract_sha256": group_hash})
    paths["preference"].mkdir(parents=True, exist_ok=True)
    sft_meta = read_json(SFT_META)
    tokenizer, _ = load_scafvpa_tokenizer(TOKENIZER_PATH, padding_side="right", meta=sft_meta)
    prompt_contract = prompt_contract_v2(tokenizer, trl_version="1.0.0")
    write_json_atomic(paths["preference"] / "prompt_contract_v2.json", prompt_contract)
    return build_preference_outputs_v2(
        list(read_jsonl(metrics_path)), output_dir=paths["preference"],
        preference_contract=preference_contract, group_contract_sha256=group_hash,
        mh01_calibration_contract=calibration_contract,
        metric_version="scafvpa_metric_v2", prompt_contract_sha256=prompt_contract["prompt_contract_sha256"],
        supported_atomic_numbers=supported_atomic_numbers,
    )


def status(experiment: str) -> dict[str, Any]:
    return {name: {"path": str(path), "exists": path.exists()} for name, path in experiment_paths(experiment).items()}


def analyze_fresh(experiment: str) -> dict[str, Any]:
    from shared.generation_evaluation.dpo_v2_analysis import compare_round0_fresh_v2, proxy_sun_v2

    round0_paths = experiment_paths(experiment, "round0")
    fresh_paths = experiment_paths(experiment, "fresh")
    round0_metrics = round0_paths["metrics"] / "candidate_metrics_v2.jsonl"
    fresh_metrics = fresh_paths["metrics"] / "candidate_metrics_v2.jsonl"
    preference_contract = round0_paths["metrics"] / "group_preference_contract_v2.json"
    require_files(round0=round0_metrics, fresh=fresh_metrics, preference_contract=preference_contract)
    round0 = list(read_jsonl(round0_metrics))
    fresh = list(read_jsonl(fresh_metrics))
    q25 = float(read_json(preference_contract)["repair_tiers"]["q25"])
    result = compare_round0_fresh_v2(round0, fresh, round0_q25=q25)
    result["round0_proxy_sun"] = proxy_sun_v2(round0)
    result["fresh_proxy_sun"] = proxy_sun_v2(fresh)
    fresh_paths["analysis"].mkdir(parents=True, exist_ok=True)
    write_json_atomic(fresh_paths["analysis"] / "round0_vs_fresh_v2.json", result)
    return result


def build_golden() -> dict[str, Any]:
    from shared.runtime_support.dpo_v2_golden import build_pending_golden_v2

    candidate_paths = [
        experiment_paths(experiment)["metrics"] / "candidate_metrics_with_repair_tier_v2.jsonl"
        for experiment in sorted(EXPERIMENTS)
    ]
    pair_paths = [
        experiment_paths(experiment)["preference"] / "selected_edges.jsonl"
        for experiment in sorted(EXPERIMENTS)
    ]
    require_files(**{f"candidate_{index}": path for index, path in enumerate(candidate_paths)})
    require_files(**{f"pair_{index}": path for index, path in enumerate(pair_paths)})
    return build_pending_golden_v2(
        candidate_paths=candidate_paths,
        pair_paths=pair_paths,
        output_dir=GOLDEN_ROOT,
    )


def approve_golden(review_token: str) -> dict[str, Any]:
    from shared.runtime_support.dpo_v2_golden import approve_pending_golden_v2

    return approve_pending_golden_v2(output_dir=GOLDEN_ROOT, review_token=review_token)


def verify_golden() -> dict[str, Any]:
    from shared.runtime_support.dpo_v2_golden import verify_golden_v2

    return verify_golden_v2(output_dir=GOLDEN_ROOT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ScafVPA DPO V2 scientific closed-loop pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function in (("inspect-hull-lock-v2", lambda _: inspect_hull()), ("approve-hull-lock-v2", lambda _: approve_hull()), ("freeze-base-contracts-v2", lambda _: freeze_base_contracts()), ("prepare-mp20-index-v2", lambda _: prepare_mp20_index())):
        child = sub.add_parser(name)
        child.set_defaults(function=function)
    smoke = sub.add_parser("smoke-test-chgnet-elements-v2")
    smoke.add_argument("--gpu", required=True)
    smoke.set_defaults(function=lambda args: smoke_test_chgnet_elements(args.gpu))
    golden = sub.add_parser("build-golden-pending-v2")
    golden.set_defaults(function=lambda _: build_golden())
    approve = sub.add_parser("approve-golden-v2")
    approve.add_argument("--review-token", required=True)
    approve.set_defaults(function=lambda args: approve_golden(args.review_token))
    verify = sub.add_parser("verify-golden-v2")
    verify.set_defaults(function=lambda _: verify_golden())
    def experiment_command(name: str, function: Any) -> argparse.ArgumentParser:
        child = sub.add_parser(name)
        child.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
        child.set_defaults(function=function)
        return child
    imported = experiment_command("import-candidates-v2", lambda args: import_candidates(args.experiment, dataset_tag=args.dataset_tag, upstream_root=args.upstream_root))
    imported.add_argument("--dataset-tag", choices=("round0", "fresh"), default="round0")
    imported.add_argument("--upstream-root", type=Path, default=None, help="Required for fresh; root containing 1_raw_sample/2_eval_funnel/3_run_stage2")
    relax = experiment_command("relax-chgnet-v2", lambda args: relax_chgnet(args.experiment, args.gpu, resume=args.resume, dataset_tag=args.dataset_tag))
    relax.add_argument("--gpu", required=True)
    relax.add_argument("--resume", action="store_true")
    relax.add_argument("--dataset-tag", choices=("round0", "fresh"), default="round0")
    precheck = experiment_command("precheck-cluster-split-v2", lambda args: precheck_cluster_split(args.experiment, dataset_tag=args.dataset_tag))
    precheck.add_argument("--dataset-tag", choices=("round0", "fresh"), default="round0")
    raw = experiment_command("compute-raw-metrics-v2", lambda args: compute_raw_metrics(args.experiment, dataset_tag=args.dataset_tag))
    raw.add_argument("--dataset-tag", choices=("round0", "fresh"), default="round0")
    experiment_command("freeze-group-scalers-v2", lambda args: freeze_group_scalers(args.experiment))
    finalized = experiment_command("finalize-candidate-metrics-v2", lambda args: finalize_candidate_metrics(args.experiment, dataset_tag=args.dataset_tag))
    finalized.add_argument("--dataset-tag", choices=("round0", "fresh"), default="round0")
    experiment_command("freeze-group-preference-contracts-v2", lambda args: freeze_preference_contract(args.experiment))
    mh01 = experiment_command(
        "freeze-mh01-calibration-v2",
        lambda args: freeze_mh01_calibration(
            args.experiment,
            no_calibration=args.no_calibration,
            calibration_jsonl=args.calibration_jsonl,
        ),
    )
    mh01_source = mh01.add_mutually_exclusive_group(required=True)
    mh01_source.add_argument("--no-calibration", action="store_true")
    mh01_source.add_argument("--calibration-jsonl", type=Path)
    experiment_command("build-preferences-v2", lambda args: build_preferences(args.experiment))
    experiment_command("status-v2", lambda args: status(args.experiment))
    experiment_command("analyze-fresh-v2", lambda args: analyze_fresh(args.experiment))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = args.function(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
