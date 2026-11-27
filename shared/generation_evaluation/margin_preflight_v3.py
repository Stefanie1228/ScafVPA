"""Fail-closed, evaluation-scoped preflight for V3 margin validation.

The immutable RTMP_V3 implementation manifest intentionally covers preference,
golden and Fresh code.  A post-hoc held-out margin evaluation must not be
blocked by an unrelated, later Fresh-only source edit.  This module therefore
binds exactly the artifacts and source files that determine held-out margins.
It does not weaken any L4b preference or DPO training contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from shared.runtime_support.dpo_candidate_io import file_fingerprint, package_versions, read_json, read_jsonl, stable_json_sha256, write_json_atomic
from shared.dpo_policy_optimization.load_dpo_model import validate_reference
from shared.dpo_policy_optimization.policy_state import MANIFEST_FILENAME, SCHEMA_VERSION, STATE_FILENAME
from shared.dpo_policy_optimization.prepare_adapter_native_reference import AUDIT_FILENAME


MARGIN_RUNTIME_SOURCE_FILES_V3 = (
    'shared/generation_evaluation/evaluate_dpo_v3.py',
    'shared/generation_evaluation/margin_preflight_v3.py',
    'shared/dpo_policy_optimization/load_dpo_model.py',
    'shared/dpo_policy_optimization/policy_state.py',
    'shared/dpo_policy_optimization/prepare_adapter_native_reference.py',
    'shared/dpo_policy_optimization/dpo_v2_runtime.py',
    'shared/llm_sampling/dpo_tokenizer_contract.py',
    'shared/runtime_support/dpo_candidate_io.py',
)

REQUIRED_SIDECAR_HASH_FIELDS_V3 = (
    "group_contract_sha256",
    "prompt_contract_sha256",
    "scaler_contract_sha256",
    "preference_contract_sha256",
    "processing_contract_sha256",
)


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"V3 margin preflight missing {label}: {path}")


def _same_fingerprint(expected: Mapping[str, Any], observed: Mapping[str, Any]) -> bool:
    return (
        int(expected.get("bytes", -1)) == int(observed.get("bytes", -2))
        and str(expected.get("sha256", "")) == str(observed.get("sha256", "missing"))
    )


def load_bound_validation_v3(
    minimal_path: Path, sidecar_path: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load the frozen validation split and verify its line-for-line sidecar."""

    rows = list(read_jsonl(minimal_path))
    sidecars = list(read_jsonl(sidecar_path))
    if len(rows) != len(sidecars) or not rows:
        raise RuntimeError(f"held-out minimal/sidecar row mismatch: {len(rows)} != {len(sidecars)}")
    seen_content_keys: set[str] = set()
    seen_pair_ids: set[str] = set()
    contract_values: dict[str, set[str]] = {
        field: set() for field in REQUIRED_SIDECAR_HASH_FIELDS_V3
    }
    for index, (row, sidecar) in enumerate(zip(rows, sidecars)):
        if set(row) != {"prompt", "chosen", "rejected"}:
            raise RuntimeError(f"held-out row {index} is not minimal DPO format")
        if not all(isinstance(row[field], str) for field in ("prompt", "chosen", "rejected")):
            raise RuntimeError(f"held-out row {index} contains a non-string DPO field")
        if row["chosen"] == row["rejected"]:
            raise RuntimeError(f"held-out row {index} has identical completions")
        if int(sidecar.get("row_index", -1)) != index:
            raise RuntimeError(f"held-out sidecar row_index mismatch at {index}")
        if sidecar.get("minimal_dpo_row_sha256") != stable_json_sha256(row):
            raise RuntimeError(f"held-out row/sidecar SHA mismatch at {index}")
        content_key = str(sidecar.get("pair_content_key", ""))
        if not content_key or content_key in seen_content_keys:
            raise RuntimeError(f"held-out duplicate/missing pair_content_key at {index}")
        seen_content_keys.add(content_key)
        pair_id = str(sidecar.get("pair_id", ""))
        if not pair_id or pair_id in seen_pair_ids:
            raise RuntimeError(f"held-out duplicate/missing pair_id at {index}")
        seen_pair_ids.add(pair_id)
        for field in REQUIRED_SIDECAR_HASH_FIELDS_V3:
            value = str(sidecar.get(field, ""))
            if not value:
                raise RuntimeError(f"held-out sidecar row {index} missing {field}")
            contract_values[field].add(value)
    inconsistent = {field: sorted(values) for field, values in contract_values.items() if len(values) != 1}
    if inconsistent:
        raise RuntimeError(f"held-out sidecar mixes scientific contracts: {inconsistent}")
    return rows, sidecars


def _runtime_source_manifest_v3() -> dict[str, Any]:
    code_root = Path("/yourpath")
    files = []
    for relative_path in MARGIN_RUNTIME_SOURCE_FILES_V3:
        path = code_root / relative_path
        _require_file(path, f"margin runtime source {relative_path}")
        fingerprint = file_fingerprint(path)
        files.append(
            {
                "relative_path": relative_path,
                "byte_count": int(fingerprint["bytes"]),
                "sha256": fingerprint["sha256"],
            }
        )
    scientific = {
        "schema": "scafvpa_margin_runtime_sources_v3",
        "files": files,
    }
    return {**scientific, "runtime_sources_sha256": stable_json_sha256(scientific)}


def _validate_policy_state_artifact_v3(
    adapter_path: Path, *, reference_audit: Mapping[str, Any]
) -> dict[str, Any]:
    manifest_path = adapter_path / MANIFEST_FILENAME
    state_path = adapter_path / STATE_FILENAME
    _require_file(manifest_path, "policy-state manifest")
    _require_file(state_path, "policy-state safetensors")
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"V3 margin policy-state schema mismatch: {manifest.get('schema_version')}")
    if manifest.get("source_reference_manifest_sha256") != stable_json_sha256(reference_audit):
        raise RuntimeError("V3 margin policy-state is bound to a different SFT reference")
    expected_state = manifest.get("state_file")
    if not isinstance(expected_state, Mapping) or expected_state.get("filename") != STATE_FILENAME:
        raise RuntimeError("V3 margin policy-state manifest has an invalid state_file record")
    observed_state = file_fingerprint(state_path)
    if not _same_fingerprint(expected_state, observed_state):
        raise RuntimeError("V3 margin policy-state safetensors differs from its manifest")
    tensors = manifest.get("tensors")
    if not isinstance(tensors, Mapping) or not tensors:
        raise RuntimeError("V3 margin policy-state manifest contains no tensors")
    parameter_count = int(manifest.get("parameter_count", -1))
    parameter_numel = int(manifest.get("parameter_numel", -1))
    tensor_numel = sum(int(spec.get("numel", -1)) for spec in tensors.values() if isinstance(spec, Mapping))
    if parameter_count != len(tensors) or parameter_numel <= 0 or tensor_numel != parameter_numel:
        raise RuntimeError("V3 margin policy-state tensor totals are inconsistent")
    return {
        "manifest": file_fingerprint(manifest_path),
        "state": observed_state,
        "parameter_count": parameter_count,
        "parameter_numel": parameter_numel,
        "source_reference_manifest_sha256": manifest["source_reference_manifest_sha256"],
    }


def preflight_margin_validation_v3(
    *,
    adapter_path: Path,
    validation_jsonl: Path,
    validation_sidecar_jsonl: Path,
    reference_path: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate all inputs that can change a held-out V3 margin result."""

    adapter_path = Path(adapter_path).resolve()
    adapter_root = adapter_path.parent
    validation_jsonl = Path(validation_jsonl).resolve()
    validation_sidecar_jsonl = Path(validation_sidecar_jsonl).resolve()
    reference_path = Path(reference_path).resolve()
    required = {
        "DPO success marker": adapter_root / "_SUCCESS.json",
        "DPO resolved config": adapter_root / "config.resolved.json",
        "DPO training provenance": adapter_root / "provenance.json",
        "DPO reload audit": adapter_root / "final_adapter_reload_audit.json",
        "validation JSONL": validation_jsonl,
        "validation sidecar": validation_sidecar_jsonl,
        "reference audit": reference_path / AUDIT_FILENAME,
    }
    for label, path in required.items():
        _require_file(path, label)

    validation_before = file_fingerprint(validation_jsonl)
    sidecar_before = file_fingerprint(validation_sidecar_jsonl)
    rows, sidecars = load_bound_validation_v3(validation_jsonl, validation_sidecar_jsonl)
    validation_fingerprint = file_fingerprint(validation_jsonl)
    sidecar_fingerprint = file_fingerprint(validation_sidecar_jsonl)
    if not _same_fingerprint(validation_before, validation_fingerprint):
        raise RuntimeError("validation preference changed while margin preflight was reading it")
    if not _same_fingerprint(sidecar_before, sidecar_fingerprint):
        raise RuntimeError("validation sidecar changed while margin preflight was reading it")
    reference_audit = validate_reference(reference_path)
    reference_audit_fingerprint = file_fingerprint(reference_path / AUDIT_FILENAME)

    success = read_json(adapter_root / "_SUCCESS.json")
    config = read_json(adapter_root / "config.resolved.json")
    provenance = read_json(adapter_root / "provenance.json")
    reload_audit = read_json(adapter_root / "final_adapter_reload_audit.json")
    if success.get("status") != "success":
        raise RuntimeError("V3 margin DPO success marker is not successful")
    recorded_adapter = success.get("final_adapter")
    if not recorded_adapter or Path(str(recorded_adapter)).resolve() != adapter_path:
        raise RuntimeError("V3 margin DPO success marker points to a different final adapter")
    if config.get("contract_version") != "v3":
        raise RuntimeError("V3 margin resolved training config is not contract_version=v3")
    length_contract = config.get("length")
    if (
        not isinstance(length_contract, Mapping)
        or int(length_contract.get("max_length", -1)) != 1024
        or length_contract.get("offending_rows") not in (None, [])
        or int(length_contract.get("truncated_token_count", 0)) != 0
    ):
        raise RuntimeError("V3 margin DPO length contract is not the frozen no-truncation contract")
    success_length = success.get("length_audit")
    if not isinstance(success_length, Mapping) or stable_json_sha256(success_length) != stable_json_sha256(length_contract):
        raise RuntimeError("V3 margin DPO success marker and length contract differ")
    if provenance.get("schema_version") != "scafvpa_adapter_native_dpo_training_provenance_v3":
        raise RuntimeError("V3 margin training provenance schema mismatch")
    if provenance.get("contract_version") != "v3":
        raise RuntimeError("V3 margin training provenance is not contract_version=v3")
    trained_versions = provenance.get("versions")
    if not isinstance(trained_versions, Mapping):
        raise RuntimeError("V3 margin training provenance is missing dependency versions")
    observed_versions = package_versions(sorted(str(name) for name in trained_versions))
    if dict(trained_versions) != observed_versions:
        raise RuntimeError(
            f"V3 margin dependency versions differ from DPO training: "
            f"trained={dict(trained_versions)} observed={observed_versions}"
        )
    trained_validation = provenance.get("validation_preference")
    if not isinstance(trained_validation, Mapping) or not _same_fingerprint(
        trained_validation, validation_fingerprint
    ):
        raise RuntimeError("validation preference differs from DPO training provenance")
    trained_reference = provenance.get("reference_audit")
    if not isinstance(trained_reference, Mapping) or not _same_fingerprint(
        trained_reference, reference_audit_fingerprint
    ):
        raise RuntimeError("SFT reference audit differs from DPO training provenance")
    if reload_audit.get("passed") is not True:
        raise RuntimeError("V3 margin final adapter reload audit did not pass")
    if Path(str(reload_audit.get("adapter_path", ""))).resolve() != adapter_path:
        raise RuntimeError("V3 margin reload audit points to a different final adapter")
    if Path(str(reload_audit.get("reference_path", ""))).resolve() != reference_path:
        raise RuntimeError("V3 margin reload audit points to a different SFT reference")
    load_audit = reload_audit.get("policy_state_load_audit")
    if not isinstance(load_audit, Mapping) or float(load_audit.get("parameter_max_abs_error", -1.0)) != 0.0:
        raise RuntimeError("V3 margin final policy-state reload was not exact")
    embedded_reload = success.get("final_adapter_reload_audit")
    if not isinstance(embedded_reload, Mapping) or stable_json_sha256(embedded_reload) != stable_json_sha256(reload_audit):
        raise RuntimeError("V3 margin DPO success marker and reload audit differ")

    policy_state = _validate_policy_state_artifact_v3(
        adapter_path, reference_audit=reference_audit
    )
    runtime_sources = _runtime_source_manifest_v3()
    contract_sets = {
        field: sorted({str(row[field]) for row in sidecars})
        for field in REQUIRED_SIDECAR_HASH_FIELDS_V3
    }
    scientific = {
        "schema": "scafvpa_margin_runtime_preflight_scientific_v3",
        "contract_version": "v3",
        "num_validation_pairs": len(rows),
        "validation": {"bytes": validation_fingerprint["bytes"], "sha256": validation_fingerprint["sha256"]},
        "validation_sidecar": {"bytes": sidecar_fingerprint["bytes"], "sha256": sidecar_fingerprint["sha256"]},
        "reference_audit_sha256": stable_json_sha256(reference_audit),
        "policy_state_manifest_sha256": policy_state["manifest"]["sha256"],
        "policy_state_sha256": policy_state["state"]["sha256"],
        "runtime_sources_sha256": runtime_sources["runtime_sources_sha256"],
        "sidecar_contracts": contract_sets,
        "dependency_versions": observed_versions,
    }
    result = {
        "schema": "scafvpa_margin_runtime_preflight_v3",
        "passed": True,
        "contract_version": "v3",
        "num_validation_pairs": len(rows),
        "inputs": {
            "validation": validation_fingerprint,
            "validation_sidecar": sidecar_fingerprint,
            "reference_audit": reference_audit_fingerprint,
            "dpo_success": file_fingerprint(adapter_root / "_SUCCESS.json"),
            "dpo_config": file_fingerprint(adapter_root / "config.resolved.json"),
            "dpo_provenance": file_fingerprint(adapter_root / "provenance.json"),
            "reload_audit": file_fingerprint(adapter_root / "final_adapter_reload_audit.json"),
        },
        "policy_state": policy_state,
        "runtime_sources": runtime_sources,
        "sidecar_contracts": contract_sets,
        "dependency_versions": observed_versions,
        "scientific_content_sha256": stable_json_sha256(scientific),
        "scope_note": (
            "This contract covers held-out margin inputs and code only; Fresh, RTMP edge mining "
            "and golden source files are intentionally outside this post-hoc evaluation scope."
        ),
    }
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        write_json_atomic(destination / "margin_runtime_preflight_v3.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight a ScafVPA V3 held-out margin evaluation")
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--validation-sidecar-jsonl", type=Path, required=True)
    parser.add_argument("--reference-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(preflight_margin_validation_v3(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
