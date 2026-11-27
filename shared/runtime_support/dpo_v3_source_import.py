"""Fail-closed import of frozen DPO V2 round0 artifacts into RTMP_V3."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import math
from typing import Any, Iterable, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import file_fingerprint, stable_json_sha256
from shared.repair_metrics.dpo_v2_contracts import build_candidate_identity, build_processing_attempt


class SourceContractError(RuntimeError):
    """Raised when V2 cannot be used as a homogeneous frozen source."""


V2_FITTED_FIELDS = {
    "group_split",
    "preference_split",
    "c01",
    "c12",
    "normalized_dx01",
    "normalized_dg01",
    "normalized_dx12",
    "normalized_dg12",
    "repair_tier",
    "m01",
    "m_adj",
    "m_same",
    "epsilon12",
    "u12",
    "evaluation_s2_cluster_id",
    "pair_cap_cluster_id",
    "core_candidate_eligible",
    "execution_tier",
    "evaluation_complete",
}

REQUIRED_IDENTITY_FIELDS = {"candidate_id", "experiment", "raw_generation_id"}
RAW_METRIC_ALIASES = {
    "dX01": ("dX01", "dx01", "dX01_A"),
    "dG01": ("dG01", "dg01"),
    "dX12": ("dX12", "dx12", "dX12_A"),
    "dG12": ("dG12", "dg12"),
}
STRUCTURE_ALIASES = {
    "s0": ("s0", "s0_structure", "structure_s0"),
    "s1": ("s1", "s1_structure", "structure_s1"),
    "s2": ("s2", "s2_structure", "structure_s2", "final_structure"),
}


def _first_present(row: Mapping[str, Any], names: Sequence[str]) -> tuple[str, Any] | None:
    for name in names:
        if name in row and row[name] is not None:
            return name, row[name]
    return None


def _first_nonempty_text(row: Mapping[str, Any], names: Sequence[str]) -> str | None:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return name
    return None


def _raw_metric_unavailability_reason(row: Mapping[str, Any], metric: str) -> str | None:
    """Classify why a V2 raw metric was not computed, without fitted V2 labels.

    ``raw_metrics_v2.jsonl`` is written before ``execution_tier`` and the final
    failure audit exist.  Its authoritative evidence is therefore the staged
    availability/geometry predicates plus the metric-specific exception field.
    Missing keys are deliberately not treated as ``False``: a structurally blank
    row must remain a hard source-contract failure.
    """

    if metric not in {"c01", "c12"}:
        raise ValueError(f"unsupported raw metric: {metric}")
    ordered_predicates: list[tuple[str, str]] = [
        ("s0_available", "s0_unavailable"),
        ("s0_geometry_gate_pass", "s0_geometry_gate_failed"),
        ("diffusion_runtime_success", "diffusion_runtime_failure"),
        ("s1_available", "s1_unavailable"),
        ("s1_geometry_gate_pass", "s1_geometry_gate_failed"),
    ]
    if metric == "c12":
        ordered_predicates.extend(
            [
                ("s2_geometry_gate_pass", "s2_geometry_gate_failed"),
                ("s2_structure_only_precheck_pass", "s2_structure_precheck_failed"),
            ]
        )
    for field, reason in ordered_predicates:
        if field in row and row[field] is False:
            return reason
    error_field = f"{metric}_raw_error"
    if _first_nonempty_text(row, (error_field,)) is not None:
        return error_field
    # Compatibility with early upstream failures whose funnel audit predates the
    # stage predicates.  A named field must contain a non-empty value; mere key
    # presence never makes an otherwise blank row valid.
    required_predicates = {
        "s0_available", "s0_geometry_gate_pass", "diffusion_attempt_created",
        "diffusion_runtime_success", "s1_available", "s1_geometry_gate_pass",
    }
    if metric == "c12":
        required_predicates.add("s2_geometry_gate_pass")
    # A legacy explicit failure may fill in an older row whose stage predicates
    # were not yet materialized.  It must not override a fully populated set of
    # successful predicates, because that would conceal a missing computation.
    if required_predicates.issubset(row):
        return None
    explicit = _first_nonempty_text(row, ("failure_code", "failure_stage", "primary_failure_code"))
    if explicit is not None:
        return f"explicit_{explicit}"
    tier = row.get("execution_tier")
    return f"explicit_execution_tier_{tier}" if tier in {"E1", "E2", "E3", "E4"} else None


def candidate_source_projection(row: Mapping[str, Any]) -> dict[str, Any]:
    """Remove every V2 train-fitted label while retaining raw scientific data."""

    projected = {key: value for key, value in row.items() if key not in V2_FITTED_FIELDS}
    c01_raw = row.get("c01_raw") if isinstance(row.get("c01_raw"), Mapping) else {}
    c12_raw = row.get("c12_raw") if isinstance(row.get("c12_raw"), Mapping) else {}
    raw_components = {
        "dX01": _first_present(row, RAW_METRIC_ALIASES["dX01"]),
        "dG01": _first_present(row, RAW_METRIC_ALIASES["dG01"]),
        "dX12": _first_present(row, RAW_METRIC_ALIASES["dX12"]),
        "dG12": _first_present(row, RAW_METRIC_ALIASES["dG12"]),
    }
    nested_fallback = {
        "dX01": c01_raw.get("dX"), "dG01": c01_raw.get("dG"),
        "dX12": c12_raw.get("dX"), "dG12": c12_raw.get("dG"),
    }
    for name, located in raw_components.items():
        value = located[1] if located is not None else nested_fallback[name]
        if value is not None:
            projected[name] = value
    projected["source_projection_schema"] = "scafvpa_v2_round0_projection_v3"
    return projected


def capture_file_snapshot(path: Path | str) -> dict[str, Any]:
    fingerprint = file_fingerprint(path)
    return {
        "schema": "scafvpa_source_file_snapshot_v3",
        "path": fingerprint["path"],
        "byte_count": int(fingerprint["bytes"]),
        "sha256": fingerprint["sha256"],
    }


def verify_file_snapshot(path: Path | str, expected: Mapping[str, Any]) -> None:
    observed = capture_file_snapshot(path)
    for field in ("byte_count", "sha256"):
        if observed[field] != expected.get(field):
            raise SourceContractError(f"V2 source file changed: {path} ({field})")


def assert_three_group_processing_contracts(manifests: Mapping[str, Mapping[str, Any]]) -> str:
    if len(manifests) != 3:
        raise SourceContractError("three-group source contract requires exactly three experiments")
    values = {str(row.get("processing_contract_sha256", "")) for row in manifests.values()}
    if "" in values or len(values) != 1:
        raise SourceContractError("three-group processing contracts are missing or inconsistent")
    return next(iter(values))


def assert_source_group_complete(
    rows: Sequence[Mapping[str, Any]],
    *,
    experiment: str,
    expected_raw_generation_ids: set[str],
    verify_identity_and_attempt: bool = False,
) -> dict[str, Any]:
    if not rows:
        raise SourceContractError(f"{experiment}: empty V2 source")
    seen_candidates: set[str] = set()
    seen_raw: set[str] = set()
    availability_counts: Counter[str] = Counter()
    c01_reason_counts: Counter[str] = Counter()
    c12_reason_counts: Counter[str] = Counter()
    for index, row in enumerate(rows):
        missing_identity = sorted(REQUIRED_IDENTITY_FIELDS - set(row))
        if missing_identity:
            raise SourceContractError(f"{experiment}: row {index} missing identity fields {missing_identity}")
        if row["experiment"] != experiment:
            raise SourceContractError(f"{experiment}: foreign experiment row")
        candidate_id = str(row["candidate_id"])
        raw_id = str(row["raw_generation_id"])
        if candidate_id in seen_candidates:
            raise SourceContractError(f"{experiment}: duplicate candidate_id {candidate_id}")
        seen_candidates.add(candidate_id)
        if raw_id in seen_raw:
            raise SourceContractError(
                f"{experiment}: candidate_rows_per_raw_generation != 1 for {raw_id}"
            )
        seen_raw.add(raw_id)
        if verify_identity_and_attempt:
            expected_identity = build_candidate_identity(experiment, raw_id)["candidate_id"]
            if candidate_id != expected_identity:
                raise SourceContractError(
                    f"{experiment}: {raw_id} candidate_id does not match the frozen identity formula"
                )
            required_attempt_fields = (
                "processing_attempt_id", "raw_record_sha256", "funnel_contract_sha256",
                "stage2_contract_sha256", "processing_contract_sha256",
                "diffusion_attempt_created", "stage2_interface_success", "diffusion_runtime_success",
            )
            missing_attempt = [field for field in required_attempt_fields if field not in row]
            if missing_attempt:
                raise SourceContractError(
                    f"{experiment}: {candidate_id} missing processing-attempt fields {missing_attempt}"
                )
            expected_attempt = build_processing_attempt(
                candidate_id=candidate_id,
                eval_id=row.get("eval_id"),
                raw_record_sha256=str(row["raw_record_sha256"]),
                stage2_input_sha256=row.get("stage2_input_sha256"),
                funnel_contract_sha256=str(row["funnel_contract_sha256"]),
                stage2_contract_sha256=str(row["stage2_contract_sha256"]),
                processing_contract_sha256=str(row["processing_contract_sha256"]),
            )["processing_attempt_id"]
            if str(row["processing_attempt_id"]) != expected_attempt:
                raise SourceContractError(f"{experiment}: {candidate_id} processing_attempt_id mismatch")
            attempt_created = bool(row["diffusion_attempt_created"])
            if attempt_created != (row.get("eval_id") is not None):
                raise SourceContractError(
                    f"{experiment}: {candidate_id} diffusion attempt/eval_id state is inconsistent"
                )
            if bool(row["diffusion_runtime_success"]) and not (
                attempt_created and bool(row["stage2_interface_success"])
            ):
                raise SourceContractError(
                    f"{experiment}: {candidate_id} runtime success lacks a valid diffusion attempt"
                )
        for field in ("c01_raw_computable", "c12_raw_computable"):
            if field not in row or not isinstance(row[field], bool):
                raise SourceContractError(
                    f"{experiment}: {candidate_id} requires an explicit boolean {field}"
                )
        if "c12_scaler_eligible" in row and not isinstance(row["c12_scaler_eligible"], bool):
            raise SourceContractError(
                f"{experiment}: {candidate_id} requires a boolean c12_scaler_eligible"
            )
        c01_computable = row["c01_raw_computable"]
        c12_computable = row["c12_raw_computable"]
        availability_counts[
            "both" if c01_computable and c12_computable
            else "c01_only" if c01_computable
            else "c12_only" if c12_computable
            else "neither"
        ] += 1
        projection = candidate_source_projection(row)
        if c01_computable:
            if row.get("s0_geometry_gate_pass") is not True or row.get("s1_geometry_gate_pass") is not True:
                raise SourceContractError(
                    f"{experiment}: {candidate_id} has computable c01 despite a failed/missing S0-S1 geometry predicate"
                )
            _assert_raw_metric_contract(row, metric_field="c01_raw", source_stage="S0", candidate_id=candidate_id)
            for component in ("dX01", "dG01"):
                value = projection.get(component)
                if value is None:
                    raise SourceContractError(f"{experiment}: {candidate_id} missing computable raw metric {component}")
                raw_name = "dX" if component.startswith("dX") else "dG"
                nested_value = float(row["c01_raw"][raw_name])
                if not math.isfinite(float(value)) or float(value) < 0 or not math.isclose(
                    float(value), nested_value, rel_tol=1e-10, abs_tol=1e-12
                ):
                    raise SourceContractError(f"{experiment}: {candidate_id} inconsistent {component} projection")
            for stage in ("s0", "s1"):
                if _first_present(row, STRUCTURE_ALIASES[stage]) is None:
                    raise SourceContractError(f"{experiment}: {candidate_id} missing required {stage} structure")
        else:
            reason = _raw_metric_unavailability_reason(row, "c01")
            if reason is None:
                raise SourceContractError(
                    f"{experiment}: {candidate_id} has unexplained c01 raw metric absence"
                )
            c01_reason_counts[reason] += 1
        if c12_computable:
            if row.get("s1_geometry_gate_pass") is not True or row.get("s2_geometry_gate_pass") is not True:
                raise SourceContractError(
                    f"{experiment}: {candidate_id} has computable c12 despite a failed/missing S1-S2 geometry predicate"
                )
            _assert_raw_metric_contract(row, metric_field="c12_raw", source_stage="S1", candidate_id=candidate_id)
            for component in ("dX12", "dG12"):
                value = projection.get(component)
                if value is None:
                    raise SourceContractError(f"{experiment}: {candidate_id} missing computable raw metric {component}")
                raw_name = "dX" if component.startswith("dX") else "dG"
                nested_value = float(row["c12_raw"][raw_name])
                if not math.isfinite(float(value)) or float(value) < 0 or not math.isclose(
                    float(value), nested_value, rel_tol=1e-10, abs_tol=1e-12
                ):
                    raise SourceContractError(f"{experiment}: {candidate_id} inconsistent {component} projection")
            for stage in ("s1", "s2"):
                if _first_present(row, STRUCTURE_ALIASES[stage]) is None:
                    raise SourceContractError(f"{experiment}: {candidate_id} missing required {stage} structure")
            if "c12_scaler_eligible" in row and row["c12_scaler_eligible"] != bool(row.get("strict_relax_success")):
                raise SourceContractError(
                    f"{experiment}: {candidate_id} c12 scaler eligibility disagrees with strict relaxation"
                )
        else:
            if bool(row.get("c12_scaler_eligible")):
                raise SourceContractError(
                    f"{experiment}: {candidate_id} cannot be c12 scaler eligible without a computable c12"
                )
            reason = _raw_metric_unavailability_reason(row, "c12")
            if reason is None:
                raise SourceContractError(
                    f"{experiment}: {candidate_id} has unexplained c12 raw metric absence"
                )
            c12_reason_counts[reason] += 1
    if seen_raw != set(map(str, expected_raw_generation_ids)):
        missing = sorted(set(map(str, expected_raw_generation_ids)) - seen_raw)
        extra = sorted(seen_raw - set(map(str, expected_raw_generation_ids)))
        raise SourceContractError(
            f"{experiment}: raw-generation universe mismatch; missing={missing[:5]} extra={extra[:5]}"
        )
    return {
        "schema": "scafvpa_v2_raw_metric_source_audit_v3",
        "candidate_count": len(rows),
        "raw_metric_availability_counts": dict(sorted(availability_counts.items())),
        "c01_unavailable_reason_counts": dict(sorted(c01_reason_counts.items())),
        "c12_unavailable_reason_counts": dict(sorted(c12_reason_counts.items())),
        "unexplained_absence_count": 0,
        "source_integrity_pass": True,
    }


def _assert_raw_metric_contract(
    row: Mapping[str, Any], *, metric_field: str, source_stage: str, candidate_id: str
) -> None:
    raw = row.get(metric_field)
    if not isinstance(raw, Mapping):
        raise SourceContractError(f"{candidate_id}: {metric_field} is not a structured V2 raw metric")
    if raw.get("displacement_semantics") != "non_affine_internal_displacement_in_source_lattice":
        raise SourceContractError(f"{candidate_id}: {metric_field} has incompatible displacement semantics")
    if raw.get("displacement_reference_lattice") != source_stage:
        raise SourceContractError(f"{candidate_id}: {metric_field} has wrong source-lattice reference")
    basis = raw.get("basis_audit")
    if not isinstance(basis, Mapping) or basis.get("basis_correspondence_status") != "preserved_or_explicitly_transformed":
        raise SourceContractError(f"{candidate_id}: {metric_field} basis correspondence is unproven")
    translation = raw.get("translation") if isinstance(raw.get("translation"), Mapping) else raw
    if not isinstance(translation, Mapping) or not translation.get("converged"):
        raise SourceContractError(f"{candidate_id}: {metric_field} translation solver did not converge")
    objective = translation.get("objective_mean_squared_A2")
    if not isinstance(objective, (int, float)) or not math.isfinite(float(objective)) or float(objective) < 0:
        raise SourceContractError(f"{candidate_id}: {metric_field} translation objective is invalid")
    for component in ("dX", "dG"):
        value = raw.get(component)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0:
            raise SourceContractError(f"{candidate_id}: {metric_field}.{component} is invalid")
    dx_squared = float(raw["dX"]) ** 2
    objective_value = float(objective)
    tolerance = 1e-10 + 1e-8 * max(abs(dx_squared), abs(objective_value))
    if abs(dx_squared - objective_value) > tolerance:
        raise SourceContractError(
            f"{candidate_id}: {metric_field} dX is inconsistent with the mean-squared translation objective"
        )


def source_snapshot_manifest(
    *,
    experiment: str,
    file_snapshots: Iterable[Mapping[str, Any]],
    processing_contract_sha256: str,
    candidate_count: int,
    raw_generation_count: int,
) -> dict[str, Any]:
    body = {
        "schema": "scafvpa_v2_source_snapshot_manifest_v3",
        "experiment": experiment,
        "processing_contract_sha256": processing_contract_sha256,
        "candidate_count": int(candidate_count),
        "raw_generation_count": int(raw_generation_count),
        "files": sorted((dict(item) for item in file_snapshots), key=lambda item: item["path"]),
        "mixed_cached_and_recomputed_forbidden": True,
    }
    body["source_snapshot_manifest_sha256"] = stable_json_sha256(body)
    return body
