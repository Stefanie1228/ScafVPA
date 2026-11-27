"""Strict CHGNet-to-DFT calibration contract for ScafVPA MH01 pairs.

The MP phase-diagram pickle is a frozen hull reference, not a residual
calibration set.  This module therefore enables MH01 only from explicit,
provenance-bound CHGNet/DFT pairs.  Missing or insufficient calibration keeps
the ordinary twelve-class C01 experiment available and forbids eighteen-class
export.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import stable_json_sha256


CALIBRATION_ROW_SCHEMA = "scafvpa_mh01_dft_calibration_row_v2"
CALIBRATION_CONTRACT_SCHEMA = "scafvpa_mh01_calibration_contract_v2"

MH01_CONFIG_V2: dict[str, Any] = {
    "mode": "strict_calibration",
    "enable_uncalibrated_fallback": False,
    "calibration": {
        "required": True,
        "mathematical_min_samples": 19,
        "recommended_min_samples": 100,
        "preferred_target": [500, 1000],
        "endpoint_alpha": 0.05,
        "endpoint_marginal_coverage_target": 0.95,
        "pair_union_bound_coverage_lower_target": 0.90,
        "coverage_assumption": "calibration and target candidates are approximately exchangeable",
        "coverage_limit": "marginal guarantee; not a conditional guarantee for the selected MH01 subset",
        "quantile_index_formula": "ceil((n + 1) * (1 - alpha))",
    },
    "on_missing_calibration": {
        "buffer_b_eV_per_atom": None,
        "b_is_infinite": True,
        "enable_mh01": False,
        "allow_12_class_export": True,
        "allow_18_class_export": False,
    },
    "on_insufficient_calibration": {
        "buffer_b_eV_per_atom": None,
        "b_is_infinite": True,
        "enable_mh01": False,
        "allow_12_class_export": True,
        "allow_18_class_export": False,
    },
}

_REQUIRED_ROW_FIELDS = (
    "schema",
    "calibration_sample_id",
    "experiment",
    "source_candidate_id",
    "source_raw_generation_id",
    "canonical_scaffold_sha256",
    "chgnet_relaxed_structure_sha256",
    "mixed_proxy_eV_per_atom",
    "dft_ehull_eV_per_atom",
    "chgnet_checkpoint_sha256",
    "hull_lock_sha256",
    "dft_calculation_manifest_sha256",
    "dft_relaxation_success",
    "dft_compatibility_contract_sha256",
)

_UNIQUE_ROW_FIELDS = (
    "calibration_sample_id",
    "source_candidate_id",
    "source_raw_generation_id",
    "canonical_scaffold_sha256",
    "chgnet_relaxed_structure_sha256",
)


def _buffer_result(
    n_cal: int,
    k_one_based: int,
    b: float | None,
    status: str,
    enable_mh01: bool,
) -> dict[str, Any]:
    return {
        "status": status,
        "n_cal": int(n_cal),
        "k_one_based": int(k_one_based),
        "b_eV_per_atom": b,
        "b_is_infinite": b is None,
        "enable_mh01": bool(enable_mh01),
        "allow_12_class_export": True,
        "allow_18_class_export": bool(enable_mh01),
        "legal_signal_type_count": 18 if enable_mh01 else 12,
    }


def conformal_buffer_v2(
    residuals: Sequence[float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Freeze the finite-sample corrected absolute-residual order statistic."""

    if not math.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
        raise ValueError("endpoint alpha must be finite and strictly between zero and one")
    values = sorted(float(value) for value in residuals)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("calibration residuals must be finite and nonnegative")
    n_cal = len(values)
    k_one_based = math.ceil((n_cal + 1) * (1.0 - float(alpha)))
    mathematical_minimum = int(MH01_CONFIG_V2["calibration"]["mathematical_min_samples"])
    formal_minimum = int(MH01_CONFIG_V2["calibration"]["recommended_min_samples"])
    if n_cal < mathematical_minimum or k_one_based > n_cal:
        return _buffer_result(
            n_cal,
            k_one_based,
            None,
            "disabled_insufficient_mathematical_sample",
            False,
        )
    b = values[k_one_based - 1]
    enabled = n_cal >= formal_minimum
    return _buffer_result(
        n_cal,
        k_one_based,
        b,
        "enabled_calibrated" if enabled else "audit_only_low_sample",
        enabled,
    )


def disabled_calibration_contract_v2(
    experiment: str,
    *,
    reason: str,
) -> dict[str, Any]:
    """Create the explicit no-calibration state used by the first DPO round."""

    if reason != "missing":
        raise ValueError(f"unsupported disabled calibration reason: {reason}")
    contract = {
        "schema": CALIBRATION_CONTRACT_SCHEMA,
        "experiment": str(experiment),
        "mode": "strict_calibration",
        "config": copy.deepcopy(MH01_CONFIG_V2),
        "status": "disabled_no_calibration",
        "n_cal": 0,
        "k_one_based": 1,
        "b_eV_per_atom": None,
        "b_is_infinite": True,
        "enable_mh01": False,
        "allow_12_class_export": True,
        "allow_18_class_export": False,
        "legal_signal_type_count": 12,
        "calibration_source": None,
        "input_row_count": 0,
        "input_rows_sha256": stable_json_sha256([]),
        "residuals_sha256": stable_json_sha256([]),
    }
    contract["mh01_calibration_contract_sha256"] = stable_json_sha256(contract)
    return contract


def _nonempty_string(row: Mapping[str, Any], field: str, index: int) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"calibration row {index} requires nonempty {field}")
    return value


def _formal_identity_sets(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[set[str], set[str], set[str]]:
    candidates = {str(row["candidate_id"]) for row in rows if row.get("candidate_id") is not None}
    raw_generations = {
        str(row["raw_generation_id"])
        for row in rows
        if row.get("raw_generation_id") is not None
    }
    scaffolds = {str(row["scaffold_sha256"]) for row in rows if row.get("scaffold_sha256") is not None}
    return candidates, raw_generations, scaffolds


def _validate_rows(
    *,
    experiment: str,
    rows: Sequence[Mapping[str, Any]],
    formal_candidate_rows: Sequence[Mapping[str, Any]],
    expected_chgnet_checkpoint_sha256: str,
    expected_hull_lock_sha256: str,
) -> list[dict[str, Any]]:
    seen = {field: set() for field in _UNIQUE_ROW_FIELDS}
    formal_candidates, formal_raw, formal_scaffolds = _formal_identity_sets(formal_candidate_rows)
    validated: list[dict[str, Any]] = []
    for index, original in enumerate(rows):
        if not isinstance(original, Mapping):
            raise ValueError(f"calibration row {index} is not a mapping")
        missing = [field for field in _REQUIRED_ROW_FIELDS if field not in original]
        if missing:
            raise ValueError(f"calibration row {index} missing required fields: {missing}")
        row = dict(original)
        if row["schema"] != CALIBRATION_ROW_SCHEMA:
            raise ValueError(f"calibration row {index} has unsupported schema")
        if str(row["experiment"]) != str(experiment):
            raise ValueError(f"calibration row {index} experiment mismatch")
        if row["dft_relaxation_success"] is not True:
            raise ValueError(f"calibration row {index} DFT relaxation did not succeed")
        for field in _UNIQUE_ROW_FIELDS:
            value = _nonempty_string(row, field, index)
            if value in seen[field]:
                raise ValueError(f"duplicate {field}: {value}")
            seen[field].add(value)
        for field in (
            "dft_calculation_manifest_sha256",
            "dft_compatibility_contract_sha256",
        ):
            _nonempty_string(row, field, index)
        if str(row["chgnet_checkpoint_sha256"]) != str(expected_chgnet_checkpoint_sha256):
            raise ValueError(f"calibration row {index} CHGNet checkpoint mismatch")
        if str(row["hull_lock_sha256"]) != str(expected_hull_lock_sha256):
            raise ValueError(f"calibration row {index} hull lock mismatch")
        for field in ("mixed_proxy_eV_per_atom", "dft_ehull_eV_per_atom"):
            value = row[field]
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"calibration row {index} {field} must be finite")
            row[field] = float(value)
        if row["source_candidate_id"] in formal_candidates:
            raise ValueError(f"formal candidate overlap: {row['source_candidate_id']}")
        if row["source_raw_generation_id"] in formal_raw:
            raise ValueError(f"formal raw generation overlap: {row['source_raw_generation_id']}")
        if row["canonical_scaffold_sha256"] in formal_scaffolds:
            raise ValueError(f"formal scaffold overlap: {row['canonical_scaffold_sha256']}")
        validated.append(row)
    return sorted(validated, key=lambda row: str(row["calibration_sample_id"]))


def freeze_mh01_calibration_contract_v2(
    *,
    experiment: str,
    calibration_rows: Sequence[Mapping[str, Any]] | None,
    formal_candidate_rows: Sequence[Mapping[str, Any]],
    expected_chgnet_checkpoint_sha256: str,
    expected_hull_lock_sha256: str,
    calibration_source: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate a provided calibration set and freeze its scientific contract."""

    if calibration_rows is None:
        return disabled_calibration_contract_v2(experiment, reason="missing")
    if not isinstance(calibration_source, Mapping):
        raise ValueError("provided calibration rows require calibration source provenance")
    validated = _validate_rows(
        experiment=experiment,
        rows=calibration_rows,
        formal_candidate_rows=formal_candidate_rows,
        expected_chgnet_checkpoint_sha256=expected_chgnet_checkpoint_sha256,
        expected_hull_lock_sha256=expected_hull_lock_sha256,
    )
    residuals = [
        abs(row["mixed_proxy_eV_per_atom"] - row["dft_ehull_eV_per_atom"])
        for row in validated
    ]
    buffer = conformal_buffer_v2(
        residuals,
        alpha=float(MH01_CONFIG_V2["calibration"]["endpoint_alpha"]),
    )
    contract = {
        "schema": CALIBRATION_CONTRACT_SCHEMA,
        "experiment": str(experiment),
        "mode": "strict_calibration",
        "config": copy.deepcopy(MH01_CONFIG_V2),
        "calibration_source": dict(calibration_source),
        "input_row_count": len(validated),
        "input_rows_sha256": stable_json_sha256(validated),
        "residuals_sha256": stable_json_sha256(residuals),
        "expected_chgnet_checkpoint_sha256": str(expected_chgnet_checkpoint_sha256),
        "expected_hull_lock_sha256": str(expected_hull_lock_sha256),
        **buffer,
    }
    contract["mh01_calibration_contract_sha256"] = stable_json_sha256(contract)
    return contract
