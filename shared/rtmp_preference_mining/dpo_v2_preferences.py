"""Authoritative ScafVPA DPO V2 preference graph and SQLite selection engine."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from shared.runtime_support.dpo_candidate_io import read_jsonl, stable_json_dumps, stable_json_sha256, write_json_atomic, write_jsonl_atomic
from shared.rtmp_preference_mining.dpo_v2_evaluation import PREFERENCE_MATCHER_CONFIG, matcher_factory, structure_from_payload


PAIR_CONFIG_V2 = {
    "mixed_proxy_caliper_eV_per_atom": 0.02,
    "token_relative_caliper": 0.10,
    "l1_vpa_relative_caliper": 0.05,
    "l2_l3_vpa_relative_caliper": 0.10,
    "composition_tv_caliper": 0.25,
    "matching_weights": {"c12": 1.0, "mixed_proxy": 1.0, "token": 1.0, "vpa": 1.0, "composition": 1.0},
    "quota": {
        "min_core_fraction": 0.60,
        "max_single_aux_fraction": 0.30,
        "max_dual_aux_fraction": 0.10,
        "max_triple_aux_fraction": 0.05,
        "max_stability_aux_fraction": 0.10,
    },
    "caps": {
        "candidate_chosen": 4,
        "candidate_rejected": 8,
        "candidate_total": 10,
        "scaffold_chosen": 4,
        "scaffold_rejected": 8,
        "scaffold_total": 10,
        "chosen_unique_candidates_per_cluster": 4,
        "cluster_participation": 20,
    },
    "repair_channel_priority": ["R0->R2", "R0->R1", "R1->R2", "R0->R0", "R1->R1", "R2->R2"],
    "auc_gate": 0.60,
    "validation_gate": {
        "pairs": 500,
        "pairs_hard_gate": False,
        "pairs_policy": "warning_only_target",
        "unique_candidates": 100,
        "leakage_groups": 50,
    },
}

LEVEL_PRIORITY = {"L1": 0, "L2": 1, "L3": 2}
LEGAL_REPAIR_CHANNELS = {"R0->R0", "R0->R1", "R0->R2", "R1->R1", "R1->R2", "R2->R2"}
CORE_SIGNAL_TYPES = {
    "MH00-N00-Q0",
    "MH00-N11-Q0",
    "MH11-N00-Q0",
    "MH11-N11-Q0",
}


def training_prompt_v2(prompt: str) -> str:
    return str(prompt).rstrip() + "\n"


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))


def validation_pair_count_audit_v2(num_pairs: int, *, target: int) -> dict[str, Any]:
    """Audit the frozen validation-pair target without blocking DPO export."""

    actual = int(num_pairs)
    frozen_target = int(target)
    if actual < 0 or frozen_target <= 0:
        raise ValueError("validation pair audit requires non-negative actual and positive target")
    target_met = actual >= frozen_target
    return {
        "actual": actual,
        "target": frozen_target,
        "target_met": target_met,
        "hard_gate": False,
        "policy": "warning_only_target",
        "warning": None if target_met else f"validation_pairs_below_{frozen_target}",
        "threshold_type": "engineering_frozen_v2_overridden_to_warning",
        "source": "ScafVPA main experiment design; user-approved 2026-08-07 override",
    }


def canonical_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(stable_json_dumps(payload).encode("utf-8")).hexdigest()


def relative_difference(left: float, right: float) -> float:
    if not finite_number(left) or not finite_number(right) or float(left) <= 0 or float(right) <= 0:
        raise ValueError("relative difference requires positive finite values")
    return 2.0 * abs(float(left) - float(right)) / (abs(float(left)) + abs(float(right)))


def chemical_system(row: Mapping[str, Any]) -> tuple[str, ...]:
    value = row.get("chemical_system")
    if isinstance(value, str) and value:
        return tuple(sorted(part for part in value.split("-") if part))
    composition = row.get("composition") or {}
    return tuple(sorted(str(element) for element, amount in composition.items() if float(amount) > 0))


def composition_fractions(row: Mapping[str, Any]) -> dict[str, float]:
    composition = row.get("composition") or {}
    values = {str(key): float(value) for key, value in composition.items() if float(value) > 0}
    total = sum(values.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("invalid composition")
    return {key: value / total for key, value in values.items()}


def composition_tv(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    first, second = composition_fractions(left), composition_fractions(right)
    return 0.5 * sum(abs(first.get(element, 0.0) - second.get(element, 0.0)) for element in set(first) | set(second))


def repair_tier(c01: float, q25: float, q75: float) -> str:
    if not all(finite_number(value) for value in (c01, q25, q75)):
        raise ValueError("repair tier requires finite values")
    if c01 <= q25:
        return "R0"
    if c01 <= q75:
        return "R1"
    return "R2"


def classify_q(delta_signed: float, epsilon12: float, u12: float) -> str:
    if not all(finite_number(value) for value in (delta_signed, epsilon12, u12)):
        return "Qinvalid"
    if epsilon12 <= 0 or u12 <= epsilon12:
        return "Qinvalid"
    if abs(delta_signed) <= epsilon12:
        return "Q0"
    if epsilon12 < delta_signed <= u12:
        return "Qplus"
    if delta_signed < -epsilon12:
        return "Qminus"
    return "Qout"


def classify_signal(mh_code: str, chosen: Mapping[str, Any], rejected: Mapping[str, Any], q_type: str) -> str | None:
    novelty = (chosen.get("novelty_tier"), rejected.get("novelty_tier"))
    novelty_code = {("N0", "N0"): "N00", ("N1", "N1"): "N11", ("N1", "N0"): "N10"}.get(novelty)
    if mh_code not in {"MH00", "MH11", "MH01"} or novelty_code is None or q_type not in {"Q0", "Qplus"}:
        return None
    return f"{mh_code}-{novelty_code}-{q_type}"


def signal_family(signal_type: str) -> str:
    stability_aux = signal_type.startswith("MH01-")
    novelty_aux = "-N10-" in signal_type
    q_aux = signal_type.endswith("-Qplus")
    count = int(stability_aux) + int(novelty_aux) + int(q_aux)
    return ("core", "single_aux", "dual_aux", "triple_aux")[count]


def classify_mh_direction(
    chosen: Mapping[str, Any],
    rejected: Mapping[str, Any],
    *,
    calibration_contract: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[str | None, dict[str, Any], str | None]:
    """Classify same-tier controls or a strictly calibrated MH0→MH1 auxiliary."""

    chosen_tier = chosen.get("mixed_proxy_tier")
    rejected_tier = rejected.get("mixed_proxy_tier")
    h_c = float(chosen["mixed_proxy_eV_per_atom"])
    h_r = float(rejected["mixed_proxy_eV_per_atom"])
    delta = h_r - h_c
    if chosen_tier == rejected_tier and chosen_tier in {"MH0", "MH1"}:
        if abs(delta) > float(config["mixed_proxy_caliper_eV_per_atom"]):
            return None, {}, "same_tier_proxy_caliper_failed"
        return ("MH00" if chosen_tier == "MH0" else "MH11"), {}, None
    if (chosen_tier, rejected_tier) == ("MH0", "MH1"):
        if not calibration_contract.get("enable_mh01"):
            return None, {}, "mh01_disabled"
        b_value = calibration_contract.get("b_eV_per_atom")
        if not finite_number(b_value) or float(b_value) < 0:
            return None, {}, "invalid_mh01_calibration_buffer"
        b = float(b_value)
        if h_c > -b:
            return None, {}, "mh01_chosen_interval_crosses_zero"
        if h_r <= b:
            return None, {}, "mh01_rejected_interval_not_above_zero"
        return "MH01", {
            "mh01_buffer_b_eV_per_atom": b,
            "mh01_signed_proxy_gap": delta,
            "mh01_min_required_gap": 2.0 * b,
            "mh01_chosen_interval_upper": h_c + b,
            "mh01_rejected_interval_lower": h_r - b,
            "mh01_calibration_contract_sha256": str(
                calibration_contract["mh01_calibration_contract_sha256"]
            ),
        }, None
    return None, {}, "invalid_mixed_proxy_direction"


def same_species_counts(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    try:
        return composition_fractions(left) == composition_fractions(right) and int(left["natom"]) == int(right["natom"])
    except (KeyError, TypeError, ValueError):
        return False


def direct_preference_match(left: Mapping[str, Any], right: Mapping[str, Any], matcher: Any | None) -> bool:
    if matcher is None:
        matcher = matcher_factory(PREFERENCE_MATCHER_CONFIG)
    try:
        return bool(matcher.fit(structure_from_payload(left["s2_structure"]), structure_from_payload(right["s2_structure"])))
    except Exception:
        return False


def pair_level_v2(left: Mapping[str, Any], right: Mapping[str, Any], *, matcher: Any | None = None) -> tuple[str | None, dict[str, float]]:
    try:
        token_rel = relative_difference(float(left["completion_token_length"]), float(right["completion_token_length"]))
        vpa_rel = relative_difference(float(left["volume_per_atom"]), float(right["volume_per_atom"]))
        comp_tv = composition_tv(left, right)
    except (KeyError, TypeError, ValueError):
        return None, {}
    same_natom = int(left.get("natom", -1)) == int(right.get("natom", -2))
    direct_match = same_natom and same_species_counts(left, right) and direct_preference_match(left, right, matcher)
    if direct_match and token_rel <= 0.10 and vpa_rel <= 0.05:
        return "L1", {"token_relative_difference": token_rel, "vpa_relative_difference": vpa_rel, "composition_tv": comp_tv}
    if same_natom and left.get("reduced_formula") == right.get("reduced_formula") and token_rel <= 0.10 and vpa_rel <= 0.10:
        return "L2", {"token_relative_difference": token_rel, "vpa_relative_difference": vpa_rel, "composition_tv": comp_tv}
    if (
        same_natom
        and len(chemical_system(left)) == len(chemical_system(right))
        and chemical_system(left) == chemical_system(right)
        and token_rel <= 0.10
        and vpa_rel <= 0.10
        and comp_tv <= 0.25
    ):
        return "L3", {"token_relative_difference": token_rel, "vpa_relative_difference": vpa_rel, "composition_tv": comp_tv}
    return None, {"token_relative_difference": token_rel, "vpa_relative_difference": vpa_rel, "composition_tv": comp_tv}


def nuisance_distance(
    *,
    mh_code: str,
    q_type: str,
    delta_c12_signed: float,
    epsilon12: float,
    u12: float,
    delta_proxy: float,
    level: str,
    diagnostics: Mapping[str, float],
    config: Mapping[str, Any],
) -> tuple[float | None, str | None]:
    values = (delta_c12_signed, epsilon12, u12, delta_proxy, *diagnostics.values())
    if not all(finite_number(value) for value in values) or epsilon12 <= 0 or u12 <= epsilon12:
        return None, "nonfinite_nuisance_component"
    if q_type == "Q0":
        d12 = abs(delta_c12_signed) / epsilon12
    elif q_type == "Qplus":
        d12 = (delta_c12_signed - epsilon12) / (u12 - epsilon12)
    else:
        return None, "invalid_q_for_nuisance"
    vpa_caliper = 0.05 if level == "L1" else 0.10
    parts = {
        "c12": d12,
        "mixed_proxy": 0.0 if mh_code == "MH01" else abs(delta_proxy) / 0.02,
        "token": diagnostics["token_relative_difference"] / 0.10,
        "vpa": diagnostics["vpa_relative_difference"] / vpa_caliper,
        "composition": diagnostics["composition_tv"] / 0.25,
    }
    weights = config["matching_weights"]
    distance = sum(float(weights[name]) * value for name, value in parts.items())
    return (float(distance), None) if math.isfinite(distance) else (None, "nonfinite_nuisance_distance")


def _prompt_hash(row: Mapping[str, Any]) -> str:
    # The preference identity binds the exact training prompt, including the
    # required trailing newline, rather than an upstream pre-normalized string.
    return stable_json_sha256(
        {
            "schema": "scafvpa_training_prompt_v2",
            "text": training_prompt_v2(str(row.get("prompt", ""))),
        }
    )


def _completion_hash(row: Mapping[str, Any]) -> str:
    return str(row.get("scaffold_sha256") or stable_json_sha256(str(row.get("canonicalized_scaffold", ""))))


def evaluate_candidate_pair_v2(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    preference_contract: Mapping[str, Any],
    mh01_calibration_contract: Mapping[str, Any],
    group_contract_sha256: str,
    metric_version: str,
    aggregation_mode: str = "single_eval",
    matcher: Any | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Apply the authoritative hard-gate order to one unordered candidate pair."""

    cfg = {**PAIR_CONFIG_V2, **dict(config or {})}
    for field in ("experiment", "prompt", "group_split"):
        if left.get(field) != right.get(field):
            return None, f"different_{field}"
    if left.get("candidate_id") == right.get("candidate_id"):
        return None, "same_candidate_id"
    if _completion_hash(left) == _completion_hash(right):
        return None, "same_canonical_scaffold_hash"
    if str(left.get("canonicalized_scaffold")) == str(right.get("canonicalized_scaffold")):
        return None, "same_canonical_completion"
    if not left.get("core_candidate_eligible") or not right.get("core_candidate_eligible"):
        return None, "not_core_candidate_eligible"
    required = ("c01", "c12", "mixed_proxy_eV_per_atom", "completion_token_length", "volume_per_atom")
    if any(not finite_number(row.get(field)) for row in (left, right) for field in required):
        return None, "nonfinite_pair_metric"
    chosen, rejected = (left, right) if float(left["c01"]) < float(right["c01"]) else (right, left)
    if float(chosen["c01"]) == float(rejected["c01"]):
        return None, "equal_c01"
    delta_c01 = float(rejected["c01"]) - float(chosen["c01"])
    m01 = float(preference_contract["m01"])
    if float(chosen["c01"]) + m01 > float(rejected["c01"]):
        return None, "c01_margin_failed"
    if chemical_system(chosen) != chemical_system(rejected):
        return None, "different_chemical_system"
    delta_proxy = float(rejected["mixed_proxy_eV_per_atom"]) - float(chosen["mixed_proxy_eV_per_atom"])
    mh_code, mh_audit, mh_error = classify_mh_direction(
        chosen,
        rejected,
        calibration_contract=mh01_calibration_contract,
        config=cfg,
    )
    if mh_error:
        return None, mh_error
    novelty_direction = (chosen.get("novelty_tier"), rejected.get("novelty_tier"))
    if novelty_direction not in {("N0", "N0"), ("N1", "N1"), ("N1", "N0")}:
        return None, "invalid_novelty_direction"
    delta_c12_signed = float(rejected["c12"]) - float(chosen["c12"])
    q_type = classify_q(delta_c12_signed, float(preference_contract["epsilon12"]), float(preference_contract["u12"]))
    if q_type not in {"Q0", "Qplus"}:
        return None, q_type.lower()
    level, diagnostics = pair_level_v2(chosen, rejected, matcher=matcher)
    if level is None:
        return None, "no_matching_level"
    distance, nuisance_error = nuisance_distance(
        mh_code=str(mh_code),
        q_type=q_type,
        delta_c12_signed=delta_c12_signed,
        epsilon12=float(preference_contract["epsilon12"]),
        u12=float(preference_contract["u12"]),
        delta_proxy=delta_proxy,
        level=level,
        diagnostics=diagnostics,
        config=cfg,
    )
    if nuisance_error:
        return None, nuisance_error
    signal_type = classify_signal(str(mh_code), chosen, rejected, q_type)
    if signal_type is None:
        return None, "illegal_signal_type"
    chosen_tier = str(chosen.get("repair_tier") or repair_tier(float(chosen["c01"]), float(preference_contract["repair_tiers"]["q25"]), float(preference_contract["repair_tiers"]["q75"])))
    rejected_tier = str(rejected.get("repair_tier") or repair_tier(float(rejected["c01"]), float(preference_contract["repair_tiers"]["q25"]), float(preference_contract["repair_tiers"]["q75"])))
    channel = f"{chosen_tier}->{rejected_tier}"
    disabled_channels = preference_contract.get(
        "disabled_repair_channels",
        preference_contract.get("repair_tiers", {}).get("disabled_channels", []),
    )
    if channel not in LEGAL_REPAIR_CHANNELS or channel in set(disabled_channels):
        return None, "illegal_or_disabled_repair_channel"
    prompt_hash = _prompt_hash(chosen)
    chosen_hash, rejected_hash = _completion_hash(chosen), _completion_hash(rejected)
    content_payload = {
        "schema": "scafvpa_pair_content_v2",
        "prompt_hash": prompt_hash,
        "chosen_scaffold_hash": chosen_hash,
        "rejected_scaffold_hash": rejected_hash,
        "metric_version": metric_version,
        "aggregation_mode": aggregation_mode,
    }
    pair_content_key = canonical_hash(content_payload)
    unique_payload = {
        **content_payload,
        "schema": "scafvpa_pair_unique_v2",
        "experiment": chosen["experiment"],
        "split": chosen["group_split"],
        "group_contract_sha256": group_contract_sha256,
    }
    pair_unique_key = canonical_hash(unique_payload)
    candidate_pair_key = canonical_hash(
        {"schema": "scafvpa_candidate_pair_v2", "chosen": chosen["candidate_id"], "rejected": rejected["candidate_id"]}
    )
    edge = {
        "pair_id": "pair-" + pair_unique_key[:24],
        "pair_content_key": pair_content_key,
        "pair_unique_key": pair_unique_key,
        "candidate_pair_key": candidate_pair_key,
        "experiment": chosen["experiment"],
        "split": chosen["group_split"],
        "prompt": training_prompt_v2(str(chosen["prompt"])),
        "prompt_hash": prompt_hash,
        "chosen": str(chosen["canonicalized_scaffold"]),
        "rejected": str(rejected["canonicalized_scaffold"]),
        "chosen_scaffold_hash": chosen_hash,
        "rejected_scaffold_hash": rejected_hash,
        "chosen_candidate_id": str(chosen["candidate_id"]),
        "rejected_candidate_id": str(rejected["candidate_id"]),
        "chosen_leakage_group_id": chosen.get("leakage_group_id"),
        "rejected_leakage_group_id": rejected.get("leakage_group_id"),
        "chosen_cluster_id": chosen.get("pair_cap_cluster_id"),
        "rejected_cluster_id": rejected.get("pair_cap_cluster_id"),
        "signal_type": signal_type,
        "family": signal_family(signal_type),
        "aligned_stability_aux_pair": signal_type.startswith("MH01-"),
        "level": level,
        "repair_channel": channel,
        "q_type": q_type,
        "delta_c01": delta_c01,
        "delta_c12_signed": delta_c12_signed,
        "delta_mixed_proxy": delta_proxy,
        "nuisance_distance": distance,
        **diagnostics,
        "metric_version": metric_version,
        "aggregation_mode": aggregation_mode,
        "group_contract_sha256": group_contract_sha256,
        "mh01_calibration_contract_sha256": str(
            mh01_calibration_contract["mh01_calibration_contract_sha256"]
        ),
        **mh_audit,
        "duplicate_edge_count": 1,
        "merged_candidate_pairs": [[str(chosen["candidate_id"]), str(rejected["candidate_id"])]],
    }
    return edge, "accepted"


def log_bin(value: float) -> int:
    if not finite_number(value) or float(value) <= 0:
        raise ValueError("log bin requires a positive finite value")
    return math.floor(math.log(float(value)) / math.log(1.1))


def candidate_pair_keys_v2(records: Sequence[Mapping[str, Any]]) -> Iterator[tuple[str, str]]:
    """Recall the complete L2/L3 universe without a prompt-wide Cartesian product."""

    outer: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("core_candidate_eligible"):
            outer[(row.get("experiment"), row.get("prompt"), row.get("group_split"))].append(row)
    emitted: set[tuple[str, str]] = set()
    for bucket in outer.values():
        l2: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        l3: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for row in bucket:
            l2[(row.get("reduced_formula"), int(row.get("natom", -1)))].append(row)
            try:
                key = (
                    int(row["natom"]),
                    len(chemical_system(row)),
                    chemical_system(row),
                    log_bin(float(row["volume_per_atom"])),
                    log_bin(float(row["completion_token_length"])),
                )
                l3[key].append(row)
            except (KeyError, TypeError, ValueError):
                continue
        for rows in l2.values():
            ordered = sorted(rows, key=lambda item: str(item["candidate_id"]))
            for index, left in enumerate(ordered):
                for right in ordered[index + 1 :]:
                    key = tuple(sorted((str(left["candidate_id"]), str(right["candidate_id"]))))
                    if key not in emitted:
                        emitted.add(key)
                        yield key
        l3_keys = sorted(l3)
        for key in l3_keys:
            natom, nelements, system, vbin, tbin = key
            left_rows = l3[key]
            neighbour_keys = [
                (natom, nelements, system, vbin + dv, tbin + dt)
                for dv in range(-2, 3)
                for dt in range(-2, 3)
            ]
            for neighbour in neighbour_keys:
                if neighbour not in l3 or neighbour < key:
                    continue
                for left in left_rows:
                    for right in l3[neighbour]:
                        if left["candidate_id"] == right["candidate_id"]:
                            continue
                        pair = tuple(sorted((str(left["candidate_id"]), str(right["candidate_id"]))))
                        if pair not in emitted:
                            emitted.add(pair)
                            yield pair


def iter_edges_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    preference_contract: Mapping[str, Any],
    mh01_calibration_contract: Mapping[str, Any],
    group_contract_sha256: str,
    metric_version: str,
    aggregation_mode: str = "single_eval",
    config: Mapping[str, Any] | None = None,
    count_only: bool = False,
) -> Iterator[dict[str, Any]]:
    by_id = {str(row["candidate_id"]): row for row in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate candidate IDs")
    matcher = matcher_factory(PREFERENCE_MATCHER_CONFIG)
    for left_id, right_id in candidate_pair_keys_v2(records):
        edge, _ = evaluate_candidate_pair_v2(
            by_id[left_id],
            by_id[right_id],
            preference_contract=preference_contract,
            mh01_calibration_contract=mh01_calibration_contract,
            group_contract_sha256=group_contract_sha256,
            metric_version=metric_version,
            aggregation_mode=aggregation_mode,
            matcher=matcher,
            config=config,
        )
        if edge is not None:
            yield {"pair_content_key": edge["pair_content_key"]} if count_only else edge


def _representative_order(edge: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        LEVEL_PRIORITY[str(edge["level"])],
        float(edge["nuisance_distance"]),
        -float(edge["delta_c01"]),
        str(edge["candidate_pair_key"]),
    )


def merge_duplicate_text_edges(edges: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        grouped[str(edge["pair_content_key"])].append(dict(edge))
    result = []
    for content_key in sorted(grouped):
        candidates = sorted(grouped[content_key], key=_representative_order)
        representative = candidates[0]
        representative["duplicate_edge_count"] = len(candidates)
        representative["merged_candidate_pairs"] = sorted(
            [[edge["chosen_candidate_id"], edge["rejected_candidate_id"]] for edge in candidates]
        )
        result.append(representative)
    return result


def quantized_sort_key(value: float) -> int:
    if not finite_number(value):
        raise ValueError("sort key requires a finite float")
    normalized = 0.0 if abs(float(value)) < 5e-13 else float(value)
    quantized = Decimal(str(normalized)).quantize(Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN)
    integer = int(quantized * Decimal(10**12))
    if not -(2**63) <= integer < 2**63:
        raise OverflowError("quantized sort key exceeds SQLite signed 64-bit range")
    return integer


def _selection_order(edge: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[Any, ...]:
    family_priority = {"core": 0, "single_aux": 1, "dual_aux": 2, "triple_aux": 3}
    channel_priority = {value: index for index, value in enumerate(config["repair_channel_priority"])}
    return (
        family_priority[str(edge["family"])],
        LEVEL_PRIORITY[str(edge["level"])],
        quantized_sort_key(float(edge["nuisance_distance"])),
        -quantized_sort_key(float(edge["delta_c01"])),
        channel_priority[str(edge["repair_channel"])],
        str(edge["pair_unique_key"]),
    )


def write_edges_sqlite_v2(path: Path | str, edges: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(descriptor)
    temporary = Path(temp_name)
    connection = sqlite3.connect(temporary)
    counts = Counter()
    try:
        connection.execute(
            "CREATE TABLE edges (pair_content_key TEXT NOT NULL, pair_unique_key TEXT NOT NULL, split TEXT NOT NULL, family TEXT NOT NULL, level TEXT NOT NULL, nuisance_sort INTEGER NOT NULL, delta_c01_sort INTEGER NOT NULL, payload_json TEXT NOT NULL)"
        )
        for edge in edges:
            connection.execute(
                "INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    edge["pair_content_key"], edge["pair_unique_key"], edge["split"], edge["family"], edge["level"],
                    quantized_sort_key(float(edge["nuisance_distance"])),
                    quantized_sort_key(float(edge["delta_c01"])),
                    stable_json_dumps(edge),
                ),
            )
            counts[str(edge["split"])] += 1
        connection.execute("CREATE INDEX edge_content ON edges(pair_content_key)")
        connection.execute("CREATE INDEX edge_selection ON edges(split, family, level, nuisance_sort, delta_c01_sort, pair_unique_key)")
        connection.commit()
        connection.close()
        os.replace(temporary, target)
        return dict(counts)
    except Exception:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise


def load_and_merge_sqlite_edges(path: Path | str) -> list[dict[str, Any]]:
    connection = sqlite3.connect(Path(path))
    try:
        cursor = connection.execute(
            "SELECT payload_json FROM edges ORDER BY pair_content_key ASC, level ASC, nuisance_sort ASC, delta_c01_sort DESC, pair_unique_key ASC"
        )
        representatives = []
        current_key = None
        group: list[dict[str, Any]] = []
        for (payload,) in cursor:
            edge = json.loads(payload)
            key = str(edge["pair_content_key"])
            if current_key is not None and key != current_key:
                representatives.extend(merge_duplicate_text_edges(group))
                group = []
            current_key = key
            group.append(edge)
        if group:
            representatives.extend(merge_duplicate_text_edges(group))
        return representatives
    finally:
        connection.close()


def materialize_representatives_sqlite_v2(path: Path | str) -> int:
    """Stream duplicate text groups into one deterministic representative table."""

    connection = sqlite3.connect(Path(path))
    try:
        connection.execute("DROP TABLE IF EXISTS representatives")
        connection.execute(
            "CREATE TABLE representatives (pair_content_key TEXT PRIMARY KEY, pair_unique_key TEXT NOT NULL, split TEXT NOT NULL, family TEXT NOT NULL, level TEXT NOT NULL, nuisance_sort INTEGER NOT NULL, delta_c01_sort INTEGER NOT NULL, repair_channel TEXT NOT NULL, payload_json TEXT NOT NULL)"
        )
        cursor = connection.execute(
            "SELECT payload_json FROM edges ORDER BY pair_content_key ASC, level ASC, nuisance_sort ASC, delta_c01_sort DESC, pair_unique_key ASC"
        )
        current_key = None
        group: list[dict[str, Any]] = []
        count = 0

        def flush(values: list[dict[str, Any]]) -> None:
            nonlocal count
            if not values:
                return
            representative = merge_duplicate_text_edges(values)[0]
            connection.execute(
                "INSERT INTO representatives VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    representative["pair_content_key"], representative["pair_unique_key"], representative["split"],
                    representative["family"], representative["level"], quantized_sort_key(float(representative["nuisance_distance"])),
                    quantized_sort_key(float(representative["delta_c01"])), representative["repair_channel"], stable_json_dumps(representative),
                ),
            )
            count += 1

        for (payload,) in cursor:
            edge = json.loads(payload)
            key = str(edge["pair_content_key"])
            if current_key is not None and key != current_key:
                flush(group)
                group = []
            current_key = key
            group.append(edge)
        flush(group)
        connection.execute(
            "CREATE INDEX representative_selection ON representatives(split, family, level, nuisance_sort, delta_c01_sort, pair_unique_key)"
        )
        connection.commit()
        return count
    finally:
        connection.close()


def sqlite_canonical_row_stream_sha256(path: Path | str) -> str:
    """Hash logical representative rows, never SQLite physical page bytes."""

    connection = sqlite3.connect(Path(path))
    digest = hashlib.sha256()
    try:
        columns = (
            "pair_content_key", "pair_unique_key", "split", "family", "level",
            "nuisance_sort", "delta_c01_sort", "repair_channel", "payload_json",
        )
        query = (
            "SELECT " + ",".join(columns) +
            " FROM representatives ORDER BY pair_content_key ASC, pair_unique_key ASC"
        )
        for values in connection.execute(query):
            payload = {name: value for name, value in zip(columns, values)}
            # Parsing and reserializing also rejects NaN/Inf in nested payloads.
            payload["payload_json"] = json.loads(str(payload["payload_json"]))
            digest.update(stable_json_dumps(payload).encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()
    finally:
        connection.close()


def select_representatives_sqlite_v2(path: Path | str, *, config: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the single formal selection engine over an explicit SQLite order."""

    cfg = {**PAIR_CONFIG_V2, **dict(config or {})}
    connection = sqlite3.connect(Path(path))
    try:
        channel_case = "CASE repair_channel " + " ".join(
            f"WHEN '{name}' THEN {index}" for index, name in enumerate(cfg["repair_channel_priority"])
        ) + " ELSE 999 END"
        query = (
            "SELECT payload_json FROM representatives ORDER BY "
            "CASE family WHEN 'core' THEN 0 WHEN 'single_aux' THEN 1 WHEN 'dual_aux' THEN 2 ELSE 3 END, "
            "CASE level WHEN 'L1' THEN 0 WHEN 'L2' THEN 1 ELSE 2 END, "
            f"nuisance_sort ASC, delta_c01_sort DESC, {channel_case}, pair_unique_key ASC"
        )
        return select_edges_v2(
            [json.loads(payload) for (payload,) in connection.execute(query)],
            config=cfg,
        )
    finally:
        connection.close()


def select_edges_v2(edges: Iterable[Mapping[str, Any]], *, config: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = {**PAIR_CONFIG_V2, **dict(config or {})}
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        candidates = sorted((dict(edge) for edge in edges if edge["split"] == split), key=lambda edge: _selection_order(edge, cfg))
        candidate_chosen, candidate_rejected, candidate_total = Counter(), Counter(), Counter()
        scaffold_chosen, scaffold_rejected, scaffold_total = Counter(), Counter(), Counter()
        cluster_participation: Counter[str] = Counter()
        cluster_chosen_members: dict[str, set[str]] = defaultdict(set)
        family_counts: Counter[str] = Counter()
        stability_aux_count = 0
        split_selected: list[dict[str, Any]] = []
        for edge in candidates:
            chosen, rejected_id = str(edge["chosen_candidate_id"]), str(edge["rejected_candidate_id"])
            chosen_scaffold, rejected_scaffold = str(edge["chosen_scaffold_hash"]), str(edge["rejected_scaffold_hash"])
            chosen_cluster, rejected_cluster = str(edge["chosen_cluster_id"]), str(edge["rejected_cluster_id"])
            caps = cfg["caps"]
            reason = None
            checks = (
                (candidate_chosen[chosen] >= caps["candidate_chosen"], "candidate_chosen_degree_cap"),
                (candidate_rejected[rejected_id] >= caps["candidate_rejected"], "candidate_rejected_degree_cap"),
                (candidate_total[chosen] >= caps["candidate_total"] or candidate_total[rejected_id] >= caps["candidate_total"], "candidate_total_degree_cap"),
                (scaffold_chosen[chosen_scaffold] >= caps["scaffold_chosen"], "scaffold_chosen_degree_cap"),
                (scaffold_rejected[rejected_scaffold] >= caps["scaffold_rejected"], "scaffold_rejected_degree_cap"),
                (scaffold_total[chosen_scaffold] >= caps["scaffold_total"] or scaffold_total[rejected_scaffold] >= caps["scaffold_total"], "scaffold_total_degree_cap"),
                (chosen not in cluster_chosen_members[chosen_cluster] and len(cluster_chosen_members[chosen_cluster]) >= caps["chosen_unique_candidates_per_cluster"], "chosen_candidates_per_cluster_cap"),
                (cluster_participation[chosen_cluster] >= caps["cluster_participation"] or cluster_participation[rejected_cluster] >= caps["cluster_participation"], "cluster_participation_cap"),
            )
            reason = next((name for failed, name in checks if failed), None)
            projected = len(split_selected) + 1
            projected_family = family_counts.copy()
            projected_family[str(edge["family"])] += 1
            projected_stability_aux = stability_aux_count + int(bool(edge.get("aligned_stability_aux_pair")))
            quota = cfg["quota"]
            if reason is None and edge["family"] != "core":
                if family_counts["core"] / projected < quota["min_core_fraction"]:
                    reason = "minimum_core_fraction"
                elif edge["family"] == "single_aux" and projected_family["single_aux"] / projected > quota["max_single_aux_fraction"]:
                    reason = "single_aux_fraction"
                elif edge["family"] == "dual_aux" and projected_family["dual_aux"] / projected > quota["max_dual_aux_fraction"]:
                    reason = "dual_aux_fraction"
                elif edge["family"] == "triple_aux" and projected_family["triple_aux"] / projected > quota["max_triple_aux_fraction"]:
                    reason = "triple_aux_fraction"
                elif projected_stability_aux / projected > quota["max_stability_aux_fraction"]:
                    reason = "stability_aux_fraction"
            if reason:
                edge["selection_rejection_reason"] = reason
                rejected.append(edge)
                continue
            split_selected.append(edge)
            family_counts[str(edge["family"])] += 1
            stability_aux_count = projected_stability_aux
            candidate_chosen[chosen] += 1
            candidate_rejected[rejected_id] += 1
            candidate_total[chosen] += 1
            candidate_total[rejected_id] += 1
            scaffold_chosen[chosen_scaffold] += 1
            scaffold_rejected[rejected_scaffold] += 1
            scaffold_total[chosen_scaffold] += 1
            scaffold_total[rejected_scaffold] += 1
            cluster_chosen_members[chosen_cluster].add(chosen)
            cluster_participation[chosen_cluster] += 1
            if rejected_cluster != chosen_cluster:
                cluster_participation[rejected_cluster] += 1
        selected.extend(split_selected)
    return selected, rejected


def _graph_components(edges: Sequence[Mapping[str, Any]]) -> list[str]:
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    pair_nodes = []
    for edge in edges:
        nodes = [
            "candidate:" + str(edge["chosen_candidate_id"]), "candidate:" + str(edge["rejected_candidate_id"]),
            "scaffold:" + str(edge["chosen_scaffold_hash"]), "scaffold:" + str(edge["rejected_scaffold_hash"]),
        ]
        for field in ("chosen_leakage_group_id", "rejected_leakage_group_id"):
            if edge.get(field) is not None:
                nodes.append("leakage:" + str(edge[field]))
        for node in nodes[1:]:
            union(nodes[0], node)
        pair_nodes.append(nodes[0])
    return ["component-" + stable_json_sha256(sorted(node for node in parent if find(node) == find(root)))[:24] for root in pair_nodes]


def nuisance_audit_v2(edges: Sequence[Mapping[str, Any]], records_by_id: Mapping[str, Mapping[str, Any]], *, supported_atomic_numbers: Sequence[int]) -> dict[str, Any]:
    core = [edge for edge in edges if edge["split"] == "train" and edge["family"] == "core"]
    components = _graph_components(core)
    if len(set(components)) < 5:
        return {"status": "not_evaluable", "reason": "fewer_than_5_cv_components", "hard_gate_pass": False}
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedGroupKFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError("nuisance audit requires scikit-learn") from exc
    atomic_numbers = list(map(int, supported_atomic_numbers))
    symbols = {}
    try:
        from pymatgen.core import Element
        symbols = {number: str(Element.from_Z(number)) for number in atomic_numbers}
    except ImportError:
        symbols = {number: str(number) for number in atomic_numbers}
    x_rows, labels, groups = [], [], []
    for edge, component in zip(core, components):
        chosen = records_by_id[str(edge["chosen_candidate_id"])]
        rejected = records_by_id[str(edge["rejected_candidate_id"])]
        cf, rf = composition_fractions(chosen), composition_fractions(rejected)
        cp, rp = set(cf), set(rf)
        vector = [cf.get(symbols[z], 0.0) - rf.get(symbols[z], 0.0) for z in atomic_numbers]
        vector += [float(symbols[z] in cp) - float(symbols[z] in rp) for z in atomic_numbers]
        vector += [
            float(chosen["natom"]) - float(rejected["natom"]),
            len(cp) - len(rp),
            float(chosen["completion_token_length"]) - float(rejected["completion_token_length"]),
            float(chosen["volume_per_atom"]) - float(rejected["volume_per_atom"]),
            float(chosen["c12"]) - float(rejected["c12"]),
            float(chosen["mixed_proxy_eV_per_atom"]) - float(rejected["mixed_proxy_eV_per_atom"]),
        ]
        x_rows.extend((vector, [-value for value in vector]))
        labels.extend((1, 0))
        groups.extend((component, component))
    x = np.asarray(x_rows, dtype=float)
    y = np.asarray(labels, dtype=int)
    groups_array = np.asarray(groups)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    scores = np.full(len(y), np.nan)
    fold_aucs = []
    for train, test in splitter.split(x, y, groups_array):
        if len(set(y[train])) < 2 or len(set(y[test])) < 2:
            return {"status": "not_evaluable", "reason": "cv_fold_missing_class", "hard_gate_pass": False}
        model = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(penalty="l2", C=1.0, solver="liblinear", max_iter=1000, random_state=42, class_weight=None)),
        ])
        model.fit(x[train], y[train])
        scores[test] = model.decision_function(x[test])
        fold_aucs.append(float(roc_auc_score(y[test], scores[test])))
    auc = float(roc_auc_score(y, scores))
    return {
        "status": "evaluated",
        "oof_roc_auc": auc,
        "fold_roc_auc": fold_aucs,
        "num_pairs": len(core),
        "num_components": len(set(components)),
        "threshold": 0.60,
        "threshold_type": "operational_engineering_gate",
        "hard_gate_pass": auc <= 0.60,
    }


def export_dpo_and_sidecar_v2(output_dir: Path | str, selected: Sequence[Mapping[str, Any]], *, metric_hash: str, prompt_contract_sha256: str, group_contract_sha256: str) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "scafvpa_dpo_export_manifest_v2", "splits": {}}
    for split in ("train", "validation"):
        rows = sorted((dict(row) for row in selected if row["split"] == split), key=lambda row: row["pair_unique_key"])
        content_keys = [row["pair_content_key"] for row in rows]
        if len(content_keys) != len(set(content_keys)):
            raise RuntimeError(f"duplicate pair_content_key in {split}")
        minimal, sidecars = [], []
        for index, row in enumerate(rows):
            dpo_row = {"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"]}
            if dpo_row["chosen"] == dpo_row["rejected"]:
                raise RuntimeError("chosen and rejected texts are identical")
            minimal.append(dpo_row)
            sidecars.append({
                "row_index": index,
                "pair_id": row["pair_id"],
                "pair_content_key": row["pair_content_key"],
                "pair_unique_key": row["pair_unique_key"],
                "minimal_dpo_row_sha256": stable_json_sha256(dpo_row),
                "chosen_candidate_id": row["chosen_candidate_id"],
                "rejected_candidate_id": row["rejected_candidate_id"],
                "signal_type": row["signal_type"],
                "matching_level": row["level"],
                "metric_sha256": metric_hash,
                "prompt_contract_sha256": prompt_contract_sha256,
                "group_contract_sha256": group_contract_sha256,
                "mh01_calibration_contract_sha256": row.get("mh01_calibration_contract_sha256"),
                "aligned_stability_aux_pair": bool(row.get("aligned_stability_aux_pair")),
                "mh01_buffer_b_eV_per_atom": row.get("mh01_buffer_b_eV_per_atom"),
                "mh01_signed_proxy_gap": row.get("mh01_signed_proxy_gap"),
                "mh01_min_required_gap": row.get("mh01_min_required_gap"),
                "mh01_chosen_interval_upper": row.get("mh01_chosen_interval_upper"),
                "mh01_rejected_interval_lower": row.get("mh01_rejected_interval_lower"),
            })
        dpo_path = output / f"preference_{split}.jsonl"
        sidecar_path = output / f"preference_{split}.sidecar.jsonl"
        write_jsonl_atomic(dpo_path, minimal)
        write_jsonl_atomic(sidecar_path, sidecars)
        verified_dpo = list(read_jsonl(dpo_path))
        verified_sidecars = list(read_jsonl(sidecar_path))
        if len(verified_dpo) != len(verified_sidecars):
            raise RuntimeError(f"DPO/sidecar row-count mismatch in {split}")
        for index, (dpo_row, sidecar_row) in enumerate(zip(verified_dpo, verified_sidecars)):
            if int(sidecar_row.get("row_index", -1)) != index:
                raise RuntimeError(f"non-contiguous sidecar row_index in {split}: {index}")
            if stable_json_sha256(dpo_row) != sidecar_row.get("minimal_dpo_row_sha256"):
                raise RuntimeError(f"DPO/sidecar row hash mismatch in {split}: {index}")
        dpo_sha = hashlib.sha256(dpo_path.read_bytes()).hexdigest()
        sidecar_sha = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
        manifest["splits"][split] = {"num_rows": len(rows), "dpo_sha256": dpo_sha, "sidecar_sha256": sidecar_sha}
    train_keys = {row["pair_content_key"] for row in selected if row["split"] == "train"}
    validation_keys = {row["pair_content_key"] for row in selected if row["split"] == "validation"}
    if train_keys & validation_keys:
        raise RuntimeError("train/validation pair_content_key overlap")
    write_json_atomic(output / "export_manifest.json", manifest)
    return manifest


def mh01_export_audit_v2(
    selected: Sequence[Mapping[str, Any]],
    *,
    mh01_calibration_contract: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Revalidate the dynamic 12/18-class contract after global selection."""

    cfg = {**PAIR_CONFIG_V2, **dict(config or {})}
    failures: list[str] = []
    calibration_enabled = bool(mh01_calibration_contract.get("enable_mh01"))
    legal_signal_count = int(mh01_calibration_contract.get("legal_signal_type_count", -1))
    calibration_hash = str(mh01_calibration_contract.get("mh01_calibration_contract_sha256", ""))
    selected_mh01 = [row for row in selected if str(row.get("signal_type", "")).startswith("MH01-")]
    selected_triple = [row for row in selected if row.get("family") == "triple_aux"]

    if calibration_enabled:
        if legal_signal_count != 18 or not mh01_calibration_contract.get("allow_18_class_export"):
            failures.append("enabled_calibration_does_not_allow_18_classes")
        b_value = mh01_calibration_contract.get("b_eV_per_atom")
        if not finite_number(b_value) or float(b_value) < 0:
            failures.append("enabled_calibration_has_invalid_buffer")
        else:
            b = float(b_value)
            for row in selected_mh01:
                if row.get("mh01_calibration_contract_sha256") != calibration_hash:
                    failures.append("mh01_calibration_hash_mismatch")
                    break
                if not (
                    finite_number(row.get("mh01_chosen_interval_upper"))
                    and float(row["mh01_chosen_interval_upper"]) <= 0.0
                    and finite_number(row.get("mh01_rejected_interval_lower"))
                    and float(row["mh01_rejected_interval_lower"]) > 0.0
                    and finite_number(row.get("mh01_min_required_gap"))
                    and math.isclose(float(row["mh01_min_required_gap"]), 2.0 * b, rel_tol=0.0, abs_tol=1e-12)
                ):
                    failures.append("mh01_interval_revalidation_failed")
                    break
        for split in ("train", "validation"):
            split_rows = [row for row in selected if row.get("split") == split]
            denominator = len(split_rows)
            mh_fraction = (
                sum(str(row.get("signal_type", "")).startswith("MH01-") for row in split_rows) / denominator
                if denominator
                else 0.0
            )
            triple_fraction = (
                sum(row.get("family") == "triple_aux" for row in split_rows) / denominator
                if denominator
                else 0.0
            )
            if mh_fraction > float(cfg["quota"]["max_stability_aux_fraction"]) + 1e-15:
                failures.append(f"{split}_mh01_fraction_exceeded")
            if triple_fraction > float(cfg["quota"]["max_triple_aux_fraction"]) + 1e-15:
                failures.append(f"{split}_triple_aux_fraction_exceeded")
    else:
        if legal_signal_count != 12 or not mh01_calibration_contract.get("allow_12_class_export"):
            failures.append("disabled_calibration_does_not_allow_12_classes")
        if mh01_calibration_contract.get("allow_18_class_export"):
            failures.append("disabled_calibration_allows_18_classes")
        if selected_mh01:
            failures.append("mh01_selected_while_disabled")
        if selected_triple:
            failures.append("triple_aux_selected_while_mh01_disabled")

    return {
        "failures": failures,
        "calibration_enabled": calibration_enabled,
        "calibration_status": mh01_calibration_contract.get("status"),
        "calibration_contract_sha256": calibration_hash,
        "legal_signal_type_count": legal_signal_count,
        "selected_mh01_count": len(selected_mh01),
        "selected_mh01_fraction": len(selected_mh01) / len(selected) if selected else 0.0,
        "selected_triple_aux_count": len(selected_triple),
        "selected_triple_aux_fraction": len(selected_triple) / len(selected) if selected else 0.0,
        "selected_mh01_by_novelty": dict(Counter(row["signal_type"].split("-")[1] for row in selected_mh01)),
        "selected_mh01_by_q": dict(Counter(row["q_type"] for row in selected_mh01)),
        "selected_mh01_by_level": dict(Counter(row["level"] for row in selected_mh01)),
    }


def build_preference_outputs_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path | str,
    preference_contract: Mapping[str, Any],
    mh01_calibration_contract: Mapping[str, Any],
    group_contract_sha256: str,
    metric_version: str,
    prompt_contract_sha256: str,
    supported_atomic_numbers: Sequence[int],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = {**PAIR_CONFIG_V2, **dict(config or {})}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    database = output / "pair_candidates.sqlite"
    counts = write_edges_sqlite_v2(
        database,
        iter_edges_v2(
            records,
            preference_contract=preference_contract,
            mh01_calibration_contract=mh01_calibration_contract,
            group_contract_sha256=group_contract_sha256,
            metric_version=metric_version,
            config=cfg,
        ),
    )
    merged_count = materialize_representatives_sqlite_v2(database)
    sqlite_stream_sha256 = sqlite_canonical_row_stream_sha256(database)
    selected, rejected = select_representatives_sqlite_v2(database, config=cfg)
    records_by_id = {str(row["candidate_id"]): row for row in records}
    nuisance = nuisance_audit_v2(selected, records_by_id, supported_atomic_numbers=supported_atomic_numbers)
    validation = [row for row in selected if row["split"] == "validation"]
    validation_candidates = {row[key] for row in validation for key in ("chosen_candidate_id", "rejected_candidate_id")}
    validation_groups = {row[key] for row in validation for key in ("chosen_leakage_group_id", "rejected_leakage_group_id")}
    train = [row for row in selected if row["split"] == "train"]
    train_candidates = {row[key] for row in train for key in ("chosen_candidate_id", "rejected_candidate_id")}
    train_scaffolds = {row[key] for row in train for key in ("chosen_scaffold_hash", "rejected_scaffold_hash")}
    validation_scaffolds = {row[key] for row in validation for key in ("chosen_scaffold_hash", "rejected_scaffold_hash")}
    train_content = {row["pair_content_key"] for row in train}
    validation_content = {row["pair_content_key"] for row in validation}
    gate = cfg["validation_gate"]
    pair_count_audit = validation_pair_count_audit_v2(len(validation), target=gate["pairs"])
    failures = []
    warnings = []
    if pair_count_audit["warning"] is not None:
        warnings.append(pair_count_audit["warning"])
    if len(validation_candidates) < gate["unique_candidates"]:
        failures.append("validation_unique_candidates_below_100")
    if len(validation_groups) < gate["leakage_groups"]:
        failures.append("validation_leakage_groups_below_50")
    if not nuisance.get("hard_gate_pass"):
        failures.append("train_core_nuisance_gate_failed")
    if train_candidates & validation_candidates:
        failures.append("train_validation_candidate_overlap")
    if train_scaffolds & validation_scaffolds:
        failures.append("train_validation_scaffold_overlap")
    if train_content & validation_content:
        failures.append("train_validation_pair_content_overlap")
    mh01_audit = mh01_export_audit_v2(
        selected,
        mh01_calibration_contract=mh01_calibration_contract,
        config=cfg,
    )
    failures.extend(mh01_audit["failures"])
    write_jsonl_atomic(output / "selected_edges.jsonl", selected)
    write_jsonl_atomic(output / "rejected_edges_audit.jsonl", rejected)
    write_json_atomic(output / "nuisance_audit.json", nuisance)
    statistics = {
        "candidate_edge_counts": counts,
        "num_merged_text_edges": merged_count,
        "num_selected": len(selected),
        "num_rejected_selection": len(rejected),
        "sqlite_canonical_row_stream_sha256": sqlite_stream_sha256,
        "sqlite_physical_bytes_are_not_scientific_identity": True,
        "selected_signal_counts": dict(Counter(row["signal_type"] for row in selected)),
        "selected_family_counts": dict(Counter(row["family"] for row in selected)),
        "mh01_calibration_status": mh01_audit["calibration_status"],
        "mh01_calibration_contract_sha256": mh01_audit["calibration_contract_sha256"],
        "legal_signal_type_count": mh01_audit["legal_signal_type_count"],
        "selected_mh01_count": mh01_audit["selected_mh01_count"],
        "selected_mh01_fraction": mh01_audit["selected_mh01_fraction"],
        "selected_triple_aux_count": mh01_audit["selected_triple_aux_count"],
        "selected_triple_aux_fraction": mh01_audit["selected_triple_aux_fraction"],
        "selected_mh01_by_novelty": mh01_audit["selected_mh01_by_novelty"],
        "selected_mh01_by_q": mh01_audit["selected_mh01_by_q"],
        "selected_mh01_by_level": mh01_audit["selected_mh01_by_level"],
        "validation_unique_candidates": len(validation_candidates),
        "validation_leakage_groups": len(validation_groups),
        "validation_core_coverage": {signal: sum(row["signal_type"] == signal for row in validation) for signal in sorted(CORE_SIGNAL_TYPES)},
        "coverage_warnings": [
            signal
            for signal in sorted(CORE_SIGNAL_TYPES)
            if (
                any(row["signal_type"] == signal for row in selected)
                or any(row["signal_type"] == signal for row in rejected)
            )
            and not any(row["signal_type"] == signal for row in validation)
        ],
        "reservoir_truncated": False,
        "export_gate_failures": failures,
        "export_gate_warnings": warnings,
        "validation_pair_count_audit": pair_count_audit,
        "config": cfg,
    }
    write_json_atomic(output / "pair_statistics.json", statistics)
    if failures:
        raise RuntimeError(f"DPO V2 export gate failed: {failures}")
    export = export_dpo_and_sidecar_v2(
        output,
        selected,
        metric_hash=metric_version,
        prompt_contract_sha256=prompt_contract_sha256,
        group_contract_sha256=group_contract_sha256,
    )
    statistics["export_manifest"] = export
    return statistics
