"""Deterministic covariate balancing for the FlowDPO64 RTMP_V3 export.

The frozen ScafVPA selector first establishes legal pairs and its degree caps.
This module only removes selected pairs.  It cannot create an illegal pair or
increase any candidate, scaffold, or cluster degree.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def _stable_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _composition_fractions(row: Mapping[str, Any]) -> dict[str, float]:
    """Match dpo_v3_preferences.composition_fractions_v3 exactly."""

    composition = row.get("composition")
    if not isinstance(composition, Mapping) or not composition:
        raise ValueError("invalid composition in nuisance balance")
    amounts = {str(element): float(amount) for element, amount in composition.items()}
    if any(not element or not math.isfinite(value) or value <= 0 for element, value in amounts.items()):
        raise ValueError("nonpositive or nonfinite composition in nuisance balance")
    elements = sorted(amounts)
    total = math.fsum(amounts[element] for element in elements)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("invalid composition total in nuisance balance")
    return {element: amounts[element] / total for element in elements}


def _audit_feature_vector(
    edge: Mapping[str, Any],
    records_by_id: Mapping[str, Mapping[str, Any]],
    elements: Sequence[str],
) -> list[float]:
    """Use the feature order frozen by dpo_v3_audits.nuisance_audit_v3."""

    chosen = records_by_id[str(edge["chosen_candidate_id"])]
    rejected = records_by_id[str(edge["rejected_candidate_id"])]
    chosen_fractions = _composition_fractions(chosen)
    rejected_fractions = _composition_fractions(rejected)
    chosen_presence = set(chosen_fractions)
    rejected_presence = set(rejected_fractions)
    vector = [
        chosen_fractions.get(element, 0.0) - rejected_fractions.get(element, 0.0)
        for element in elements
    ]
    vector.extend(
        float(element in chosen_presence) - float(element in rejected_presence)
        for element in elements
    )
    vector.extend((
        float(chosen["natom"]) - float(rejected["natom"]),
        float(len(chosen_presence) - len(rejected_presence)),
        float(chosen["completion_token_length"]) - float(rejected["completion_token_length"]),
        float(chosen["volume_per_atom"]) - float(rejected["volume_per_atom"]),
        float(chosen["c12"]) - float(rejected["c12"]),
        float(chosen["mixed_proxy_eV_per_atom"]) - float(rejected["mixed_proxy_eV_per_atom"]),
    ))
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("nonfinite nuisance balance feature")
    return vector


def _retained_auxiliary_counts(
    core_count: int,
    available_single: int,
    available_dual: int,
    quota: Mapping[str, float],
) -> tuple[int, int]:
    minimum_core = float(quota["min_core_fraction"])
    maximum_single = float(quota["max_single_aux_fraction"])
    maximum_dual = float(quota["max_dual_aux_fraction"])
    if not 0 < minimum_core <= 1 or not 0 <= maximum_single <= 1 or not 0 <= maximum_dual <= 1:
        raise ValueError("invalid RTMP_V3 family quota")
    maximum_total = min(
        core_count + available_single + available_dual,
        math.floor(core_count / minimum_core + 1e-9),
    )
    for total in range(maximum_total, core_count - 1, -1):
        needed = total - core_count
        single = min(available_single, math.floor(total * maximum_single + 1e-9), needed)
        dual = needed - single
        if dual <= available_dual and dual <= math.floor(total * maximum_dual + 1e-9):
            return single, dual
    raise RuntimeError("RTMP_V3 family quota has no feasible subset")


def balance_selected_preferences(
    selected: Sequence[Mapping[str, Any]],
    records_by_id: Mapping[str, Mapping[str, Any]],
    supported_elements: Sequence[str],
    quota: Mapping[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Match opposite C12 signs on the full audit feature vector.

    One-to-one minimum-cost matching retains every pair in the minority sign
    group and the same number from the majority group.  The cost is the squared
    Euclidean norm of the sum of standardized chosen-minus-rejected vectors.
    A low cost therefore balances the two retained nuisance directions.
    Validation pairs stay untouched; auxiliary train pairs are only thinned as
    needed to keep the frozen family quota after core balancing.
    """

    source = [dict(row) for row in selected]
    keys = [str(row["pair_unique_key"]) for row in source]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate selected pair_unique_key before nuisance balance")
    elements = sorted(map(str, supported_elements))
    if len(elements) != len(set(elements)):
        raise ValueError("duplicate supported element in nuisance balance")
    core = [row for row in source if row.get("split") == "train" and row.get("family") == "core"]
    positive = sorted((row for row in core if float(row["delta_c12_signed"]) > 0), key=lambda row: row["pair_unique_key"])
    negative = sorted((row for row in core if float(row["delta_c12_signed"]) < 0), key=lambda row: row["pair_unique_key"])
    zero = [row for row in core if float(row["delta_c12_signed"]) == 0]
    if len(positive) + len(negative) + len(zero) != len(core):
        raise ValueError("nonfinite C12 direction in nuisance balance")
    if not positive or not negative:
        raise RuntimeError("cannot balance RTMP_V3 core pairs: one C12 direction is absent")

    minority, majority = (positive, negative) if len(positive) <= len(negative) else (negative, positive)
    minority_vectors = np.asarray(
        [_audit_feature_vector(row, records_by_id, elements) for row in minority], dtype=np.float64
    )
    majority_vectors = np.asarray(
        [_audit_feature_vector(row, records_by_id, elements) for row in majority], dtype=np.float64
    )
    all_vectors = np.vstack((minority_vectors, majority_vectors))
    scales = np.std(all_vectors, axis=0)
    scales = np.where(scales > 1e-6, scales, 1.0)
    standardized_minority = minority_vectors / scales
    standardized_majority = majority_vectors / scales
    costs = np.sum(
        (standardized_minority[:, None, :] + standardized_majority[None, :, :]) ** 2,
        axis=2,
    )
    _, majority_indices = linear_sum_assignment(costs)
    retained_core_keys = {row["pair_unique_key"] for row in minority}
    retained_core_keys.update(majority[int(index)]["pair_unique_key"] for index in majority_indices)
    retained_core_keys.update(row["pair_unique_key"] for row in zero)

    train_single = [row for row in source if row.get("split") == "train" and row.get("family") == "single_aux"]
    train_dual = [row for row in source if row.get("split") == "train" and row.get("family") == "dual_aux"]
    single_count, dual_count = _retained_auxiliary_counts(
        len(retained_core_keys), len(train_single), len(train_dual), quota
    )
    retained_keys = set(retained_core_keys)
    retained_keys.update(row["pair_unique_key"] for row in train_single[:single_count])
    retained_keys.update(row["pair_unique_key"] for row in train_dual[:dual_count])
    retained_keys.update(row["pair_unique_key"] for row in source if row.get("split") == "validation")
    unexpected = [
        row["pair_unique_key"] for row in source
        if row.get("split") not in {"train", "validation"}
        or row.get("family") not in {"core", "single_aux", "dual_aux"}
    ]
    if unexpected:
        raise ValueError(f"unexpected RTMP_V3 selected pair roles: {unexpected[:10]}")
    retained = [row for row in source if row["pair_unique_key"] in retained_keys]
    excluded = []
    for row in source:
        if row["pair_unique_key"] not in retained_keys:
            excluded.append({
                **row,
                "selection_rejection_reason": (
                    "nuisance_balance_core_matching"
                    if row["family"] == "core" else "nuisance_balance_family_quota"
                ),
            })
    counts_before = Counter(f"{row['split']}:{row['family']}" for row in source)
    counts_after = Counter(f"{row['split']}:{row['family']}" for row in retained)
    report = {
        "schema": "flowdpo64_nuisance_balance_v1",
        "method": "minimum_cost_one_to_one_opposite_C12_sign_matching",
        "feature_contract": "dpo_v3_audits.nuisance_audit_v3 chosen_minus_rejected",
        "feature_count": int(all_vectors.shape[1]),
        "supported_elements": elements,
        "standardization": "population_std_of_initial_train_core; columns_with_std_le_1e-6_use_1",
        "validation_unchanged": True,
        "positive_core_before": len(positive),
        "negative_core_before": len(negative),
        "zero_core_before": len(zero),
        "matched_opposite_sign_pairs": len(minority),
        "counts_before": dict(sorted(counts_before.items())),
        "counts_after": dict(sorted(counts_after.items())),
        "excluded_count": len(excluded),
        "quota": dict(quota),
        "source_selected_pair_keys_sha256": _stable_sha256(keys),
        "balanced_selected_pair_keys_sha256": _stable_sha256(
            [row["pair_unique_key"] for row in retained]
        ),
    }
    return retained, excluded, report
