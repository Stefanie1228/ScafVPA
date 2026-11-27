"""Authoritative RTMP_V3 edge generation and deterministic selection.

The module is intentionally independent from the V2 selector.  V3 changes the
edge universe (L4), repair-channel margins and per-chosen sampling recipe, while
reusing small, already-tested V2 scalar/composition helpers.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import stable_json_sha256
from shared.runtime_support.dpo_candidate_io import read_jsonl, write_json_atomic, write_jsonl_atomic
from shared.rtmp_preference_mining.dpo_v2_evaluation import PREFERENCE_MATCHER_CONFIG, matcher_factory
from shared.rtmp_preference_mining.dpo_v2_preferences import chemical_system, classify_q, direct_preference_match, finite_number, relative_difference, training_prompt_v2
from shared.rtmp_preference_mining.dpo_v3_contracts import PAIR_CONFIG_V3, RECALL_CONFIG_V3
from shared.rtmp_preference_mining.dpo_v3_evaluation import channel_margin_pass_v3, repair_tier_v3


LEVEL_PRIORITY_V3 = {"L1": 0, "L2": 1, "L3": 2, "L4a": 3, "L4b": 4}
LEGAL_CHANNELS_V3 = {"R0->R0", "R0->R1", "R0->R2", "R1->R1", "R1->R2", "R2->R2"}
CORE_SIGNAL_TYPES_V3 = {
    "MH00-N00-Q0", "MH00-N11-Q0", "MH11-N00-Q0", "MH11-N11-Q0"
}


def _config(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    result = dict(PAIR_CONFIG_V3)
    if overrides:
        for key, value in overrides.items():
            result[key] = value
    return result


def completion_hash_v3(row: Mapping[str, Any]) -> str:
    return str(row.get("scaffold_sha256") or stable_json_sha256(str(row.get("canonicalized_scaffold", ""))))


def prompt_hash_v3(row: Mapping[str, Any]) -> str:
    return stable_json_sha256({"schema": "scafvpa_training_prompt_v3", "text": training_prompt_v2(str(row.get("prompt", "")))})


def element_jaccard(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    first, second = set(chemical_system(left)), set(chemical_system(right))
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def composition_fractions_v3(row: Mapping[str, Any]) -> dict[str, float]:
    """Return canonical element fractions with deterministic float arithmetic.

    Dry-run and formal preference construction run in separate Python
    processes.  Sorting before ``math.fsum`` prevents hash-randomized set or
    mapping iteration from changing scientific JSON bytes at the last bit.
    """

    composition = row.get("composition")
    if not isinstance(composition, Mapping) or not composition:
        raise ValueError("invalid composition")
    values: dict[str, float] = {}
    for raw_element, raw_amount in composition.items():
        element = str(raw_element)
        if not element or element in values:
            raise ValueError("duplicate or empty canonical composition element")
        amount = float(raw_amount)
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("composition amounts must be positive and finite")
        values[element] = amount
    elements = sorted(values)
    total = math.fsum(values[element] for element in elements)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("invalid composition total")
    return {element: values[element] / total for element in elements}


def composition_tv_v3(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    """Total-variation composition distance in canonical element order."""

    first, second = composition_fractions_v3(left), composition_fractions_v3(right)
    elements = sorted(set(first) | set(second))
    return 0.5 * math.fsum(
        abs(first.get(element, 0.0) - second.get(element, 0.0))
        for element in elements
    )


def log_bin_v3(value: float) -> int:
    if not finite_number(value) or float(value) <= 0:
        raise ValueError("log bin requires positive finite input")
    return math.floor(math.log(float(value)) / math.log(1.1))


def _same_species_counts(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    try:
        if int(left["natom"]) != int(right["natom"]):
            return False
        left_counts = {str(key): float(value) for key, value in (left.get("composition") or {}).items()}
        right_counts = {str(key): float(value) for key, value in (right.get("composition") or {}).items()}
        if set(left_counts) != set(right_counts):
            return False
        return all(
            math.isfinite(left_counts[element])
            and math.isfinite(right_counts[element])
            and abs(left_counts[element] - right_counts[element]) <= 1e-8
            for element in left_counts
        )
    except (KeyError, TypeError, ValueError):
        return False


def pair_level_v3(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    recall_mode: str,
    matcher: Any | None = None,
) -> tuple[str | None, dict[str, float]]:
    if recall_mode not in {"L4a", "L4b"}:
        raise ValueError("recall_mode must be the human-frozen L4a or L4b")
    try:
        token_rel = relative_difference(float(left["completion_token_length"]), float(right["completion_token_length"]))
        vpa_rel = relative_difference(float(left["volume_per_atom"]), float(right["volume_per_atom"]))
        tv = composition_tv_v3(left, right)
        jaccard = element_jaccard(left, right)
        same_natom = int(left["natom"]) == int(right["natom"])
    except (KeyError, TypeError, ValueError):
        return None, {}
    diagnostics = {
        "token_relative_difference": token_rel,
        "vpa_relative_difference": vpa_rel,
        "composition_tv": tv,
        "element_jaccard": jaccard,
    }
    strict_match = same_natom and _same_species_counts(left, right) and direct_preference_match(left, right, matcher)
    if strict_match and token_rel <= 0.10 and vpa_rel <= 0.05:
        return "L1", diagnostics
    if same_natom and left.get("reduced_formula") == right.get("reduced_formula") and token_rel <= 0.10 and vpa_rel <= 0.10:
        return "L2", diagnostics
    if (
        same_natom and len(chemical_system(left)) == len(chemical_system(right))
        and chemical_system(left) == chemical_system(right)
        and token_rel <= 0.10 and vpa_rel <= 0.10 and tv <= 0.25
    ):
        return "L3", diagnostics
    threshold = float(RECALL_CONFIG_V3[recall_mode.lower()]["element_jaccard_min"])
    if (
        same_natom and len(chemical_system(left)) == len(chemical_system(right))
        and token_rel <= 0.10 and vpa_rel <= 0.10 and jaccard >= threshold and tv <= 0.50
    ):
        return recall_mode, diagnostics
    return None, diagnostics


def _classify_mh_same_tier(chosen: Mapping[str, Any], rejected: Mapping[str, Any]) -> tuple[str | None, str | None]:
    chosen_tier, rejected_tier = chosen.get("mixed_proxy_tier"), rejected.get("mixed_proxy_tier")
    if chosen_tier != rejected_tier or chosen_tier not in {"MH0", "MH1"}:
        return None, "mh01_disabled_or_invalid_direction"
    delta = float(rejected["mixed_proxy_eV_per_atom"]) - float(chosen["mixed_proxy_eV_per_atom"])
    if abs(delta) > 0.02:
        return None, "same_tier_proxy_caliper_failed"
    return ("MH00" if chosen_tier == "MH0" else "MH11"), None


def _signal_type(chosen: Mapping[str, Any], rejected: Mapping[str, Any], mh_code: str, q_type: str) -> str | None:
    novelty = {
        ("N0", "N0"): "N00",
        ("N1", "N1"): "N11",
        ("N1", "N0"): "N10",
    }.get((chosen.get("novelty_tier"), rejected.get("novelty_tier")))
    return f"{mh_code}-{novelty}-{q_type}" if novelty and q_type in {"Q0", "Qplus"} else None


def signal_family_v3(signal_type: str) -> str:
    auxiliary = int("-N10-" in signal_type) + int(signal_type.endswith("-Qplus"))
    return ("core", "single_aux", "dual_aux")[auxiliary]


def nuisance_distance_v3(
    *,
    q_type: str,
    delta_c12_signed: float,
    epsilon12: float,
    u12: float,
    delta_proxy: float,
    level: str,
    diagnostics: Mapping[str, float],
) -> float:
    values = [delta_c12_signed, epsilon12, u12, delta_proxy, *diagnostics.values()]
    if not all(finite_number(value) for value in values) or epsilon12 <= 0 or u12 <= epsilon12:
        raise ValueError("nonfinite nuisance component")
    if q_type == "Q0":
        d12 = abs(delta_c12_signed) / epsilon12
    elif q_type == "Qplus":
        d12 = (delta_c12_signed - epsilon12) / (u12 - epsilon12)
    else:
        raise ValueError("invalid Q type")
    vpa_caliper = 0.05 if level == "L1" else 0.10
    composition_caliper = 0.50 if level in {"L4a", "L4b"} else 0.25
    distance = (
        d12
        + abs(delta_proxy) / 0.02
        + diagnostics["token_relative_difference"] / 0.10
        + diagnostics["vpa_relative_difference"] / vpa_caliper
        + diagnostics["composition_tv"] / composition_caliper
    )
    if level in {"L4a", "L4b"}:
        distance += 1.0 - diagnostics["element_jaccard"]
    if not math.isfinite(distance):
        raise ValueError("nonfinite nuisance distance")
    return float(distance)


def evaluate_candidate_pair_v3(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    preference_contract: Mapping[str, Any],
    recall_mode: str,
    group_contract_sha256: str,
    metric_version: str = "scafvpa_metric_v3",
    aggregation_mode: str = "single_eval",
    matcher: Any | None = None,
) -> tuple[dict[str, Any] | None, str]:
    for field in ("experiment", "prompt", "group_split"):
        if left.get(field) != right.get(field):
            return None, f"different_{field}"
    if left.get("candidate_id") == right.get("candidate_id"):
        return None, "same_candidate_id"
    if completion_hash_v3(left) == completion_hash_v3(right):
        return None, "same_canonical_scaffold_hash"
    if str(left.get("canonicalized_scaffold")) == str(right.get("canonicalized_scaffold")):
        return None, "same_canonical_completion"
    if not left.get("core_candidate_eligible") or not right.get("core_candidate_eligible"):
        return None, "not_core_candidate_eligible"
    required = ("c01", "c12", "mixed_proxy_eV_per_atom", "completion_token_length", "volume_per_atom")
    if any(not finite_number(row.get(field)) for row in (left, right) for field in required):
        return None, "nonfinite_pair_metric"
    if float(left["c01"]) == float(right["c01"]):
        return None, "equal_c01"
    chosen, rejected = (left, right) if float(left["c01"]) < float(right["c01"]) else (right, left)
    delta_c01 = float(rejected["c01"]) - float(chosen["c01"])
    chosen_tier = str(chosen.get("repair_tier") or repair_tier_v3(float(chosen["c01"]), preference_contract))
    rejected_tier = str(rejected.get("repair_tier") or repair_tier_v3(float(rejected["c01"]), preference_contract))
    channel = f"{chosen_tier}->{rejected_tier}"
    if channel not in LEGAL_CHANNELS_V3 or channel in set(preference_contract.get("disabled_repair_channels", [])):
        return None, "illegal_or_disabled_repair_channel"
    if not channel_margin_pass_v3(channel, delta_c01, preference_contract):
        return None, "c01_channel_margin_failed"
    mh_code, mh_error = _classify_mh_same_tier(chosen, rejected)
    if mh_error:
        return None, mh_error
    if (chosen.get("novelty_tier"), rejected.get("novelty_tier")) not in {("N0", "N0"), ("N1", "N1"), ("N1", "N0")}:
        return None, "invalid_novelty_direction"
    epsilon12 = float(preference_contract["c12"]["epsilon12"])
    u12 = float(preference_contract["c12"]["u12"])
    delta_c12 = float(rejected["c12"]) - float(chosen["c12"])
    q_type = classify_q(delta_c12, epsilon12, u12)
    if q_type not in {"Q0", "Qplus"}:
        return None, q_type.lower()
    level, diagnostics = pair_level_v3(chosen, rejected, recall_mode=recall_mode, matcher=matcher)
    if level is None:
        return None, "no_matching_level"
    delta_proxy = float(rejected["mixed_proxy_eV_per_atom"]) - float(chosen["mixed_proxy_eV_per_atom"])
    try:
        nuisance = nuisance_distance_v3(
            q_type=q_type, delta_c12_signed=delta_c12, epsilon12=epsilon12, u12=u12,
            delta_proxy=delta_proxy, level=level, diagnostics=diagnostics,
        )
    except ValueError as exc:
        return None, str(exc).replace(" ", "_")
    signal_type = _signal_type(chosen, rejected, str(mh_code), q_type)
    if signal_type is None:
        return None, "illegal_signal_type"
    prompt_hash = prompt_hash_v3(chosen)
    chosen_hash, rejected_hash = completion_hash_v3(chosen), completion_hash_v3(rejected)
    content_payload = {
        "schema": "scafvpa_pair_content_v3",
        "prompt_hash": prompt_hash,
        "chosen_scaffold_hash": chosen_hash,
        "rejected_scaffold_hash": rejected_hash,
        "metric_version": metric_version,
        "aggregation_mode": aggregation_mode,
    }
    content_key = stable_json_sha256(content_payload)
    unique_key = stable_json_sha256({
        **content_payload, "schema": "scafvpa_pair_unique_v3", "experiment": chosen["experiment"],
        "split": chosen["group_split"], "group_contract_sha256": group_contract_sha256,
    })
    candidate_pair_key = stable_json_sha256({
        "schema": "scafvpa_candidate_pair_v3", "chosen": chosen["candidate_id"], "rejected": rejected["candidate_id"]
    })
    edge = {
        "pair_id": "pair-" + unique_key[:24],
        "pair_content_key": content_key,
        "pair_unique_key": unique_key,
        "candidate_pair_key": candidate_pair_key,
        "experiment": chosen["experiment"], "split": chosen["group_split"],
        "prompt": training_prompt_v2(str(chosen["prompt"])), "prompt_hash": prompt_hash,
        "chosen": str(chosen["canonicalized_scaffold"]), "rejected": str(rejected["canonicalized_scaffold"]),
        "chosen_candidate_id": str(chosen["candidate_id"]), "rejected_candidate_id": str(rejected["candidate_id"]),
        "chosen_scaffold_hash": chosen_hash, "rejected_scaffold_hash": rejected_hash,
        "chosen_cluster_id": chosen.get("pair_cap_cluster_id"), "rejected_cluster_id": rejected.get("pair_cap_cluster_id"),
        "chosen_leakage_group_id": chosen.get("leakage_group_id"), "rejected_leakage_group_id": rejected.get("leakage_group_id"),
        "signal_type": signal_type, "family": signal_family_v3(signal_type), "level": level,
        "repair_channel": channel, "q_type": q_type, "delta_c01": delta_c01,
        "delta_c12_signed": delta_c12, "delta_mixed_proxy": delta_proxy,
        "chosen_c01": float(chosen["c01"]), "rejected_c01": float(rejected["c01"]),
        "chosen_c12": float(chosen["c12"]), "rejected_c12": float(rejected["c12"]),
        "chosen_repair_tier": chosen_tier, "rejected_repair_tier": rejected_tier,
        "m_adj": float(preference_contract["margins"]["m_adj"]),
        "m_same": float(preference_contract["margins"]["m_same"]),
        "effective_margin_rule": (
            "tier_separation_and_positive_delta" if channel == "R0->R2"
            else "m_adj" if channel in {"R0->R1", "R1->R2"} else "m_same"
        ),
        "chosen_mixed_proxy": float(chosen["mixed_proxy_eV_per_atom"]),
        "rejected_mixed_proxy": float(rejected["mixed_proxy_eV_per_atom"]),
        "mh_direction": mh_code,
        "chosen_novelty": chosen.get("novelty_tier"), "rejected_novelty": rejected.get("novelty_tier"),
        "novelty_direction": signal_type.split("-")[1],
        "nuisance_distance": nuisance, "scientific_hard_gates_passed": True,
        "metric_version": metric_version, "aggregation_mode": aggregation_mode,
        "group_contract_sha256": group_contract_sha256,
        "scaler_contract_sha256": chosen.get("group_scaler_contract_sha256"),
        "preference_contract_sha256": preference_contract.get("group_preference_contract_sha256"),
        "processing_contract_sha256": chosen.get("processing_contract_sha256"),
        "duplicate_edge_count": 1,
        "merged_candidate_pairs": [[str(chosen["candidate_id"]), str(rejected["candidate_id"])]],
        **diagnostics,
    }
    return edge, "accepted"


def candidate_pair_keys_v3(records: Sequence[Mapping[str, Any]], *, recall_mode: str) -> Iterator[tuple[str, str]]:
    if recall_mode not in {"L4a", "L4b"}:
        raise ValueError("formal recall mode must be frozen")
    outer: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        if row.get("core_candidate_eligible"):
            outer[(row.get("experiment"), row.get("prompt"), row.get("group_split"))].append(row)
    def emit_rows(
        left_rows: Sequence[Mapping[str, Any]],
        right_rows: Sequence[Mapping[str, Any]] | None = None,
        *,
        predicate: Any | None = None,
    ) -> Iterator[tuple[str, str]]:
        first = sorted(left_rows, key=lambda row: str(row["candidate_id"]))
        if right_rows is None:
            for index, left in enumerate(first):
                for right in first[index + 1:]:
                    if predicate is None or predicate(left, right):
                        yield str(left["candidate_id"]), str(right["candidate_id"])
            return
        second = sorted(right_rows, key=lambda row: str(row["candidate_id"]))
        for left in first:
            for right in second:
                if predicate is None or predicate(left, right):
                    yield tuple(sorted((str(left["candidate_id"]), str(right["candidate_id"]))))

    for bucket in outer.values():
        l2: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        l3: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        l4: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for row in bucket:
            l2[(row.get("reduced_formula"), int(row.get("natom", -1)))].append(row)
            try:
                common = (int(row["natom"]), len(chemical_system(row)), log_bin_v3(float(row["volume_per_atom"])), log_bin_v3(float(row["completion_token_length"])))
                l3[(common[0], common[1], chemical_system(row), common[2], common[3])].append(row)
                for element in chemical_system(row):
                    l4[(element, *common)].append(row)
            except (KeyError, TypeError, ValueError):
                continue
        for key in sorted(l2, key=str):
            yield from emit_rows(l2[key])
        l3_keys = sorted(l3, key=str)
        l3_rank = {key: index for index, key in enumerate(l3_keys)}
        for key in l3_keys:
            rows = l3[key]
            natom, nelements, system, vbin, tbin = key
            for dv in range(-2, 3):
                for dt in range(-2, 3):
                    neighbour = (natom, nelements, system, vbin + dv, tbin + dt)
                    if neighbour not in l3 or l3_rank[neighbour] < l3_rank[key]:
                        continue
                    # Pairs with the same reduced formula/natom already have a
                    # unique L2 owner.  The L2 recall still runs the full
                    # L1->L4 classifier, so excluding them here cannot lose a
                    # fallback edge.
                    owner = lambda left, right: not (
                        left.get("reduced_formula") == right.get("reduced_formula")
                        and int(left.get("natom", -1)) == int(right.get("natom", -1))
                    )
                    yield from emit_rows(rows, None if neighbour == key else l3[neighbour], predicate=owner)
        l4_keys = sorted(l4, key=str)
        l4_rank = {key: index for index, key in enumerate(l4_keys)}
        for key in l4_keys:
            rows = l4[key]
            element, natom, nelements, vbin, tbin = key
            for dv in range(-2, 3):
                for dt in range(-2, 3):
                    neighbour = (element, natom, nelements, vbin + dv, tbin + dt)
                    if neighbour not in l4 or l4_rank[neighbour] < l4_rank[key]:
                        continue

                    def l4_owner(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
                        left_system, right_system = chemical_system(left), chemical_system(right)
                        if left_system == right_system:
                            # Same-system pairs are uniquely recalled by L3;
                            # pair_level_v3 may still classify them as L4.
                            return False
                        shared = sorted(set(left_system) & set(right_system))
                        return bool(shared) and shared[0] == element

                    yield from emit_rows(
                        rows, None if neighbour == key else l4[neighbour], predicate=l4_owner
                    )


def iter_edges_v3(
    records: Sequence[Mapping[str, Any]], *, preference_contract: Mapping[str, Any], recall_mode: str,
    group_contract_sha256: str, count_only: bool = False,
) -> Iterator[dict[str, Any]]:
    by_id = {str(row["candidate_id"]): row for row in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate candidate IDs")
    matcher = matcher_factory(PREFERENCE_MATCHER_CONFIG)
    for left_id, right_id in candidate_pair_keys_v3(records, recall_mode=recall_mode):
        edge, _ = evaluate_candidate_pair_v3(
            by_id[left_id], by_id[right_id], preference_contract=preference_contract,
            recall_mode=recall_mode, group_contract_sha256=group_contract_sha256, matcher=matcher,
        )
        if edge:
            yield {"pair_content_key": edge["pair_content_key"]} if count_only else edge


def quantized_sort_key_v3(value: float) -> int:
    if not finite_number(value):
        raise ValueError("sort key requires finite value")
    normalized = 0.0 if abs(float(value)) < 5e-13 else float(value)
    quantized = Decimal(str(normalized)).quantize(Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN)
    result = int(quantized * Decimal(10**12))
    if not -(2**63) <= result < 2**63:
        raise OverflowError("sort key exceeds SQLite int64")
    return result


SQLITE_EDGE_COLUMNS_V3 = (
    "candidate_pair_key", "pair_content_key", "pair_unique_key", "split",
    "family_rank", "level_rank", "nuisance_sort", "delta_c01_sort", "payload_json",
)


def materialize_edge_sqlite_v3(
    database_path: Path | str,
    edges: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Write legal edges and hash a canonical row stream, never SQLite bytes."""

    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute(
            "CREATE TABLE candidate_edges_v3 ("
            "candidate_pair_key TEXT PRIMARY KEY, pair_content_key TEXT NOT NULL, "
            "pair_unique_key TEXT NOT NULL, split TEXT NOT NULL CHECK(split IN ('train','validation')), "
            "family_rank INTEGER NOT NULL, level_rank INTEGER NOT NULL, "
            "nuisance_sort INTEGER NOT NULL, delta_c01_sort INTEGER NOT NULL, payload_json TEXT NOT NULL)"
        )
        count = 0
        family_rank = {"core": 0, "single_aux": 1, "dual_aux": 2}
        for source in edges:
            edge = dict(source)
            if not edge.get("scientific_hard_gates_passed"):
                raise ValueError("SQLite edge store accepts legal scientific edges only")
            payload = json.dumps(edge, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            connection.execute(
                "INSERT INTO candidate_edges_v3 VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    str(edge["candidate_pair_key"]), str(edge["pair_content_key"]),
                    str(edge["pair_unique_key"]), str(edge["split"]),
                    family_rank[str(edge["family"])], LEVEL_PRIORITY_V3[str(edge["level"])],
                    quantized_sort_key_v3(float(edge["nuisance_distance"])),
                    quantized_sort_key_v3(float(edge["delta_c01"])), payload,
                ),
            )
            count += 1
        connection.commit()
    finally:
        connection.close()
    rows, stream_hash = read_edge_sqlite_v3(path)
    if len(rows) != count:
        raise RuntimeError("SQLite materialization row-count mismatch")
    return {
        "schema": "scafvpa_edge_sqlite_manifest_v3",
        "database_path": str(path),
        "num_legal_edges": count,
        "edge_universe_exhausted": True,
        "reservoir_truncated": False,
        "canonical_select_columns": list(SQLITE_EDGE_COLUMNS_V3),
        "canonical_order_by": "split,family_rank,level_rank,nuisance_sort,delta_c01_sort DESC,pair_unique_key,candidate_pair_key",
        "canonical_row_stream_sha256": stream_hash,
        "sqlite_physical_bytes_are_not_a_scientific_hash": True,
    }


def read_edge_sqlite_v3(database_path: Path | str) -> tuple[list[dict[str, Any]], str]:
    connection = sqlite3.connect(Path(database_path))
    try:
        raw_rows = connection.execute(
            "SELECT candidate_pair_key,pair_content_key,pair_unique_key,split,family_rank,level_rank,"
            "nuisance_sort,delta_c01_sort,payload_json FROM candidate_edges_v3 "
            "ORDER BY split,family_rank,level_rank,nuisance_sort,delta_c01_sort DESC,pair_unique_key,candidate_pair_key"
        ).fetchall()
    finally:
        connection.close()
    canonical, output = [], []
    for raw in raw_rows:
        record = dict(zip(SQLITE_EDGE_COLUMNS_V3, raw))
        payload = json.loads(str(record["payload_json"]))
        if str(payload.get("candidate_pair_key")) != str(record["candidate_pair_key"]):
            raise RuntimeError("SQLite edge payload/key mismatch")
        output.append(payload)
        canonical.append(record)
    stream_hash = stable_json_sha256({
        "schema": "scafvpa_edge_canonical_row_stream_v3",
        "columns": list(SQLITE_EDGE_COLUMNS_V3),
        "rows": canonical,
    })
    return output, stream_hash


def _representative_order(edge: Mapping[str, Any]) -> tuple[Any, ...]:
    return (LEVEL_PRIORITY_V3[str(edge["level"])], quantized_sort_key_v3(float(edge["nuisance_distance"])), -quantized_sort_key_v3(float(edge["delta_c01"])), str(edge["candidate_pair_key"]))


def merge_duplicate_text_edges_v3(edges: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source in edges:
        grouped[str(source["pair_content_key"])].append(dict(source))
    output = []
    for content_key in sorted(grouped):
        candidates = sorted(grouped[content_key], key=_representative_order)
        representative = candidates[0]
        representative["duplicate_edge_count"] = len(candidates)
        representative["merged_candidate_pairs"] = sorted([[item["chosen_candidate_id"], item["rejected_candidate_id"]] for item in candidates])
        output.append(representative)
    return output


def _edge_order(edge: Mapping[str, Any]) -> tuple[Any, ...]:
    family_priority = {"core": 0, "single_aux": 1, "dual_aux": 2}
    return (
        family_priority.get(str(edge["family"]), 99), LEVEL_PRIORITY_V3[str(edge["level"])],
        quantized_sort_key_v3(float(edge["nuisance_distance"])), -quantized_sort_key_v3(float(edge["delta_c01"])),
        str(edge["pair_unique_key"]),
    )


def select_edges_v3(edges: Iterable[Mapping[str, Any]], *, config: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfg = _config(config)
    representatives = merge_duplicate_text_edges_v3(edge for edge in edges if edge.get("scientific_hard_gates_passed", True))
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for split in ("train", "validation"):
        pool = sorted((dict(edge) for edge in representatives if edge.get("split") == split), key=_edge_order)
        # The frozen V3 first-pass recipe applies independently to every
        # chosen candidate, repair channel *and exact signal type*.  Grouping
        # only by channel would let a plentiful auxiliary direction suppress
        # other scientifically legal directions before the global selector.
        by_chosen_channel_signal: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for item in pool:
            by_chosen_channel_signal[(
                str(item["chosen_candidate_id"]), str(item["repair_channel"]), str(item["signal_type"])
            )].append(item)
        first_pass: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []
        for key in sorted(by_chosen_channel_signal):
            _chosen, channel, _signal_type = key
            tier = channel.split("->", 1)[0]
            limit = int(cfg["sampling_recipe"].get(tier, {}).get(channel, 0))
            candidates = sorted(by_chosen_channel_signal[key], key=_edge_order)
            first_pass.extend(candidates[:limit])
            for item in candidates[limit:]:
                item["selection_rejection_reason"] = "per_chosen_channel_signal_quota"
                deferred.append(item)

        candidate_chosen, candidate_rejected, candidate_total = Counter(), Counter(), Counter()
        scaffold_chosen, scaffold_rejected, scaffold_total = Counter(), Counter(), Counter()
        cluster_participation: Counter[str] = Counter()
        chosen_members: dict[str, set[str]] = defaultdict(set)
        family_counts: Counter[str] = Counter()
        channel_counts: Counter[str] = Counter()
        split_selected: list[dict[str, Any]] = []

        def try_select(item: dict[str, Any], *, residual: bool) -> str | None:
            chosen, rejected_id = str(item["chosen_candidate_id"]), str(item["rejected_candidate_id"])
            cs, rs = str(item["chosen_scaffold_hash"]), str(item["rejected_scaffold_hash"])
            cc = str(item.get("chosen_cluster_id") or f"candidate:{chosen}")
            rc = str(item.get("rejected_cluster_id") or f"candidate:{rejected_id}")
            caps = cfg["caps"]
            checks = (
                (candidate_chosen[chosen] >= caps["candidate_chosen"], "candidate_chosen_degree_cap"),
                (candidate_rejected[rejected_id] >= caps["candidate_rejected"], "candidate_rejected_degree_cap"),
                (candidate_total[chosen] >= caps["candidate_total"] or candidate_total[rejected_id] >= caps["candidate_total"], "candidate_total_degree_cap"),
                (scaffold_chosen[cs] >= caps["scaffold_chosen"], "scaffold_chosen_degree_cap"),
                (scaffold_rejected[rs] >= caps["scaffold_rejected"], "scaffold_rejected_degree_cap"),
                (scaffold_total[cs] >= caps["scaffold_total"] or scaffold_total[rs] >= caps["scaffold_total"], "scaffold_total_degree_cap"),
                (chosen not in chosen_members[cc] and len(chosen_members[cc]) >= caps["chosen_unique_candidates_per_cluster"], "chosen_candidates_per_cluster_cap"),
                (cluster_participation[cc] >= caps["cluster_participation"] or cluster_participation[rc] >= caps["cluster_participation"], "cluster_participation_cap"),
            )
            reason = next((name for failed, name in checks if failed), None)
            family = str(item["family"])
            projected_total = len(split_selected) + 1
            projected = family_counts.copy(); projected[family] += 1
            quota = cfg["quota"]
            if reason is None and family != "core":
                if family_counts["core"] / projected_total < quota["min_core_fraction"]:
                    reason = "minimum_core_fraction"
                elif family == "single_aux" and projected[family] / projected_total > quota["max_single_aux_fraction"]:
                    reason = "single_aux_fraction"
                elif family == "dual_aux" and projected[family] / projected_total > quota["max_dual_aux_fraction"]:
                    reason = "dual_aux_fraction"
            if reason:
                return reason
            item["chosen_candidate_degree_at_selection"] = candidate_total[chosen]
            item["rejected_candidate_degree_at_selection"] = candidate_total[rejected_id]
            item["chosen_scaffold_degree_at_selection"] = scaffold_total[cs]
            item["rejected_scaffold_degree_at_selection"] = scaffold_total[rs]
            item["selection_pass"] = "residual_rebalancing" if residual else "per_chosen_recipe"
            split_selected.append(item); family_counts[family] += 1; channel_counts[str(item["repair_channel"])] += 1
            candidate_chosen[chosen] += 1; candidate_rejected[rejected_id] += 1; candidate_total[chosen] += 1; candidate_total[rejected_id] += 1
            scaffold_chosen[cs] += 1; scaffold_rejected[rs] += 1; scaffold_total[cs] += 1; scaffold_total[rs] += 1
            chosen_members[cc].add(chosen); cluster_participation[cc] += 1
            if rc != cc: cluster_participation[rc] += 1
            return None

        for item in sorted(first_pass, key=_edge_order):
            reason = try_select(item, residual=False)
            if reason:
                item["selection_rejection_reason"] = reason; rejected.append(item)
        existing_channels = sorted({str(item["repair_channel"]) for item in pool})
        for channel in existing_channels:
            if channel_counts[channel] > 0:
                continue
            for item in sorted((x for x in deferred if x["repair_channel"] == channel), key=_edge_order):
                reason = try_select(item, residual=True)
                if reason is None:
                    deferred.remove(item)
                    break
        rejected.extend(deferred)
        selected.extend(split_selected)
    return selected, rejected


def export_dpo_and_sidecar_v3(
    output_dir: Path | str,
    selected: Sequence[Mapping[str, Any]],
    *,
    metric_sha256: str,
    prompt_contract_sha256: str,
    group_contract_sha256: str,
) -> dict[str, Any]:
    """Export minimal TRL rows and a line-for-line cryptographic sidecar."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"schema": "scafvpa_dpo_export_manifest_v3", "splits": {}}
    for split in ("train", "validation"):
        rows = sorted((dict(row) for row in selected if row["split"] == split), key=lambda item: str(item["pair_unique_key"]))
        content_keys = [str(row["pair_content_key"]) for row in rows]
        if len(content_keys) != len(set(content_keys)):
            raise RuntimeError(f"duplicate pair_content_key in {split}")
        minimal = []
        sidecars = []
        for index, row in enumerate(rows):
            required_hashes = (
                "scaler_contract_sha256", "preference_contract_sha256", "processing_contract_sha256"
            )
            missing_hashes = [name for name in required_hashes if not row.get(name)]
            if missing_hashes:
                raise RuntimeError(f"selected edge lacks provenance hashes: {missing_hashes}")
            dpo_row = {"prompt": row["prompt"], "chosen": row["chosen"], "rejected": row["rejected"]}
            if dpo_row["chosen"] == dpo_row["rejected"]:
                raise RuntimeError("chosen/rejected text identity")
            minimal.append(dpo_row)
            sidecars.append({
                "row_index": index, "pair_id": row["pair_id"],
                "pair_content_key": row["pair_content_key"], "pair_unique_key": row["pair_unique_key"],
                "minimal_dpo_row_sha256": stable_json_sha256(dpo_row),
                "chosen_candidate_id": row["chosen_candidate_id"], "rejected_candidate_id": row["rejected_candidate_id"],
                "candidate_pair_key": row["candidate_pair_key"],
                "chosen_scaffold_hash": row["chosen_scaffold_hash"], "rejected_scaffold_hash": row["rejected_scaffold_hash"],
                "signal_type": row["signal_type"], "matching_level": row["level"],
                "chosen_c01": row["chosen_c01"], "rejected_c01": row["rejected_c01"], "delta_c01": row["delta_c01"],
                "chosen_c12": row["chosen_c12"], "rejected_c12": row["rejected_c12"], "delta_c12_signed": row["delta_c12_signed"],
                "chosen_repair_tier": row["chosen_repair_tier"], "rejected_repair_tier": row["rejected_repair_tier"],
                "repair_channel": row["repair_channel"], "effective_margin_rule": row["effective_margin_rule"],
                "m_adj": row["m_adj"], "m_same": row["m_same"],
                "chosen_mixed_proxy": row["chosen_mixed_proxy"], "rejected_mixed_proxy": row["rejected_mixed_proxy"],
                "mh_direction": row["mh_direction"], "chosen_novelty": row["chosen_novelty"],
                "rejected_novelty": row["rejected_novelty"], "novelty_direction": row["novelty_direction"],
                "q_type": row["q_type"], "nuisance_distance": row["nuisance_distance"],
                "element_jaccard": row["element_jaccard"], "composition_tv": row["composition_tv"],
                "token_relative_difference": row["token_relative_difference"],
                "vpa_relative_difference": row["vpa_relative_difference"],
                "chosen_candidate_degree_at_selection": row["chosen_candidate_degree_at_selection"],
                "rejected_candidate_degree_at_selection": row["rejected_candidate_degree_at_selection"],
                "leakage_group_ids": [row["chosen_leakage_group_id"], row["rejected_leakage_group_id"]],
                "cluster_ids": [row["chosen_cluster_id"], row["rejected_cluster_id"]],
                "metric_sha256": metric_sha256, "prompt_contract_sha256": prompt_contract_sha256,
                "group_contract_sha256": group_contract_sha256,
                "scaler_contract_sha256": row.get("scaler_contract_sha256"),
                "preference_contract_sha256": row.get("preference_contract_sha256"),
                "processing_contract_sha256": row.get("processing_contract_sha256"),
            })
        dpo_path = output / f"preference_{split}.jsonl"
        sidecar_path = output / f"preference_{split}.sidecar.jsonl"
        write_jsonl_atomic(dpo_path, minimal); write_jsonl_atomic(sidecar_path, sidecars)
        verified_rows, verified_sidecars = list(read_jsonl(dpo_path)), list(read_jsonl(sidecar_path))
        if len(verified_rows) != len(verified_sidecars):
            raise RuntimeError(f"DPO/sidecar row mismatch in {split}")
        for index, (dpo_row, sidecar) in enumerate(zip(verified_rows, verified_sidecars)):
            if sidecar.get("row_index") != index or sidecar.get("minimal_dpo_row_sha256") != stable_json_sha256(dpo_row):
                raise RuntimeError(f"DPO/sidecar binding mismatch in {split}:{index}")
        manifest["splits"][split] = {
            "num_rows": len(rows),
            "dpo_sha256": hashlib.sha256(dpo_path.read_bytes()).hexdigest(),
            "sidecar_sha256": hashlib.sha256(sidecar_path.read_bytes()).hexdigest(),
        }
    train_keys = {row["pair_content_key"] for row in selected if row["split"] == "train"}
    validation_keys = {row["pair_content_key"] for row in selected if row["split"] == "validation"}
    if train_keys & validation_keys:
        raise RuntimeError("train/validation pair_content_key overlap")
    manifest["export_manifest_sha256"] = stable_json_sha256(manifest)
    write_json_atomic(output / "export_manifest_v3.json", manifest)
    return manifest
