"""Human-approved real-data golden fixtures for the ScafVPA DPO V2 pipeline.

Pending snapshots are generated from formal round0 artifacts.  Expected files
can only be replaced by the explicit approval function; verification is read
only and never regenerates the baseline it is checking.
"""

from __future__ import annotations

import hashlib
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import read_jsonl, stable_json_sha256, write_json_atomic, write_jsonl_atomic
from shared.rtmp_preference_mining.dpo_v2_evaluation import validate_execution_failure_audit_v2


APPROVAL_TOKEN = "I_HAVE_REVIEWED_SCAFVPA_V2_GOLDEN"
NON_ORTHOGONAL_ANGLE_ATOL_DEG = 1e-6
FORMAL_SIGNAL_TYPES_12 = tuple(
    sorted(
        f"{mh}-{novelty}-{q_type}"
        for mh in ("MH00", "MH11")
        for novelty in ("N00", "N11", "N10")
        for q_type in ("Q0", "Qplus")
    )
)
MATCHING_LEVELS = ("L1", "L2", "L3")
LEGAL_REPAIR_CHANNELS = (
    "R0->R0",
    "R0->R1",
    "R0->R2",
    "R1->R1",
    "R1->R2",
    "R2->R2",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _non_orthogonal_lattice_state(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Return non-orthogonal status and ``valid``/``invalid``/``missing``.

    This is deliberately a numerical PBC-coverage label, not a crystal-system
    classifier.  Pymatgen's MSON lattice schema stores the angles as the
    separate ``alpha``, ``beta`` and ``gamma`` fields.
    """

    payload = row.get("s2_structure") or {}
    lattice = payload.get("lattice") if isinstance(payload, Mapping) else None
    if not isinstance(lattice, Mapping):
        return False, "missing"
    try:
        angles = tuple(float(lattice[name]) for name in ("alpha", "beta", "gamma"))
    except (TypeError, ValueError):
        return False, "invalid"
    except KeyError:
        return False, "invalid"
    if not all(math.isfinite(value) for value in angles):
        return False, "invalid"
    return any(abs(value - 90.0) > NON_ORTHOGONAL_ANGLE_ATOL_DEG for value in angles), "valid"


def _candidate_tags(row: Mapping[str, Any]) -> set[str]:
    tags = {
        f"experiment:{row.get('experiment')}",
        f"execution:{row.get('execution_tier')}",
        f"mh:{row.get('mixed_proxy_tier')}",
        f"novelty:{row.get('novelty_tier')}",
        f"repair:{row.get('repair_tier')}",
    }
    non_orthogonal, _ = _non_orthogonal_lattice_state(row)
    if non_orthogonal:
        tags.add("geometry:non_orthogonal_lattice")
    return tags


def select_real_candidate_golden(
    records: Sequence[Mapping[str, Any]], *, maximum_records: int = 150
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic greedy multicover over real candidate output strata."""

    if maximum_records < 100:
        raise ValueError("real candidate golden maximum must be at least 100")
    ordered = sorted((dict(row) for row in records), key=lambda row: (str(row.get("experiment")), str(row["candidate_id"])))
    if len({str(row["candidate_id"]) for row in ordered}) != len(ordered):
        raise ValueError("golden input contains duplicate candidate IDs")
    for row in ordered:
        validate_execution_failure_audit_v2(row)
    available = Counter(tag for row in ordered for tag in _candidate_tags(row))
    requested: dict[str, int] = {}
    for experiment in ("origin_D7", "g2_v4_k64", "g2_v4_k512"):
        requested[f"experiment:{experiment}"] = 25
    requested["execution:E0"] = 50
    for tier in ("E1", "E2", "E3", "E4"):
        requested[f"execution:{tier}"] = 5
    for tier in ("MH0", "MH1", "MH2", "MHX"):
        requested[f"mh:{tier}"] = 1
    for tier in ("N0", "N1", "NX"):
        requested[f"novelty:{tier}"] = 1
    for tier in ("R0", "R1", "R2"):
        requested[f"repair:{tier}"] = 10
    requested["geometry:non_orthogonal_lattice"] = 10
    target = {tag: min(count, available.get(tag, 0)) for tag, count in requested.items()}
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    achieved: Counter[str] = Counter()
    while len(selected) < maximum_records:
        best = None
        best_score = 0
        for row in ordered:
            candidate_id = str(row["candidate_id"])
            if candidate_id in selected_ids:
                continue
            score = sum(1 for tag in _candidate_tags(row) if achieved[tag] < target.get(tag, 0))
            if score > best_score:
                best, best_score = row, score
        if best is None or best_score == 0:
            break
        selected.append(best)
        selected_ids.add(str(best["candidate_id"]))
        achieved.update(_candidate_tags(best))
    manifest = {
        "schema": "scafvpa_real_candidate_golden_selection_v2",
        "selection": "deterministic greedy multicover over real formal candidate metrics",
        "maximum_records": maximum_records,
        "selected_count": len(selected),
        "requested_coverage": requested,
        "available_coverage": dict(available),
        "target_coverage": target,
        "achieved_coverage": {tag: achieved[tag] for tag in sorted(target)},
        "not_present": sorted(tag for tag, count in requested.items() if available.get(tag, 0) == 0 and count > 0),
        "unmet_present": sorted(tag for tag, count in target.items() if achieved[tag] < count),
        "input_candidate_ids_sha256": stable_json_sha256([str(row["candidate_id"]) for row in ordered]),
        "geometry_coverage_semantics": "non_orthogonal_lattice_for_pbc_numeric_paths",
        "lattice_angle_source": "pymatgen_mson_lattice_alpha_beta_gamma",
        "non_orthogonal_angle_atol_deg": {
            "value": NON_ORTHOGONAL_ANGLE_ATOL_DEG,
            "unit": "degree",
            "threshold_type": "engineering_frozen_v2",
            "source": "ScafVPA golden numeric-path coverage design",
            "scope": "real candidate golden non-orthogonal lattice stratum",
        },
        "invalid_lattice_angle_record_count": sum(
            _non_orthogonal_lattice_state(row)[1] == "invalid" for row in ordered
        ),
        "missing_s2_lattice_angle_record_count": sum(
            _non_orthogonal_lattice_state(row)[1] == "missing" for row in ordered
        ),
        "execution_failure_audit": {
            "validated": True,
            "non_e0_counts": {
                tier: sum(str(row.get("execution_tier")) == tier for row in ordered)
                for tier in ("E1", "E2", "E3", "E4")
            },
            "required_fields": [
                "failure_stage",
                "failure_code",
                "execution_failure_flags",
            ],
        },
    }
    return selected, manifest


def select_real_pair_golden(edges: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select deterministic real pair outputs, including MH01 calibration audits."""

    ordered = sorted((dict(edge) for edge in edges), key=lambda edge: str(edge["pair_unique_key"]))
    if len({str(edge["pair_unique_key"]) for edge in ordered}) != len(ordered):
        raise ValueError("golden pair input contains duplicate pair_unique_key values")

    available_signals = sorted({str(edge.get("signal_type")) for edge in ordered if edge.get("signal_type")})
    available_levels = sorted({str(edge.get("level")) for edge in ordered if edge.get("level")})
    available_channels = sorted(
        {str(edge.get("repair_channel")) for edge in ordered if edge.get("repair_channel")}
    )
    duplicate_available = any(int(edge.get("duplicate_edge_count", 1)) > 1 for edge in ordered)
    target_tags = (
        {("signal", value) for value in available_signals}
        | {("level", value) for value in available_levels}
        | {("repair_channel", value) for value in available_channels}
    )
    if duplicate_available:
        target_tags.add(("duplicate_text_merge", "present"))

    def edge_tags(edge: Mapping[str, Any]) -> set[tuple[str, str]]:
        tags: set[tuple[str, str]] = set()
        for kind, field in (
            ("signal", "signal_type"),
            ("level", "level"),
            ("repair_channel", "repair_channel"),
        ):
            value = edge.get(field)
            if value:
                tags.add((kind, str(value)))
        if int(edge.get("duplicate_edge_count", 1)) > 1:
            tags.add(("duplicate_text_merge", "present"))
        return tags

    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    covered: set[tuple[str, str]] = set()
    while covered != target_tags:
        best_edge = None
        best_gain = 0
        for edge in ordered:
            pair_key = str(edge["pair_unique_key"])
            if pair_key in selected_keys:
                continue
            gain = len((edge_tags(edge) & target_tags) - covered)
            if gain > best_gain:
                best_edge = edge
                best_gain = gain
        if best_edge is None or best_gain == 0:
            break
        selected.append(best_edge)
        selected_keys.add(str(best_edge["pair_unique_key"]))
        covered.update(edge_tags(best_edge) & target_tags)

    selected_signals = sorted({str(edge.get("signal_type")) for edge in selected if edge.get("signal_type")})
    selected_levels = sorted({str(edge.get("level")) for edge in selected if edge.get("level")})
    selected_channels = sorted(
        {str(edge.get("repair_channel")) for edge in selected if edge.get("repair_channel")}
    )
    unmet_signals = sorted(set(available_signals) - set(selected_signals))
    unmet_levels = sorted(set(available_levels) - set(selected_levels))
    unmet_channels = sorted(set(available_channels) - set(selected_channels))
    if unmet_signals or unmet_levels or unmet_channels or covered != target_tags:
        raise RuntimeError(
            "real pair golden selection failed to cover present strata: "
            f"signals={unmet_signals}, levels={unmet_levels}, channels={unmet_channels}"
        )
    duplicate_selected = any(int(edge.get("duplicate_edge_count", 1)) > 1 for edge in selected)
    manifest = {
        "schema": "scafvpa_real_pair_graph_golden_selection_v2",
        "selection": "deterministic greedy set cover over real signal, level, repair-channel, and duplicate-text strata",
        "selected_count": len(selected),
        "requested_signal_types": list(FORMAL_SIGNAL_TYPES_12),
        "available_signal_types": available_signals,
        "selected_signal_types": selected_signals,
        "not_present_signal_types": sorted(set(FORMAL_SIGNAL_TYPES_12) - set(available_signals)),
        "unmet_present_signal_types": unmet_signals,
        "requested_levels": list(MATCHING_LEVELS),
        "available_levels": available_levels,
        "selected_levels": selected_levels,
        "not_present_levels": sorted(set(MATCHING_LEVELS) - set(available_levels)),
        "unmet_present_levels": unmet_levels,
        "requested_repair_channels": list(LEGAL_REPAIR_CHANNELS),
        "available_repair_channels": available_channels,
        "selected_repair_channels": selected_channels,
        "not_present_repair_channels": sorted(set(LEGAL_REPAIR_CHANNELS) - set(available_channels)),
        "unmet_present_repair_channels": unmet_channels,
        "duplicate_text_merge_available": duplicate_available,
        "duplicate_text_merge_selected": duplicate_selected,
        # Backward-compatible aliases used by the existing human-review tools.
        "signal_types": selected_signals,
        "levels": selected_levels,
        "duplicate_text_merge_present": duplicate_selected,
        "mh01_signal_types": sorted(
            {str(edge.get("signal_type")) for edge in selected if str(edge.get("signal_type", "")).startswith("MH01-")}
        ),
        "mh01_calibration_contract_sha256": sorted(
            {
                str(edge.get("mh01_calibration_contract_sha256"))
                for edge in selected
                if str(edge.get("signal_type", "")).startswith("MH01-")
            }
        ),
        "mh01_missing_required_audit_fields": [
            str(edge.get("pair_unique_key"))
            for edge in selected
            if str(edge.get("signal_type", "")).startswith("MH01-")
            and any(
                edge.get(field) is None
                for field in (
                    "mh01_calibration_contract_sha256",
                    "mh01_buffer_b_eV_per_atom",
                    "mh01_chosen_interval_upper",
                    "mh01_rejected_interval_lower",
                    "mh01_min_required_gap",
                )
            )
        ],
        "input_pair_keys_sha256": stable_json_sha256([str(edge["pair_unique_key"]) for edge in ordered]),
    }
    return selected, manifest


def build_pending_golden_v2(
    *, candidate_paths: Sequence[Path], pair_paths: Sequence[Path], output_dir: Path
) -> dict[str, Any]:
    candidates = [row for path in candidate_paths for row in read_jsonl(path)]
    pairs = [row for path in pair_paths for row in read_jsonl(path)]
    selected_candidates, candidate_manifest = select_real_candidate_golden(candidates)
    selected_pairs, pair_manifest = select_real_pair_golden(pairs)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_pending = output_dir / "golden_candidates.pending.jsonl"
    pair_pending = output_dir / "golden_pair_graph.pending.jsonl"
    write_jsonl_atomic(candidate_pending, selected_candidates)
    write_jsonl_atomic(pair_pending, selected_pairs)
    manifest = {
        "schema": "scafvpa_golden_pending_manifest_v2",
        "real_data_only": True,
        "candidate": {**candidate_manifest, "sha256": _file_sha256(candidate_pending)},
        "pair_graph": {**pair_manifest, "sha256": _file_sha256(pair_pending)},
        "expected_outputs_modified": False,
    }
    write_json_atomic(output_dir / "golden.pending.manifest.json", manifest)
    return manifest


def approve_pending_golden_v2(*, output_dir: Path, review_token: str) -> dict[str, Any]:
    if review_token != APPROVAL_TOKEN:
        raise PermissionError("explicit human golden review token is required")
    pending_manifest = output_dir / "golden.pending.manifest.json"
    candidate_pending = output_dir / "golden_candidates.pending.jsonl"
    pair_pending = output_dir / "golden_pair_graph.pending.jsonl"
    for path in (pending_manifest, candidate_pending, pair_pending):
        if not path.is_file():
            raise FileNotFoundError(path)
    candidate_expected = output_dir / "golden_candidates.expected.jsonl"
    pair_expected = output_dir / "golden_pair_graph.expected.jsonl"
    shutil.copy2(candidate_pending, candidate_expected)
    shutil.copy2(pair_pending, pair_expected)
    manifest = {
        "schema": "scafvpa_golden_approved_manifest_v2",
        "approval_is_explicit": True,
        "candidate_expected_sha256": _file_sha256(candidate_expected),
        "pair_expected_sha256": _file_sha256(pair_expected),
        "pending_manifest_sha256": _file_sha256(pending_manifest),
    }
    write_json_atomic(output_dir / "golden.approved.manifest.json", manifest)
    return manifest


def verify_golden_v2(*, output_dir: Path) -> dict[str, Any]:
    approved = output_dir / "golden.approved.manifest.json"
    candidate_pending = output_dir / "golden_candidates.pending.jsonl"
    candidate_expected = output_dir / "golden_candidates.expected.jsonl"
    pair_pending = output_dir / "golden_pair_graph.pending.jsonl"
    pair_expected = output_dir / "golden_pair_graph.expected.jsonl"
    for path in (approved, candidate_pending, candidate_expected, pair_pending, pair_expected):
        if not path.is_file():
            raise FileNotFoundError(path)
    checks = {
        "candidate_match": _file_sha256(candidate_pending) == _file_sha256(candidate_expected),
        "pair_graph_match": _file_sha256(pair_pending) == _file_sha256(pair_expected),
    }
    if not all(checks.values()):
        raise RuntimeError(f"real golden verification failed: {checks}")
    return {"schema": "scafvpa_golden_verification_v2", **checks, "passed": True}
