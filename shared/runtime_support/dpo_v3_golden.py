"""Human-approved immutable real-data golden workflow for RTMP_V3."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import read_json, read_jsonl, sha256_file, stable_json_sha256, write_json_atomic, write_jsonl_atomic


GOLDEN_APPROVAL_TOKEN = "APPROVE_SCAF_V3_GOLDEN"
GOLDEN_SELECTION_CONTRACT_V3 = {
    "schema": "scafvpa_golden_selection_contract_v3_r1",
    "candidate_limit": 150,
    "pair_limit": 200,
    "candidate_selection": "per-experiment stratum-first, then deterministic within-experiment fill",
    "candidate_experiment_allocation": "equal quota with deterministic remainder redistribution",
    "pair_selection": "signal_type/level/repair_channel stratum-first, then pair_unique_key fill",
    "real_data_only": True,
}
GOLDEN_SELECTION_CONTRACT_V3_SHA256 = stable_json_sha256(GOLDEN_SELECTION_CONTRACT_V3)


def jsonl_artifact_snapshot_v3(
    path: Path, *, role: str, expected_experiment: str | None = None,
) -> dict[str, Any]:
    """Hash one complete JSONL artifact without binding its runtime path."""

    if not path.is_file():
        raise FileNotFoundError(path)
    rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f"V3 {role} artifact is empty: {path}")
    experiments = {str(row.get("experiment")) for row in rows}
    if len(experiments) != 1 or "None" in experiments:
        raise ValueError(f"V3 {role} artifact must contain one experiment: {experiments}")
    experiment = next(iter(experiments))
    if expected_experiment is not None and experiment != expected_experiment:
        raise ValueError(
            f"V3 {role} experiment mismatch: expected={expected_experiment}, observed={experiment}"
        )
    return {
        "schema": "scafvpa_complete_jsonl_artifact_v3",
        "role": role,
        "experiment": experiment,
        "byte_count": path.stat().st_size,
        "row_count": len(rows),
        "sha256": sha256_file(path),
    }


def verify_complete_input_artifacts_v3(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed if any full Golden input differs from the approved bytes."""

    runtime = manifest.get("runtime_source_paths")
    snapshots = manifest.get("complete_input_artifacts")
    if not isinstance(runtime, Mapping) or not isinstance(snapshots, Mapping):
        raise RuntimeError("V3 golden lacks complete input artifact bindings")
    checks: dict[str, bool] = {}
    for role, runtime_key in (("candidate_metrics", "candidates"), ("selected_edges", "pairs")):
        paths = [Path(value) for value in runtime.get(runtime_key, [])]
        expected = list(snapshots.get(role, []))
        if len(paths) != len(expected) or not paths:
            raise RuntimeError(f"V3 golden complete input artifact count mismatch: {role}")
        for index, (path, record) in enumerate(zip(paths, expected)):
            observed = jsonl_artifact_snapshot_v3(
                path, role=role, expected_experiment=str(record.get("experiment")),
            )
            name = f"{role}:{record.get('experiment')}:{index}"
            checks[name] = observed == record
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"V3 golden complete input artifact mismatch: {failed}")
    return {"schema": "scafvpa_complete_input_verification_v3", "checks": checks, "passed": True}


def _pending_scientific_hash(manifest: Mapping[str, Any]) -> str:
    return stable_json_sha256({
        key: value for key, value in manifest.items()
        if key not in {"runtime_source_paths", "pending_manifest_sha256"}
    })


def _select_candidates_within_experiment(
    rows: Sequence[Mapping[str, Any]], limit: int,
) -> list[dict[str, Any]]:
    """Select real rows with deterministic scientific-stratum coverage."""

    if limit <= 0:
        return []
    ordered = sorted((dict(row) for row in rows), key=lambda row: str(row.get("candidate_id")))
    strata: dict[str, list[dict[str, Any]]] = {}
    for row in ordered:
        tags = {
            "experiment:" + str(row.get("experiment")),
            "execution:" + str(row.get("execution_tier")),
            "mh:" + str(row.get("mixed_proxy_tier")),
            "novelty:" + str(row.get("novelty_tier")),
            "repair:" + str(row.get("repair_tier")),
            "core:" + str(bool(row.get("core_candidate_eligible"))),
        }
        for tag in tags:
            strata.setdefault(tag, []).append(row)
    selected: dict[str, dict[str, Any]] = {}
    for tag in sorted(strata):
        row = strata[tag][0]
        if len(selected) < limit:
            selected[str(row["candidate_id"])] = row
    for row in ordered:
        if len(selected) >= limit:
            break
        selected.setdefault(str(row["candidate_id"]), row)
    return [selected[key] for key in sorted(selected)]


def _select_candidates(rows: Sequence[Mapping[str, Any]], limit: int = 150) -> list[dict[str, Any]]:
    """Build a real-data fixture without letting file order erase a group.

    The previous global lexicographic fill selected 148/150 candidates from a
    single experiment.  Allocate the capacity across experiments first, run
    the same stratum-first rule inside each group, and redistribute only quota
    that an undersized group cannot use.
    """

    if limit <= 0:
        return []
    by_experiment: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_experiment[str(row.get("experiment"))].append(row)
    experiments = sorted(by_experiment)
    if not experiments:
        return []
    base, remainder = divmod(limit, len(experiments))
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for index, experiment in enumerate(experiments):
        quota = base + int(index < remainder)
        for row in _select_candidates_within_experiment(by_experiment[experiment], quota):
            selected[(experiment, str(row["candidate_id"]))] = row

    # An experiment can contain fewer rows than its quota.  Fill only from
    # unused real rows, round-robin by experiment, so no synthetic record or
    # input-file ordering can determine the redistribution.
    remaining = {
        experiment: [
            dict(row) for row in sorted(by_experiment[experiment], key=lambda item: str(item.get("candidate_id")))
            if (experiment, str(row["candidate_id"])) not in selected
        ]
        for experiment in experiments
    }
    cursors = Counter()
    while len(selected) < min(limit, len(rows)):
        added = False
        for experiment in experiments:
            cursor = cursors[experiment]
            if cursor >= len(remaining[experiment]):
                continue
            row = remaining[experiment][cursor]
            cursors[experiment] += 1
            selected[(experiment, str(row["candidate_id"]))] = row
            added = True
            if len(selected) >= min(limit, len(rows)):
                break
        if not added:
            break
    return [selected[key] for key in sorted(selected)]


def _select_pairs(rows: Sequence[Mapping[str, Any]], limit: int = 200) -> list[dict[str, Any]]:
    ordered = sorted((dict(row) for row in rows), key=lambda row: str(row.get("pair_unique_key")))
    selected: dict[str, dict[str, Any]] = {}
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in ordered:
        key = (str(row.get("signal_type")), str(row.get("level")), str(row.get("repair_channel")))
        strata.setdefault(key, []).append(row)
    for key in sorted(strata):
        row = strata[key][0]
        selected[str(row["pair_unique_key"])] = row
    duplicate = next((row for row in ordered if int(row.get("duplicate_edge_count", 1)) > 1), None)
    if duplicate is not None:
        selected[str(duplicate["pair_unique_key"])] = duplicate
    for row in ordered:
        if len(selected) >= limit:
            break
        selected.setdefault(str(row["pair_unique_key"]), row)
    return [selected[key] for key in sorted(selected)]


def build_golden_pending_v3(
    *, candidate_paths: Sequence[Path], pair_paths: Sequence[Path], output_dir: Path,
    source_contract_sha256: str, processing_contract_sha256: str, recall_contract_sha256: str,
    implementation_sha256: str,
) -> dict[str, Any]:
    immutable_sentinels = (
        output_dir / "golden.approved.manifest.json",
        output_dir / "golden_candidates.expected.jsonl",
        output_dir / "golden_pair_graph.expected.jsonl",
    )
    existing_immutable = [path.name for path in immutable_sentinels if path.exists()]
    if existing_immutable:
        raise RuntimeError(
            "V3 golden directory is immutable after approval begins; create a new versioned directory "
            f"instead of rebuilding pending in {output_dir}: {existing_immutable}"
        )
    candidate_artifacts = [
        jsonl_artifact_snapshot_v3(path, role="candidate_metrics") for path in candidate_paths
    ]
    pair_artifacts = [
        jsonl_artifact_snapshot_v3(path, role="selected_edges") for path in pair_paths
    ]
    candidates = [row for path in candidate_paths for row in read_jsonl(path)]
    pairs = [row for path in pair_paths for row in read_jsonl(path)]
    candidate_artifacts_after = [
        jsonl_artifact_snapshot_v3(path, role="candidate_metrics") for path in candidate_paths
    ]
    pair_artifacts_after = [
        jsonl_artifact_snapshot_v3(path, role="selected_edges") for path in pair_paths
    ]
    if candidate_artifacts_after != candidate_artifacts or pair_artifacts_after != pair_artifacts:
        raise RuntimeError("V3 golden input changed while pending fixture was being built")
    if not candidates or not pairs:
        raise ValueError("V3 golden requires non-empty real candidate and pair inputs")
    if {row["experiment"] for row in candidate_artifacts} != {row["experiment"] for row in pair_artifacts}:
        raise ValueError("V3 golden candidate/pair experiment sets differ")
    selected_candidates, selected_pairs = _select_candidates(candidates), _select_pairs(pairs)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_pending = output_dir / "golden_candidates.pending.jsonl"
    pair_pending = output_dir / "golden_pair_graph.pending.jsonl"
    write_jsonl_atomic(candidate_pending, selected_candidates)
    write_jsonl_atomic(pair_pending, selected_pairs)
    proposed_diff_path = output_dir / "proposed_expected_diff.json"
    proposed_diff = {
        "schema": "scafvpa_golden_proposed_expected_diff_v3",
        "action": "create_new_immutable_v3_expected",
        "candidate_count": len(selected_candidates),
        "pair_count": len(selected_pairs),
        "candidate_pending_sha256": sha256_file(candidate_pending),
        "pair_pending_sha256": sha256_file(pair_pending),
        "requires_human_review": True,
        "expected_files_modified_by_this_command": False,
    }
    write_json_atomic(proposed_diff_path, proposed_diff)
    manifest = {
        "schema": "scafvpa_golden_pending_manifest_v3", "real_data_only": True,
        "golden_directory_name": output_dir.name,
        "candidate_count": len(selected_candidates), "pair_count": len(selected_pairs),
        "candidate_sha256": sha256_file(candidate_pending), "pair_sha256": sha256_file(pair_pending),
        "source_contract_sha256": source_contract_sha256,
        "processing_contract_sha256": processing_contract_sha256,
        "recall_contract_sha256": recall_contract_sha256,
        "implementation_sha256": implementation_sha256,
        "golden_selection_contract_sha256": GOLDEN_SELECTION_CONTRACT_V3_SHA256,
        "complete_input_artifacts": {
            "candidate_metrics": sorted(candidate_artifacts, key=lambda row: row["experiment"]),
            "selected_edges": sorted(pair_artifacts, key=lambda row: row["experiment"]),
        },
        "candidate_counts_by_experiment": dict(sorted(Counter(
            str(row.get("experiment")) for row in selected_candidates
        ).items())),
        "pair_counts_by_experiment": dict(sorted(Counter(
            str(row.get("experiment")) for row in selected_pairs
        ).items())),
        "expected_outputs_modified": False,
        "proposed_expected_diff_sha256": sha256_file(proposed_diff_path),
        # Paths are runtime locators used for read-only regression replay.
        # They are deliberately excluded from pending_manifest_sha256 so a
        # temporary/absolute path never becomes scientific content.
        "runtime_source_paths": {
            "candidates": [str(path) for _, path in sorted(zip(
                (row["experiment"] for row in candidate_artifacts), candidate_paths
            ))],
            "pairs": [str(path) for _, path in sorted(zip(
                (row["experiment"] for row in pair_artifacts), pair_paths
            ))],
        },
    }
    manifest["pending_manifest_sha256"] = _pending_scientific_hash(manifest)
    write_json_atomic(output_dir / "golden.pending.manifest.json", manifest)
    return manifest


def approve_golden_v3(*, output_dir: Path, review_token: str) -> dict[str, Any]:
    if review_token != GOLDEN_APPROVAL_TOKEN:
        raise PermissionError("explicit V3 golden review token is required")
    approved_manifest_path = output_dir / "golden.approved.manifest.json"
    if approved_manifest_path.exists():
        raise RuntimeError(
            "V3 golden directory is already approved; use verify-golden-v3 or "
            "approve-and-verify-golden-v3 for read-only verification"
        )
    pending_manifest_path = output_dir / "golden.pending.manifest.json"
    candidate_pending = output_dir / "golden_candidates.pending.jsonl"
    pair_pending = output_dir / "golden_pair_graph.pending.jsonl"
    proposed_diff_path = output_dir / "proposed_expected_diff.json"
    for path in (pending_manifest_path, candidate_pending, pair_pending, proposed_diff_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    pending_manifest = read_json(pending_manifest_path)
    if pending_manifest.get("pending_manifest_sha256") != _pending_scientific_hash(pending_manifest):
        raise RuntimeError("V3 golden pending scientific hash mismatch")
    if sha256_file(proposed_diff_path) != pending_manifest.get("proposed_expected_diff_sha256"):
        raise RuntimeError("V3 golden proposed diff changed after pending build")
    if pending_manifest.get("golden_selection_contract_sha256") != GOLDEN_SELECTION_CONTRACT_V3_SHA256:
        raise RuntimeError("V3 golden selection contract mismatch")
    if not isinstance(pending_manifest.get("implementation_sha256"), str) or not pending_manifest["implementation_sha256"]:
        raise RuntimeError("V3 golden pending manifest lacks implementation binding")
    if pending_manifest.get("golden_directory_name") != output_dir.name:
        raise RuntimeError("V3 golden pending manifest directory binding mismatch")
    verify_complete_input_artifacts_v3(pending_manifest)
    if sha256_file(candidate_pending) != pending_manifest.get("candidate_sha256"):
        raise RuntimeError("V3 golden candidate pending file changed after pending build")
    if sha256_file(pair_pending) != pending_manifest.get("pair_sha256"):
        raise RuntimeError("V3 golden pair pending file changed after pending build")
    candidate_rows, pair_rows = list(read_jsonl(candidate_pending)), list(read_jsonl(pair_pending))
    if len(candidate_rows) != pending_manifest.get("candidate_count"):
        raise RuntimeError("V3 golden candidate pending row count changed after pending build")
    if len(pair_rows) != pending_manifest.get("pair_count"):
        raise RuntimeError("V3 golden pair pending row count changed after pending build")
    candidate_expected = output_dir / "golden_candidates.expected.jsonl"
    pair_expected = output_dir / "golden_pair_graph.expected.jsonl"
    # Recover safely if a process stopped after writing one immutable expected
    # file but before writing the approved completion manifest.  Existing bytes
    # are accepted only when they exactly equal the reviewed pending artifact;
    # they are never overwritten.
    for expected, pending_hash, rows in (
        (candidate_expected, pending_manifest["candidate_sha256"], candidate_rows),
        (pair_expected, pending_manifest["pair_sha256"], pair_rows),
    ):
        if expected.exists():
            if sha256_file(expected) != pending_hash:
                raise FileExistsError(
                    "V3 golden expected is immutable and differs from reviewed pending; "
                    "use a new versioned directory"
                )
        else:
            write_jsonl_atomic(expected, rows)
    approved = {
        "schema": "scafvpa_golden_approved_manifest_v3", "approval_is_explicit": True,
        "golden_directory_name": pending_manifest["golden_directory_name"],
        "pending_manifest_sha256": pending_manifest["pending_manifest_sha256"],
        "candidate_expected_sha256": sha256_file(candidate_expected),
        "pair_expected_sha256": sha256_file(pair_expected),
        "source_contract_sha256": pending_manifest["source_contract_sha256"],
        "processing_contract_sha256": pending_manifest["processing_contract_sha256"],
        "recall_contract_sha256": pending_manifest["recall_contract_sha256"],
        "implementation_sha256": pending_manifest["implementation_sha256"],
        "golden_selection_contract_sha256": pending_manifest["golden_selection_contract_sha256"],
        "proposed_expected_diff_sha256": pending_manifest["proposed_expected_diff_sha256"],
    }
    approved["golden_approved_manifest_sha256"] = stable_json_sha256(approved)
    write_json_atomic(output_dir / "golden.approved.manifest.json", approved)
    return approved


def verify_golden_v3(*, output_dir: Path) -> dict[str, Any]:
    approved_path = output_dir / "golden.approved.manifest.json"
    pending_path = output_dir / "golden.pending.manifest.json"
    for path in (approved_path, pending_path):
        if not path.is_file(): raise FileNotFoundError(path)
    approved, pending = read_json(approved_path), read_json(pending_path)
    observed_pending_hash = _pending_scientific_hash(pending)
    runtime_sources = pending.get("runtime_source_paths")
    if not isinstance(runtime_sources, Mapping):
        raise RuntimeError("V3 golden pending manifest lacks runtime replay sources")
    candidate_paths = [Path(path) for path in runtime_sources.get("candidates", [])]
    pair_paths = [Path(path) for path in runtime_sources.get("pairs", [])]
    if not candidate_paths or not pair_paths or any(not path.is_file() for path in (*candidate_paths, *pair_paths)):
        raise RuntimeError("V3 golden replay source is missing")
    complete_inputs = verify_complete_input_artifacts_v3(pending)
    current_candidates = _select_candidates([row for path in candidate_paths for row in read_jsonl(path)])
    current_pairs = _select_pairs([row for path in pair_paths for row in read_jsonl(path)])
    expected_candidates = list(read_jsonl(output_dir / "golden_candidates.expected.jsonl"))
    expected_pairs = list(read_jsonl(output_dir / "golden_pair_graph.expected.jsonl"))
    checks = {
        "approved_manifest_integrity": approved.get("golden_approved_manifest_sha256") == stable_json_sha256({
            key: value for key, value in approved.items() if key != "golden_approved_manifest_sha256"
        }),
        "pending_manifest_bound": (
            approved["pending_manifest_sha256"]
            == pending["pending_manifest_sha256"]
            == observed_pending_hash
        ),
        "selection_contract_bound": (
            approved.get("golden_selection_contract_sha256")
            == pending.get("golden_selection_contract_sha256")
            == GOLDEN_SELECTION_CONTRACT_V3_SHA256
        ),
        "implementation_bound": approved.get("implementation_sha256") == pending.get("implementation_sha256"),
        "directory_bound": (
            approved.get("golden_directory_name")
            == pending.get("golden_directory_name")
            == output_dir.name
        ),
        "complete_inputs_bound": bool(complete_inputs.get("passed")),
        "candidate_pending_matches_expected": sha256_file(output_dir / "golden_candidates.pending.jsonl") == sha256_file(output_dir / "golden_candidates.expected.jsonl") == approved["candidate_expected_sha256"],
        "pair_pending_matches_expected": sha256_file(output_dir / "golden_pair_graph.pending.jsonl") == sha256_file(output_dir / "golden_pair_graph.expected.jsonl") == approved["pair_expected_sha256"],
        "proposed_diff_bound": sha256_file(output_dir / "proposed_expected_diff.json") == approved["proposed_expected_diff_sha256"],
        "current_candidate_outputs_match_expected": stable_json_sha256(current_candidates) == stable_json_sha256(expected_candidates),
        "current_pair_outputs_match_expected": stable_json_sha256(current_pairs) == stable_json_sha256(expected_pairs),
    }
    if not all(checks.values()): raise RuntimeError(f"V3 golden verification failed: {checks}")
    return {"schema": "scafvpa_golden_verification_v3", **checks, "passed": True}


def approve_and_verify_golden_v3(*, output_dir: Path, review_token: str) -> dict[str, Any]:
    """Approve and verify in one process so background jobs cannot race.

    A safe repeat never writes immutable expected files again: it validates the
    explicit token and performs the same read-only verification.
    """

    if review_token != GOLDEN_APPROVAL_TOKEN:
        raise PermissionError("explicit V3 golden review token is required")
    approved_path = output_dir / "golden.approved.manifest.json"
    if approved_path.is_file():
        status = "already_approved"
        approved = read_json(approved_path)
    else:
        status = "created"
        approved = approve_golden_v3(output_dir=output_dir, review_token=review_token)
    verification = verify_golden_v3(output_dir=output_dir)
    return {
        "schema": "scafvpa_golden_approval_and_verification_v3",
        "approval_status": status,
        "approved_manifest_sha256": approved["golden_approved_manifest_sha256"],
        "verification": verification,
    }


def verify_complete_formal_pair_replay_v3(
    *, output_dir: Path, experiment: str, pair_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Require formal selection to equal the complete reviewed dry-run output.

    The compact Golden graph is a regression fixture. Manual review, nuisance
    audit and recall approval apply to the complete dry-run selected-edge file,
    so formal export must reproduce that entire file.
    """

    pending = read_json(output_dir / "golden.pending.manifest.json")
    verify_complete_input_artifacts_v3(pending)
    runtime = pending.get("runtime_source_paths")
    snapshots = pending.get("complete_input_artifacts")
    if not isinstance(runtime, Mapping) or not isinstance(snapshots, Mapping):
        raise RuntimeError("V3 complete formal pair replay lacks approved input bindings")
    paths = [Path(value) for value in runtime.get("pairs", [])]
    records = list(snapshots.get("selected_edges", []))
    matches = [
        path for path, record in zip(paths, records)
        if str(record.get("experiment")) == experiment
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "V3 complete formal pair replay requires exactly one approved selected-edge "
            f"artifact for experiment={experiment}; observed={len(matches)}"
        )

    def index_rows(rows: Sequence[Mapping[str, Any]], label: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for source in rows:
            row = dict(source)
            if row.get("experiment") != experiment:
                raise RuntimeError(f"V3 complete formal pair replay {label} experiment scope mismatch")
            identity = row.get("pair_unique_key")
            if not isinstance(identity, str) or not identity:
                raise RuntimeError(f"V3 complete formal pair replay {label} lacks pair_unique_key")
            if identity in indexed:
                raise RuntimeError(f"V3 complete formal pair replay duplicate pair_unique_key: {identity}")
            indexed[identity] = row
        return indexed

    expected_map = index_rows(list(read_jsonl(matches[0])), "approved dry-run")
    current_map = index_rows(pair_rows, "formal output")
    expected_ids, current_ids = set(expected_map), set(current_map)
    changed_examples: list[dict[str, Any]] = []
    for identity in sorted(expected_ids & current_ids):
        expected, current = expected_map[identity], current_map[identity]
        if stable_json_sha256(expected) == stable_json_sha256(current):
            continue
        changed_fields = sorted(
            key for key in set(expected) | set(current) if expected.get(key) != current.get(key)
        )
        changed_examples.append({
            "pair_unique_key": identity,
            "changed_fields": changed_fields[:20],
            "changed_field_count": len(changed_fields),
        })
        if len(changed_examples) >= 5:
            break
    checks = {
        "complete_pair_ids_match": expected_ids == current_ids,
        "complete_pair_rows_match": expected_ids == current_ids and not changed_examples,
        "missing_formal_pair_ids": sorted(expected_ids - current_ids)[:10],
        "unexpected_formal_pair_ids": sorted(current_ids - expected_ids)[:10],
        "changed_pair_examples": changed_examples,
    }
    if not checks["complete_pair_ids_match"] or not checks["complete_pair_rows_match"]:
        raise RuntimeError(f"V3 complete formal pair replay drifted from approved dry-run: {checks}")
    return {
        "schema": "scafvpa_complete_formal_pair_replay_v3",
        "experiment": experiment,
        "approved_pair_count": len(expected_map),
        "formal_pair_count": len(current_map),
        **checks,
        "passed": True,
    }


def verify_golden_outputs_v3(
    *, output_dir: Path, experiment: str,
    candidate_rows: Sequence[Mapping[str, Any]], pair_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay this formal group's fixed subset of the three-group golden.

    The approved fixture is deliberately built across all experiments, while a
    formal preference job runs one experiment.  Golden rows are therefore
    matched by their immutable identities; extra formal rows are valid output,
    not regression drift.
    """

    expected_candidates = [
        row for row in read_jsonl(output_dir / "golden_candidates.expected.jsonl")
        if row.get("experiment") == experiment
    ]
    expected_pairs = [
        row for row in read_jsonl(output_dir / "golden_pair_graph.expected.jsonl")
        if row.get("experiment") == experiment
    ]
    if not expected_candidates or not expected_pairs:
        raise RuntimeError(f"V3 formal golden has no approved rows for experiment={experiment}")

    def unique_rows(
        rows: Sequence[Mapping[str, Any]], *, key: str, label: str,
    ) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for source in rows:
            row = dict(source)
            identity = row.get(key)
            if not isinstance(identity, str) or not identity:
                raise RuntimeError(f"V3 formal golden {label} lacks {key}")
            if identity in indexed:
                raise RuntimeError(f"V3 formal golden duplicate {key}: {identity}")
            indexed[identity] = row
        return indexed

    candidate_scope = {row.get("experiment") for row in candidate_rows}
    pair_scope = {row.get("experiment") for row in pair_rows}
    if candidate_scope != {experiment} or pair_scope != {experiment}:
        raise RuntimeError(
            "V3 formal golden experiment scope mismatch: "
            f"expected={experiment}, candidates={sorted(map(str, candidate_scope))}, "
            f"pairs={sorted(map(str, pair_scope))}"
        )

    current_candidate_map = unique_rows(candidate_rows, key="candidate_id", label="candidate row")
    current_pair_map = unique_rows(pair_rows, key="pair_unique_key", label="pair row")
    expected_candidate_map = unique_rows(expected_candidates, key="candidate_id", label="expected candidate row")
    expected_pair_map = unique_rows(expected_pairs, key="pair_unique_key", label="expected pair row")

    candidate_ids_present = expected_candidate_map.keys() <= current_candidate_map.keys()
    pair_ids_present = expected_pair_map.keys() <= current_pair_map.keys()
    candidate_rows_match = candidate_ids_present and all(
        stable_json_sha256(expected) == stable_json_sha256(current_candidate_map[identity])
        for identity, expected in expected_candidate_map.items()
    )
    pair_rows_match = pair_ids_present and all(
        stable_json_sha256(expected) == stable_json_sha256(current_pair_map[identity])
        for identity, expected in expected_pair_map.items()
    )
    mismatch_examples: list[dict[str, Any]] = []
    for identity in sorted(expected_pair_map.keys() & current_pair_map.keys()):
        expected, current = expected_pair_map[identity], current_pair_map[identity]
        if stable_json_sha256(expected) == stable_json_sha256(current):
            continue
        changed_fields = sorted(
            key for key in set(expected) | set(current) if expected.get(key) != current.get(key)
        )
        mismatch_examples.append({
            "pair_unique_key": identity,
            "changed_fields": changed_fields[:20],
            "changed_field_count": len(changed_fields),
        })
        if len(mismatch_examples) >= 5:
            break
    checks = {
        "formal_candidate_ids_present": candidate_ids_present,
        "formal_pair_ids_present": pair_ids_present,
        "formal_candidate_outputs_match_expected": candidate_rows_match,
        "formal_pair_outputs_match_expected": pair_rows_match,
        "pair_mismatch_examples": mismatch_examples,
    }
    if not all(value for key, value in checks.items() if key != "pair_mismatch_examples"):
        raise RuntimeError(f"V3 formal outputs drifted from approved golden: {checks}")
    return {
        "schema": "scafvpa_formal_golden_output_verification_v3",
        "experiment": experiment,
        "expected_candidate_count": len(expected_candidate_map),
        "expected_pair_count": len(expected_pair_map),
        "formal_candidate_count": len(current_candidate_map),
        "formal_pair_count": len(current_pair_map),
        **checks,
        "passed": True,
    }
