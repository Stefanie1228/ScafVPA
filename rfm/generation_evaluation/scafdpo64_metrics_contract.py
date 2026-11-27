"""Fail-closed metric assets for the independent 64-bin Flow-DPO run.

No SHA in this module is copied from the old 32-bin experiment.  The first
server preflight derives fingerprints from the explicitly approved 64-bin
paths and freezes them below the new run root; resumes must match byte for
byte.  Reporting contracts and Flow preference contracts remain separate.
"""

from __future__ import annotations

import hashlib
import csv
import json
import math
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional

import rfm.llm_sampling.scafdpo64_flowllm_common as common


MP20_STANDARDIZED_TRAIN = common.MP20_STANDARDIZED_TRAIN
HULL = common.MP_HULL
FLOW_MP20_TEST = common.MP20_COV_TEST_FLOWLLM


def metric_assets_root() -> Path:
    return common.DEFAULT_RUN_ROOT / "metric_assets"


def metric_context_path() -> Path:
    return metric_assets_root() / "scafdpo64_metric_context.json"


def mp20_index_path() -> Path:
    return metric_assets_root() / "mp20_structure_index.sqlite"


def mp20_index_manifest_path() -> Path:
    return metric_assets_root() / "mp20_structure_index.manifest.json"


def hull_lock_path() -> Path:
    return metric_assets_root() / "hull_lock.approved.json"


def _stable_json_dumps(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _stable_json_sha256(value: Any) -> str:
    return hashlib.sha256(_stable_json_dumps(value).encode("utf-8")).hexdigest()


def _validate_live_metric_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Validate named scientific invariants and record runtime provenance."""

    if not isinstance(contract, Mapping):
        raise RuntimeError("metric_contract_v2 must return a mapping")
    packages = contract.get("packages")
    if not isinstance(packages, Mapping):
        raise RuntimeError("metric_contract_v2 is missing its packages mapping")
    observed_packages = {
        name: packages.get(name) for name in ("numpy", "scipy", "pymatgen")
    }
    if any(not value for value in observed_packages.values()):
        raise RuntimeError(f"metric runtime package provenance is incomplete: {observed_packages}")
    expected_fields = {
        "schema": "scafvpa_metric_contract_v2",
        "normalization_clip": 2.0,
        "weights": {"dX": 0.5, "dG": 0.5},
    }
    for key, expected in expected_fields.items():
        if contract.get(key) != expected:
            raise RuntimeError(
                f"metric_contract_v2 {key} mismatch: {contract.get(key)!r} != {expected!r}"
            )
    translation = contract.get("translation", {})
    if translation.get("objective") != "mean_squared_fixed_index_pbc_displacement":
        raise RuntimeError("metric_contract_v2 changed the fixed-index PBC objective")
    semantics = {key: value for key, value in contract.items() if key != "packages"}
    semantics_sha = _stable_json_sha256(semantics)
    full_sha = _stable_json_sha256(contract)
    return {
        "scientific_semantics_sha256": semantics_sha,
        "runtime_packages": observed_packages,
        "full_contract_sha256": full_sha,
    }


def _file_fingerprint(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path.resolve()),
        "bytes": int(path.stat().st_size),
        "sha256": common.sha256_file(path),
    }


def _require_sha256(path: Path, expected: str, *, label: str) -> dict[str, Any]:
    observed = _file_fingerprint(path)
    if observed["sha256"] != expected:
        raise RuntimeError(
            f"{label} SHA256 mismatch: {observed['sha256']} != {expected}; path={path}"
        )
    return observed


def _implementation_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def scan_standardized_mp20(path: Path) -> dict[str, Any]:
    """Stream the confirmed MP20 train JSONL and derive its VPA support."""

    count = 0
    minimum = math.inf
    maximum = -math.inf
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid MP20 JSON at line {line_number}") from exc
            structure = row.get("model_cell") or row.get("structure")
            if not isinstance(structure, Mapping):
                raise ValueError(f"MP20 line {line_number} has no model_cell structure")
            formula = structure.get("formula_reduced") or row.get("formula_reduced")
            if not isinstance(formula, str) or not formula.strip():
                raise ValueError(f"MP20 line {line_number} has no reduced formula")
            value = structure.get("volume_per_atom")
            if not isinstance(value, (int, float)):
                raise ValueError(f"MP20 line {line_number} has no numeric volume_per_atom")
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"MP20 line {line_number} has invalid volume_per_atom")
            count += 1
            minimum = min(minimum, value)
            maximum = max(maximum, value)
    if count == 0:
        raise RuntimeError("MP20 standardized train is empty")
    return {"rows": count, "vpa_min": minimum, "vpa_max": maximum}


def mp20_scientific_digest(path: Path) -> dict[str, Any]:
    """Hash ordered material IDs, formulas, and normalized structure payloads."""

    material_ids = hashlib.sha256()
    formulas = hashlib.sha256()
    structures = hashlib.sha256()
    rows = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            structure = row.get("model_cell") or row.get("structure")
            if not isinstance(structure, Mapping):
                raise RuntimeError(f"MP20 line {line_number} has no structure mapping")
            material_id = row.get("material_id", row.get("mp_id", row.get("id")))
            formula = structure.get("formula_reduced") or row.get("formula_reduced")
            material_ids.update(f"{material_id}\n".encode("utf-8"))
            formulas.update(f"{formula}\n".encode("utf-8"))
            structures.update(_stable_json_dumps(structure).encode("utf-8"))
            structures.update(b"\n")
            rows += 1
    if rows == 0:
        raise RuntimeError(f"MP20 reference is empty: {path}")
    return {
        "rows": rows,
        "material_id_order_sha256": material_ids.hexdigest(),
        "reduced_formula_order_sha256": formulas.hexdigest(),
        "structure_order_sha256": structures.hexdigest(),
    }


def _csv_scientific_digest(path: Path) -> dict[str, Any]:
    material_ids = hashlib.sha256()
    cif_digest = hashlib.sha256()
    rows = 0
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise RuntimeError(f"CSV has no header: {path}")
        scientific_fields = sorted(
            name for name in reader.fieldnames if not name.lower().startswith("unnamed:")
        )
        if "cif" not in scientific_fields:
            raise RuntimeError(f"MP20 COV reference has no cif column: {path}")
        id_field = next(
            (name for name in ("material_id", "mp_id", "id") if name in scientific_fields),
            None,
        )
        for row in reader:
            material_ids.update(f"{row.get(id_field, '') if id_field else ''}\n".encode("utf-8"))
            # COV consumes the structure CIF.  Dataset copies may legitimately
            # carry different auxiliary columns, so those columns are recorded
            # for provenance but must not create a false scientific mismatch.
            normalized_cif = str(row.get("cif", "")).replace("\r\n", "\n").replace("\r", "\n")
            if not normalized_cif.strip():
                raise RuntimeError(f"MP20 COV reference has an empty cif at row {rows}")
            cif_digest.update(normalized_cif.encode("utf-8"))
            cif_digest.update(b"\n\0")
            rows += 1
    if rows == 0:
        raise RuntimeError(f"MP20 COV reference is empty: {path}")
    return {
        "rows": rows,
        "material_id_order_sha256": material_ids.hexdigest(),
        "cif_order_sha256": cif_digest.hexdigest(),
        "fields": scientific_fields,
    }


def audit_cov_test_reference() -> dict[str, Any]:
    """Freeze the existing FlowLLM MP20 test used by both causal arms."""

    reference_file = _file_fingerprint(FLOW_MP20_TEST)
    reference_science = _csv_scientific_digest(FLOW_MP20_TEST)
    audit = {
        "schema": "scafdpo64_cov_test_reference_lock_v1",
        "reference": {"file": reference_file, "scientific": reference_science},
        "selected_reference": str(FLOW_MP20_TEST.resolve()),
        "used_by": ["round0", "fresh"],
        "selection_reason": "existing FlowLLM MP20 test; identical frozen input for both causal arms",
    }
    path = metric_assets_root() / "cov_test_reference_lock.json"
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != audit:
        raise RuntimeError(f"COV test reference lock changed inside one run: {path}")
    if not path.is_file():
        common.json_dump_atomic(path, audit)
    return audit


def build_mp20_index(source_jsonl: Path, output_sqlite: Path) -> dict[str, Any]:
    """Build the exact SQLite schema consumed by novelty_against_mp20_v2."""

    source = Path(source_jsonl)
    if not source.is_file():
        raise FileNotFoundError(source)
    output = Path(output_sqlite)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
    connection: Optional[sqlite3.Connection] = None
    try:
        connection = sqlite3.connect(temporary)
        connection.execute(
            "CREATE TABLE structures ("
            "row_id INTEGER PRIMARY KEY, "
            "reduced_formula TEXT NOT NULL, "
            "structure_json TEXT NOT NULL, "
            "source_sha256 TEXT NOT NULL)"
        )
        connection.execute("CREATE INDEX by_formula ON structures(reduced_formula)")
        count = 0
        with source.open("r", encoding="utf-8") as source_handle:
            for line_number, line in enumerate(source_handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid MP20 JSON at line {line_number}") from exc
                structure = row.get("model_cell") or row.get("structure")
                if not isinstance(structure, dict):
                    raise ValueError(f"MP20 line {line_number} has no complete structure")
                formula = structure.get("formula_reduced") or row.get("formula_reduced")
                if not isinstance(formula, str) or not formula.strip():
                    raise ValueError(f"MP20 line {line_number} has no reduced formula")
                encoded = json.dumps(
                    structure, ensure_ascii=False, sort_keys=True, allow_nan=False
                )
                connection.execute(
                    "INSERT INTO structures VALUES (?, ?, ?, ?)",
                    (
                        line_number - 1,
                        formula,
                        encoded,
                        _stable_json_sha256(structure),
                    ),
                )
                count += 1
        connection.commit()
        connection.close()
        connection = None
        os.replace(temporary, output)
        return {
            "schema_version": "scafvpa_mp20_structure_index_v1",
            "source": _file_fingerprint(source),
            "rows": count,
        }
    except Exception:
        if connection is not None:
            connection.close()
        temporary.unlink(missing_ok=True)
        raise


def audit_mp20_index(index_path: Path, *, expected_rows: int) -> dict[str, Any]:
    path = Path(index_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        columns = [
            row[1]
            for row in connection.execute("PRAGMA table_info(structures)").fetchall()
        ]
        row = connection.execute(
            "SELECT COUNT(*), MIN(row_id), MAX(row_id) FROM structures"
        ).fetchone()
        index_names = {
            item[1]
            for item in connection.execute("PRAGMA index_list(structures)").fetchall()
        }
    finally:
        connection.close()
    if integrity != "ok":
        raise RuntimeError(f"MP20 SQLite integrity_check failed: {integrity}")
    expected_columns = ["row_id", "reduced_formula", "structure_json", "source_sha256"]
    if columns != expected_columns:
        raise RuntimeError(f"MP20 SQLite columns differ: {columns} != {expected_columns}")
    count, minimum, maximum = map(int, row)
    if count != int(expected_rows) or minimum != 0 or maximum != count - 1:
        raise RuntimeError(
            "MP20 SQLite row universe mismatch: "
            f"count={count}, min={minimum}, max={maximum}, expected={expected_rows}"
        )
    if "by_formula" not in index_names:
        raise RuntimeError("MP20 SQLite is missing by_formula index")
    return {
        "integrity_check": integrity,
        "rows": count,
        "row_id_min": minimum,
        "row_id_max": maximum,
        "sha256": common.sha256_file(path),
    }


def _import_metric_kernel() -> tuple[Any, Any, Any, Any]:
    source = str(common.SCAF_ROOT)
    if source not in sys.path:
        sys.path.insert(0, source)
    from shared.runtime_support.dpo_candidate_io import read_json, stable_json_sha256
    from shared.repair_metrics.dpo_v2_contracts import normalize_parser_geometry_contract
    from shared.repair_metrics.dpo_v2_metrics import metric_contract_v2

    return read_json, stable_json_sha256, normalize_parser_geometry_contract, metric_contract_v2


def ensure_metric_context() -> tuple[dict[str, Any], Path]:
    """Create the minimal base context actually consumed by the V3 evaluators."""

    bin_source = _file_fingerprint(common.BIN_CONFIG)
    parser_source = _file_fingerprint(common.PARSER_CONTRACT)
    train_source = _file_fingerprint(MP20_STANDARDIZED_TRAIN)
    train_scientific_digest = mp20_scientific_digest(MP20_STANDARDIZED_TRAIN)
    scan = scan_standardized_mp20(MP20_STANDARDIZED_TRAIN)
    read_json, _, normalize_parser, metric_contract = _import_metric_kernel()
    live_metric_contract = metric_contract()
    metric_contract_audit = _validate_live_metric_contract(live_metric_contract)
    context = {
        "schema": "scafdpo64_metric_context_v1",
        "derivation": "approved 64-bin parser and standardized MP20 train; first-run server lock",
        "bin_config_source": bin_source,
        "parser_source": parser_source,
        "parser_geometry_contract": normalize_parser(read_json(common.PARSER_CONTRACT)),
        "mp20_volume_per_atom_domain_support_A3": {
            "min": scan["vpa_min"],
            "max": scan["vpa_max"],
            "num_values": scan["rows"],
            "semantics": "domain-support audit only; not a physical hard gate",
            "source": train_source,
        },
        "metric_contract": live_metric_contract,
        "metric_contract_audit": metric_contract_audit,
        "mp20_novelty_reference": {
            "file": train_source,
            "scientific": train_scientific_digest,
        },
    }
    context["scientific_content_sha256"] = _stable_json_sha256(context)
    path = metric_context_path()
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != context:
            raise RuntimeError(
                f"existing metric context differs from confirmed inputs: {path}; use a new run root"
            )
    else:
        common.json_dump_atomic(path, context)
    return context, path


def ensure_mp20_index(
    *, repair_stale_preflight: bool = False
) -> tuple[Path, dict[str, Any]]:
    """Validate the novelty index and optionally rebuild stale Step 0 output.

    The SQLite file is derived entirely from the frozen 64-bin JSONL. A code
    update between failed Step 0 attempts changes this module's SHA and leaves
    the old derived-index manifest stale. Only the explicit preflight caller
    may replace that index; later experiment stages remain fail-closed.
    """

    source = _file_fingerprint(MP20_STANDARDIZED_TRAIN)
    expected_rows = int(scan_standardized_mp20(MP20_STANDARDIZED_TRAIN)["rows"])
    index = mp20_index_path()
    manifest_path = mp20_index_manifest_path()
    if index.exists() != manifest_path.exists():
        raise RuntimeError(
            "MP20 index/manifest is incomplete; remove the run-local metric_assets directory "
            "or use a new run root"
        )
    expected_builder = {
        "path": str(Path(__file__).resolve()),
        "sha256": common.sha256_file(Path(__file__).resolve()),
    }
    if not index.exists():
        manifest = build_mp20_index(MP20_STANDARDIZED_TRAIN, index)
        manifest["builder"] = expected_builder
        common.json_dump_atomic(manifest_path, manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != "scafvpa_mp20_structure_index_v1"
        or manifest.get("source") != source
        or int(manifest.get("rows", -1)) != expected_rows
    ):
        raise RuntimeError(f"MP20 index manifest differs from confirmed source: {manifest_path}")
    if manifest.get("builder") != expected_builder:
        if not repair_stale_preflight:
            raise RuntimeError(
                f"MP20 index builder changed after index creation: {manifest_path}; "
                "rerun Step 0 with the current preflight code before starting the experiment"
            )
        experiment_directories = (
            "pairs",
            "rfm0",
            "round0",
            "preference",
            "flow_dpo",
            "heldout",
            "fresh",
            "comparison",
        )
        started_files = [
            str(path)
            for name in experiment_directories
            for path in (common.DEFAULT_RUN_ROOT / name).rglob("*")
            if path.is_file()
        ]
        if started_files:
            raise RuntimeError(
                "MP20 index builder changed after long-experiment outputs were created; "
                "automatic preflight repair is forbidden and a new run root is required: "
                f"{started_files[:10]}"
            )
        previous_builder = manifest.get("builder")
        previous_index = _file_fingerprint(index)
        manifest = build_mp20_index(MP20_STANDARDIZED_TRAIN, index)
        manifest["builder"] = expected_builder
        manifest["preflight_rebuild"] = {
            "reason": "metric_index_builder_sha256_changed",
            "previous_builder": previous_builder,
            "previous_index": previous_index,
        }
        common.json_dump_atomic(manifest_path, manifest)
        previous_builder_sha = (
            previous_builder.get("sha256")
            if isinstance(previous_builder, Mapping)
            else None
        )
        print(
            "SCAFDPO64_MP20_INDEX_PREFLIGHT_REBUILT=PASS "
            f"previous_builder_sha={previous_builder_sha} "
            f"current_builder_sha={expected_builder['sha256']}",
            flush=True,
        )
    audit = audit_mp20_index(index, expected_rows=expected_rows)
    return index, {"manifest": manifest, "audit": audit}


def ensure_hull_lock() -> tuple[Path, dict[str, Any]]:
    observed = _file_fingerprint(HULL)
    if not common.ASSET_LOCK.is_file():
        raise FileNotFoundError(
            "the run-local 64-bin asset lock must be frozen before approving the hull: "
            f"{common.ASSET_LOCK}"
        )
    asset_lock = json.loads(common.ASSET_LOCK.read_text(encoding="utf-8"))
    locked_hull = asset_lock.get("files", {}).get("materials_project_hull")
    if not isinstance(locked_hull, Mapping):
        raise RuntimeError(
            "64-bin asset lock does not contain materials_project_hull provenance"
        )
    fingerprint_checks = {
        "path": str(Path(locked_hull.get("path", "")).resolve())
        == str(Path(observed["path"]).resolve()),
        "bytes": int(locked_hull.get("bytes", -1)) == int(observed["bytes"]),
        "sha256": locked_hull.get("sha256") == observed["sha256"],
    }
    if not all(fingerprint_checks.values()):
        raise RuntimeError(
            "MP hull differs from the run-local approved asset lock: "
            f"{fingerprint_checks}"
        )
    lock = {
        "schema": "scafvpa_hull_lock_v2",
        # This exact status is the public contract consumed by
        # dpo_v2_contracts.verify_hull_lock() before pickle.load().
        "status": "approved_expected",
        "canonical_json_version": "python-json-sort-keys-compact-utf8-v1",
        "path": observed["path"],
        "byte_count": observed["bytes"],
        "sha256": observed["sha256"],
        "approval_basis": {
            "kind": "user_approved_path_and_run_asset_lock",
            "asset_lock_path": str(common.ASSET_LOCK.resolve()),
            "asset_lock_sha256": common.sha256_file(common.ASSET_LOCK),
        },
    }
    path = hull_lock_path()
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        legacy_failed_preflight_lock = {
            key: value for key, value in lock.items() if key != "approval_basis"
        }
        legacy_failed_preflight_lock["status"] = (
            "approved_first_run_server_fingerprint"
        )
        if existing == legacy_failed_preflight_lock:
            # Migrate only the exact record written by the previously broken
            # Step 0.  Any fingerprint difference still fails closed.
            common.json_dump_atomic(path, lock)
        elif existing != lock:
            raise RuntimeError(f"existing run-local hull lock differs: {path}")
    else:
        common.json_dump_atomic(path, lock)
    return path, lock


def _validate_benchmark_scaler(
    scaler: dict[str, Any], stable_json_sha256: Any
) -> None:
    if scaler.get("schema") != "scafvpa_group_scaler_contract_v3":
        raise RuntimeError("unexpected 64-bin scaler schema")
    if scaler.get("experiment") != "origin_D7" or scaler.get("fit_split") != "train":
        raise RuntimeError("unexpected 64-bin scaler experiment/fit split")
    if scaler.get("weights") != {"dX": 0.5, "dG": 0.5}:
        raise RuntimeError("unexpected C weights")
    if float(scaler.get("normalization_clip", -1)) != 2.0:
        raise RuntimeError("unexpected normalization clip")
    for key, unit in (
        ("dX01", "angstrom"),
        ("dG01", "dimensionless"),
        ("dX12", "angstrom"),
        ("dG12", "dimensionless"),
    ):
        record = scaler.get("components", {}).get(key, {})
        if record.get("unit") != unit:
            raise RuntimeError(f"{key} unit mismatch")
        if float(record.get("percentile", -1)) != 95.0 or record.get("method") != "linear":
            raise RuntimeError(f"{key} is not the frozen P95 linear scaler")
        scale = float(record.get("scale", float("nan")))
        if not math.isfinite(scale) or scale <= 0:
            raise RuntimeError(f"invalid {key} scale")
    scaler_payload = {
        key: value for key, value in scaler.items() if key != "group_scaler_contract_sha256"
    }
    if stable_json_sha256(scaler_payload) != scaler.get("group_scaler_contract_sha256"):
        raise RuntimeError("64-bin scaler SHA mismatch")


def _validate_benchmark_preference(
    preference: dict[str, Any], stable_json_sha256: Any
) -> None:
    if preference.get("schema") != "scafvpa_group_preference_contract_v3":
        raise RuntimeError("unexpected 64-bin preference schema")
    if preference.get("experiment") != "origin_D7":
        raise RuntimeError("unexpected 64-bin preference experiment")
    preference_payload = {
        key: value
        for key, value in preference.items()
        if key != "group_preference_contract_sha256"
    }
    if stable_json_sha256(preference_payload) != preference.get(
        "group_preference_contract_sha256"
    ):
        raise RuntimeError("64-bin preference contract SHA mismatch")
    q25 = float(preference.get("repair_tiers", {}).get("q25", float("nan")))
    q75 = float(preference.get("repair_tiers", {}).get("q75", float("nan")))
    if not math.isfinite(q25) or not math.isfinite(q75) or q25 >= q75:
        raise RuntimeError("invalid frozen repair-tier thresholds")


def _validate_group_contracts(
    scaler: dict[str, Any], preference: dict[str, Any], stable_json_sha256: Any
) -> None:
    _validate_benchmark_scaler(scaler, stable_json_sha256)
    _validate_benchmark_preference(preference, stable_json_sha256)


def load_benchmark_scaler_contract() -> dict[str, Any]:
    """Load only the frozen cross-model scaler, never old preference thresholds."""

    common.validate_assets("sft_round0")
    read_json, stable_json_sha256, _, _ = _import_metric_kernel()
    if not common.SCALER_CONTRACT.is_file():
        raise FileNotFoundError(common.SCALER_CONTRACT)
    scaler = read_json(common.SCALER_CONTRACT)
    _validate_benchmark_scaler(scaler, stable_json_sha256)
    return scaler


def load_contracts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    assets = common.validate_assets()
    bins = {
        key: int(assets["bin_config"][key])
        for key in ("coord_bins", "ratio_bins", "volume_bins")
    }
    expected = {"coord_bins": 64, "ratio_bins": 16, "volume_bins": 32}
    if bins != expected:
        raise RuntimeError(f"64-bin contract mismatch: {bins} != {expected}")
    read_json, stable_json_sha256, _, metric_contract_v2 = _import_metric_kernel()
    for path in (common.SCALER_CONTRACT, common.PREFERENCE_CONTRACT):
        if not path.is_file():
            raise FileNotFoundError(path)
    scaler = read_json(common.SCALER_CONTRACT)
    preference = read_json(common.PREFERENCE_CONTRACT)
    _validate_group_contracts(scaler, preference, stable_json_sha256)
    context, _ = ensure_metric_context()
    if stable_json_sha256(context["metric_contract"]) != stable_json_sha256(
        metric_contract_v2()
    ):
        raise RuntimeError("live 64-bin metric kernel differs from derived metric context")
    implementation_paths = [
        Path("/yourpath") / 'shared/repair_metrics/dpo_v2_metrics.py',
        Path("/yourpath") / 'shared/repair_metrics/dpo_v2_contracts.py',
        Path("/yourpath") / 'shared/rtmp_preference_mining/dpo_v2_evaluation.py',
        Path("/yourpath") / 'shared/generation_evaluation/dpo_v3_analysis.py',
        Path("/yourpath") / 'shared/rtmp_preference_mining/dpo_v3_evaluation.py',
        Path("/yourpath") / 'shared/physical_relaxation/dpo_chgnet_relax.py',
        Path("/yourpath") / 'shared/generation_evaluation/dpo_v3_benchmark_metrics.py',
    ]
    implementation_files = {
        str(path): common.sha256_file(path) for path in implementation_paths
    }
    implementation = {
        "implementation_sha256": _implementation_hash(implementation_paths),
        "files": implementation_files,
    }
    print(
        "SCAFDPO64_METRIC_CONTRACT=PASS "
        f"bins={bins} scaler_sha={scaler['group_scaler_contract_sha256']} "
        f"context_sha={context['scientific_content_sha256']}",
        flush=True,
    )
    return scaler, preference, context, implementation


def preflight_metric_assets(
    *, repair_stale_preflight: bool = False
) -> dict[str, Any]:
    """Build and runtime-check all derived assets before any long experiment stage."""

    load_contracts()
    cov_reference_audit = audit_cov_test_reference()
    index, index_audit = ensure_mp20_index(
        repair_stale_preflight=repair_stale_preflight
    )
    lock, lock_record = ensure_hull_lock()
    if str(common.SCAF_ROOT) not in sys.path:
        sys.path.insert(0, str(common.SCAF_ROOT))
    from shared.repair_metrics.dpo_v2_contracts import load_verified_phase_diagram
    from pymatgen.core import Composition

    diagram, hull_audit = load_verified_phase_diagram(HULL, lock)
    silicon_hull = float(diagram.get_hull_energy_per_atom(Composition("Si")))
    if not math.isfinite(silicon_hull):
        raise RuntimeError("MP hull Si query returned a non-finite value")
    result = {
        "metric_context": str(metric_context_path()),
        "cov_test_reference": cov_reference_audit,
        "mp20_index": str(index),
        "mp20_index_audit": index_audit,
        "hull_lock": str(lock),
        "hull_lock_record": lock_record,
        "hull_runtime_type": hull_audit["python_type"],
        "hull_si_eV_per_atom": silicon_hull,
    }
    print(
        "SCAFDPO64_METRIC_ASSETS=PASS "
        f"mp20_rows={index_audit['audit']['rows']} "
        f"hull_type={hull_audit['python_type']} hull_si={silicon_hull}",
        flush=True,
    )
    return result
