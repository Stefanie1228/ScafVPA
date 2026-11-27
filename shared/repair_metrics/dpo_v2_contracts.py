"""ScafVPA DPO V2 的稳定身份、文件锁和科学契约工具。

本模块与 V1 schema 隔离。所有进入 SHA256 的对象都先经过带 schema 的
canonical JSON 序列化，避免字符串拼接、NaN 以及运行时间字段污染科学哈希。
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any, Mapping

from shared.runtime_support.dpo_candidate_io import file_fingerprint, read_json, stable_json_dumps, write_json_atomic


CANDIDATE_IDENTITY_SCHEMA = "scafvpa_candidate_identity_v2"
PROCESSING_ATTEMPT_SCHEMA = "scafvpa_processing_attempt_v2"
HULL_LOCK_SCHEMA = "scafvpa_hull_lock_v2"
CANONICAL_JSON_VERSION = "python-json-sort-keys-compact-utf8-v1"


def canonical_sha256(value: Any) -> str:
    """对严格 canonical JSON 的 UTF-8 字节计算 SHA256。"""

    return hashlib.sha256(stable_json_dumps(value).encode("utf-8")).hexdigest()


def build_candidate_identity(experiment: str, raw_generation_id: str | int) -> dict[str, Any]:
    """候选身份只绑定 experiment 和 raw generation，不绑定 eval/处理结果。"""

    payload = {
        "schema": CANDIDATE_IDENTITY_SCHEMA,
        "experiment": str(experiment),
        "raw_generation_id": str(raw_generation_id),
    }
    if not payload["experiment"] or not payload["raw_generation_id"]:
        raise ValueError("experiment 和 raw_generation_id 必须非空")
    return {**payload, "candidate_id": canonical_sha256(payload)}


def build_processing_attempt(
    *,
    candidate_id: str,
    eval_id: int | str | None,
    raw_record_sha256: str,
    stage2_input_sha256: str | None,
    funnel_contract_sha256: str,
    stage2_contract_sha256: str,
    processing_contract_sha256: str,
) -> dict[str, Any]:
    """构造与具体处理代码、输入和 eval 绑定的处理尝试身份。"""

    payload = {
        "schema": PROCESSING_ATTEMPT_SCHEMA,
        "candidate_id": str(candidate_id),
        "eval_id": None if eval_id is None else str(eval_id),
        "raw_record_sha256": str(raw_record_sha256),
        "stage2_input_sha256": None if stage2_input_sha256 is None else str(stage2_input_sha256),
        "funnel_contract_sha256": str(funnel_contract_sha256),
        "stage2_contract_sha256": str(stage2_contract_sha256),
        "processing_contract_sha256": str(processing_contract_sha256),
    }
    required = (
        "candidate_id",
        "raw_record_sha256",
        "funnel_contract_sha256",
        "stage2_contract_sha256",
        "processing_contract_sha256",
    )
    if any(not payload[name] for name in required):
        raise ValueError("processing attempt 的必需哈希字段不能为空")
    return {**payload, "processing_attempt_id": canonical_sha256(payload)}


def assert_one_candidate_row_per_generation(rows: list[Mapping[str, Any]]) -> None:
    """主实验一条 raw generation 必须且只能对应一条 candidate row。"""

    seen: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row.get("experiment", "")), str(row.get("raw_generation_id", "")))
        if not all(key):
            raise ValueError("candidate row 缺少 experiment/raw_generation_id")
        if key in seen:
            raise ValueError(f"candidate_rows_per_raw_generation != 1: {key}")
        seen[key] = row
        attempt_created = bool(row.get("diffusion_attempt_created"))
        eval_id = row.get("eval_id")
        if attempt_created and eval_id is None:
            raise ValueError(f"已创建 Diffusion attempt 但缺少 eval_id: {key}")
        if not attempt_created and eval_id is not None:
            raise ValueError(f"未创建 Diffusion attempt 却存在 eval_id: {key}")


def assert_identity_projection_consistent(rows: list[Mapping[str, Any]]) -> None:
    """同一 candidate ID 不得映射到不同上游 prompt/completion/sample 投影。"""

    by_id: dict[str, tuple[Any, Any, Any]] = {}
    for row in rows:
        candidate_id = str(row["candidate_id"])
        projection = (
            row.get("prompt_sha256"),
            row.get("canonical_raw_completion_sha256"),
            row.get("raw_generation_id"),
        )
        old = by_id.setdefault(candidate_id, projection)
        if old != projection:
            raise ValueError(f"raw_generation_identity_collision: {candidate_id}")


def inspect_hull_lock(hull_path: Path | str, pending_path: Path | str) -> dict[str, Any]:
    """只读取文件元数据和摘要，绝不在 inspect 阶段反序列化 pickle。"""

    info = file_fingerprint(hull_path)
    pending = {
        "schema": HULL_LOCK_SCHEMA,
        "status": "pending_manual_approval",
        "canonical_json_version": CANONICAL_JSON_VERSION,
        "path": info["path"],
        "byte_count": int(info["bytes"]),
        "sha256": info["sha256"],
    }
    write_json_atomic(pending_path, pending)
    return pending


def approve_hull_lock(pending_path: Path | str, approved_path: Path | str) -> dict[str, Any]:
    """把人工检查过的 pending lock 提升为 expected lock，不允许覆盖。"""

    target = Path(approved_path)
    if target.exists():
        raise FileExistsError(f"已存在批准的 hull lock，禁止覆盖: {target}")
    pending = read_json(pending_path)
    if pending.get("schema") != HULL_LOCK_SCHEMA or pending.get("status") != "pending_manual_approval":
        raise ValueError("pending hull lock schema/status 不正确")
    approved = {**pending, "status": "approved_expected"}
    write_json_atomic(target, approved)
    return approved


def verify_hull_lock(hull_path: Path | str, approved_path: Path | str) -> dict[str, Any]:
    """在 pickle.load 前验证 expected path、byte_count 与 SHA256。"""

    expected = read_json(approved_path)
    if expected.get("schema") != HULL_LOCK_SCHEMA or expected.get("status") != "approved_expected":
        raise ValueError("hull lock 尚未人工批准")
    observed = file_fingerprint(hull_path)
    checks = {
        "path": str(Path(observed["path"]).resolve()) == str(Path(expected["path"]).resolve()),
        "byte_count": int(observed["bytes"]) == int(expected["byte_count"]),
        "sha256": observed["sha256"] == expected["sha256"],
    }
    if not all(checks.values()):
        raise RuntimeError(f"hull expected/observed 不一致: {checks}")
    return {
        "schema": HULL_LOCK_SCHEMA,
        "status": "verified_before_unpickle",
        "expected": expected,
        "observed": {
            "path": observed["path"],
            "byte_count": int(observed["bytes"]),
            "sha256": observed["sha256"],
        },
    }


def load_verified_phase_diagram(hull_path: Path | str, approved_path: Path | str) -> tuple[Any, dict[str, Any]]:
    """校验来源后才反序列化，并验证最小 phase-diagram 接口。"""

    audit = verify_hull_lock(hull_path, approved_path)
    with Path(hull_path).open("rb") as handle:
        diagram = pickle.load(handle)
    class_name = f"{type(diagram).__module__}.{type(diagram).__qualname__}"
    if type(diagram).__name__ not in {"PhaseDiagram", "PatchedPhaseDiagram"}:
        raise TypeError(f"不支持的 phase diagram 类型: {class_name}")
    if not callable(getattr(diagram, "get_hull_energy_per_atom", None)):
        raise TypeError("phase diagram 缺少 get_hull_energy_per_atom")
    audit["python_type"] = class_name
    return diagram, audit


def engineering_threshold(value: Any, *, unit: str, scope: str) -> dict[str, Any]:
    """显式标记为 ScafVPA V2 工程冻结值，避免被误写成文献定理。"""

    return {
        "value": value,
        "unit": unit,
        "threshold_type": "engineering_frozen_v2",
        "source": "ScafVPA main experiment design",
        "scope": scope,
    }


def normalize_parser_geometry_contract(parser_contract: Mapping[str, Any]) -> dict[str, Any]:
    """Derive geometry bounds only from the frozen compact-parser semantics.

    The current parser contract does not store empirical MP20 min/max lengths.
    Decompiler constructs lengths from positive exponential volume/ratio values,
    while the grammar accepts angles only in the open interval (0, 180).  V2
    therefore freezes these code-backed physical domains and does not invent a
    training-distribution upper bound.
    """

    grammar = parser_contract.get("grammar_version")
    if grammar != "scaffold_grammar_v2_compact_text":
        raise ValueError(f"unsupported parser grammar_version: {grammar!r}")
    return {
        "schema": "scafvpa_parser_geometry_contract_v2",
        "grammar_version": grammar,
        "lengths_A": {
            "min": 0.0,
            "min_inclusive": False,
            "max": None,
            "max_inclusive": False,
            "unit": "angstrom",
            "source_unit": "angstrom",
            "conversion_factor": 1.0,
            "source": "Decompiler positive exp(volume) and positive lattice-ratio construction",
        },
        "angles_deg": {
            "min": 0.0,
            "min_inclusive": False,
            "max": 180.0,
            "max_inclusive": False,
            "unit": "degree",
            "source_unit": "degree",
            "conversion_factor": 1.0,
            "source": "compact grammar angle validity open interval (0, 180)",
        },
    }


def scientific_content(value: Any) -> Any:
    """Recursively remove runtime-only fields before a scientific hash.

    Runtime metadata may be nested inside manifests.  A top-level-only filter
    would therefore still allow elapsed time, process IDs, or temporary paths
    to perturb an otherwise identical scientific artifact.
    """

    volatile = {
        "pid",
        "start_time",
        "end_time",
        "elapsed_seconds",
        "temporary_path",
        "hostname",
        "gpu_runtime_state",
    }
    if isinstance(value, Mapping):
        return {
            key: scientific_content(item)
            for key, item in value.items()
            if key not in volatile
        }
    if isinstance(value, list):
        return [scientific_content(item) for item in value]
    if isinstance(value, tuple):
        return [scientific_content(item) for item in value]
    return value
