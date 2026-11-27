"""DPO 数据准备阶段共用的数据契约、哈希和安全写入工具。"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


SCHEMA_CANDIDATE_MANIFEST = "scafvpa_dpo_candidate_manifest_v1"
SCHEMA_CHGNET_RECORD = "scafvpa_dpo_chgnet_record_v1"
SCHEMA_CANDIDATE_METRICS = "scafvpa_dpo_candidate_metrics_v1"
SCHEMA_PREFERENCE_PAIR = "scafvpa_dpo_preference_pair_v1"
SCHEMA_SUCCESS = "scafvpa_dpo_stage_success_v1"

_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

FAILURE_CODE_ZH = {
    "missing_upstream_artifact": "缺少上游产物",
    "duplicate_candidate_id": "候选标识重复",
    "stage_contract_failure": "阶段数据契约不一致",
    "invalid_structure": "晶体结构无效",
    "chgnet_runtime_error": "CHGNet 运行异常",
    "chgnet_not_converged": "CHGNet 未严格收敛",
    "metric_failure": "结构差异指标计算失败",
    "hull_query_failure": "凸包参考能查询失败",
    "novelty_failure": "新颖性匹配失败",
}


@dataclass(frozen=True, order=True)
class CandidateKey:
    """表示贯穿全流程的稳定候选标识。"""

    experiment: str
    sample_id: str
    eval_id: int

    def __post_init__(self) -> None:
        for name, value in (("experiment", self.experiment), ("sample_id", self.sample_id)):
            if not value or not _KEY_RE.fullmatch(value):
                raise ValueError(f"{name} 必须是非空且仅含字母、数字、点、下划线或连字符")
        if self.eval_id < 0:
            raise ValueError("eval_id 不能为负数")

    @property
    def candidate_id(self) -> str:
        return f"{self.experiment}::{self.sample_id}::eval-{self.eval_id}"


def build_candidate_id(experiment: str, sample_id: str | int, eval_id: int) -> str:
    """构造稳定候选标识。"""

    return CandidateKey(str(experiment), str(sample_id), int(eval_id)).candidate_id


def parse_candidate_id(candidate_id: str) -> CandidateKey:
    """解析并严格校验候选标识。"""

    parts = str(candidate_id).split("::")
    if len(parts) != 3 or not parts[2].startswith("eval-"):
        raise ValueError(f"candidate_id 格式错误：{candidate_id!r}")
    try:
        eval_id = int(parts[2][5:])
    except ValueError as exc:
        raise ValueError(f"candidate_id 的 eval_id 不是整数：{candidate_id!r}") from exc
    key = CandidateKey(parts[0], parts[1], eval_id)
    if key.candidate_id != candidate_id:
        raise ValueError(f"candidate_id 不是规范形式：{candidate_id!r}")
    return key


def strict_jsonable(value: Any) -> Any:
    """转换为严格 JSON 值，并拒绝 NaN、Inf 和未知对象。"""

    if is_dataclass(value):
        return strict_jsonable(asdict(value))
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("严格 JSON 不允许 NaN 或 Inf")
        return value
    if isinstance(value, Path):
        return str(value)
    value_module = type(value).__module__.split(".", 1)[0]
    if value_module == "numpy" and hasattr(value, "ndim"):
        # NumPy scalar .item() is valid, but ndarray.item() raises when the
        # Stage-2 record contains more than one value.  Preserve the complete
        # array shape/content in the canonical processing-attempt hash.
        if int(value.ndim) > 0:
            return strict_jsonable(value.tolist())
        return strict_jsonable(value.item())
    if value_module == "torch" and hasattr(value, "detach"):
        # Stage-2 payloads may also contain tensors.  Hash their values rather
        # than device/storage metadata, using the same recursive finite check.
        return strict_jsonable(value.detach().cpu().tolist())
    if hasattr(value, "item") and callable(value.item):
        return strict_jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): strict_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_jsonable(item) for item in value]
    raise TypeError(f"对象不能转换为严格 JSON：{type(value).__module__}.{type(value).__qualname__}")


def stable_json_dumps(value: Any, *, indent: int | None = None) -> str:
    """使用确定性的键顺序序列化严格 JSON。"""

    return json.dumps(
        strict_jsonable(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
    )


def stable_json_sha256(value: Any) -> str:
    return hashlib.sha256(stable_json_dumps(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """流式计算文件 SHA-256。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path | str) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "bytes": stat.st_size, "sha256": sha256_file(resolved)}


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))


def read_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    """逐行读取 JSONL，并在异常中保留文件和行号。"""

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(
                    line,
                    parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
                )
            except Exception as exc:
                raise ValueError(f"JSONL 解析失败：{source}:{line_number}：{exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL 每行必须是对象：{source}:{line_number}")
            yield row


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path | str, value: Any) -> None:
    _atomic_text(Path(path), stable_json_dumps(value, indent=2) + "\n")


def write_text_atomic(path: Path | str, text: str) -> None:
    """原子写入 UTF-8 说明性文本。"""

    _atomic_text(Path(path), text)


def write_jsonl_atomic(path: Path | str, rows: Iterable[Any]) -> None:
    """逐行写入临时文件后原子替换，避免大型结构 JSONL 在内存中整体拼接。"""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            for row in rows:
                handle.write(stable_json_dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def write_csv_atomic(path: Path | str, rows: Iterable[Mapping[str, Any]], columns: Sequence[str]) -> None:
    """按显式列顺序写 CSV；复杂字段写成 JSON 字符串。"""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="raise")
            writer.writeheader()
            for row in rows:
                cooked = {}
                for column in columns:
                    value = row.get(column)
                    cooked[column] = (
                        stable_json_dumps(value)
                        if isinstance(value, (dict, list, tuple))
                        else strict_jsonable(value)
                    )
                writer.writerow(cooked)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def package_versions(names: Sequence[str]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def git_state(directory: Path | str) -> dict[str, Any]:
    """读取 Git 状态；目标目录没有仓库时明确返回空提交。"""

    root = Path(directory).resolve()
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def build_provenance(
    *,
    code_root: Path | str,
    source_files: Sequence[Path | str],
    input_files: Sequence[Path | str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """构建可复现实验所需的输入、配置、环境和代码来源记录。"""

    code_root_path = Path(code_root).resolve()
    sources = [file_fingerprint(path) for path in source_files]
    inputs = [file_fingerprint(path) for path in input_files]
    return {
        "schema_version": "scafvpa_dpo_provenance_v1",
        "inputs": inputs,
        "config": strict_jsonable(config),
        "config_sha256": stable_json_sha256(config),
        "source_files": sources,
        "packages": package_versions(
            ["torch", "numpy", "scipy", "ase", "pymatgen", "chgnet", "transformers", "peft", "trl", "datasets", "accelerate"]
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        **git_state(code_root_path),
    }


def resume_record_matches(
    record: Mapping[str, Any],
    *,
    input_sha256: str,
    config_sha256: str,
) -> bool:
    return (
        record.get("input_sha256") == input_sha256
        and record.get("config_sha256") == config_sha256
    )


def stage_success(stage: str, *, counts: Mapping[str, int], provenance_sha256: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_SUCCESS,
        "stage": stage,
        "status": "success",
        "counts": dict(counts),
        "provenance_sha256": provenance_sha256,
    }
