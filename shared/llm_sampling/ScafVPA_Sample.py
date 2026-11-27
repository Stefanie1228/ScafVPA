"""ScafVPA SFT LLM sampling funnel and Stage2 closed-loop runner.

代码：ScafVPA_Sample.py，功能：把已经 LoRA SFT 后的 LLaMA2-7B 与 Base LLaMA2
放到同一 tokenizer/prompt/bin_config 口径下做 raw generation、generation funnel 评测和
Stage2 Diffusion refine。代码：ScafVPA_Sample.py，功能：本脚本只验证数据闭环，
不接 CHGNet、不接性质预测模型、不计算 utility。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer

EXPECTED_GRAMMAR_VERSION = "scaffold_grammar_v2_compact_text"
STAGE2_DATA_SCHEMA = "scafvpa_stage2_data_dicts_v1"
STAGE2_DIFFUSION_SCHEMA = "scafvpa_stage2_diffusion_v1"
DEFAULT_MIN_DISTANCE_THRESHOLD = 0.5
DECODE_MODES = ("d7", "dynamic-v4")


class ScafVPASampleError(RuntimeError):
    """代码：ScafVPASampleError，功能：给本脚本抛出的可解释错误提供统一异常类型。"""


def parse_gpu_ids(value: str) -> List[int]:
    """代码：parse_gpu_ids，功能：解析 --gpu 0,1 这种参数，防止空 GPU 配置静默进入 CPU。"""

    if value is None or not str(value).strip():
        raise ValueError("--gpu is required and cannot be empty")
    gpu_ids = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not gpu_ids:
        raise ValueError("--gpu is required and cannot be empty")
    if any(gpu_id < 0 for gpu_id in gpu_ids):
        raise ValueError("--gpu values must be non-negative integers")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpu must not contain duplicate GPU ids")
    return gpu_ids


def apply_gpu_env(gpu_value: str) -> None:
    """代码：apply_gpu_env，功能：在导入 torch/transformers 前固定 CUDA_VISIBLE_DEVICES。"""

    parse_gpu_ids(gpu_value)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_value)


def json_load(path: Path) -> Dict[str, Any]:
    """代码：json_load，功能：读取 UTF-8 JSON 文件。"""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def json_dump(path: Path, data: Dict[str, Any]) -> None:
    """代码：json_dump，功能：把指标、版本信息和 summary 写为稳定排序的 JSON。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(data), handle, ensure_ascii=False, indent=2, sort_keys=True)


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """代码：read_jsonl，功能：逐行读取 JSONL，适合 10000+ generation 的流式处理。"""

    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number} is not valid JSON") from exc


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], *, append: bool = False) -> None:
    """代码：write_jsonl，功能：逐行写入 JSONL；append=True 用于 sample-raw 断点续跑。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")


def jsonable(value: Any) -> Any:
    """代码：jsonable，功能：把 numpy、torch、Path 等对象转成 JSONL 可落盘的 Python 类型。"""

    if isinstance(value, Path):
        return str(value)
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except ModuleNotFoundError:
        pass
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
    except ModuleNotFoundError:
        pass
    if isinstance(value, dict):
        return {str(key): jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def sha256_text(text: str) -> str:
    """代码：sha256_text，功能：计算 prompt、canonical scaffold 和 data_dict 的版本哈希。"""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """代码：sha256_file，功能：读取文件内容并计算 sha256，用于版本冻结。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file_cached(path: Path) -> str:
    """代码：sha256_file_cached，功能：为大 checkpoint 写 .sha256 缓存，避免每次启动重复全量 hash。"""

    path = Path(path)
    cache = path.with_suffix(path.suffix + ".sha256")
    stat = path.stat()
    if cache.exists():
        try:
            cached = json_load(cache)
            if cached.get("size") == stat.st_size and cached.get("mtime_ns") == stat.st_mtime_ns:
                return str(cached["sha256"])
        except Exception:
            pass
    digest = sha256_file(path)
    json_dump(cache, {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest})
    return digest


def canonicalize_scaffold_text(text: str) -> str:
    """代码：canonicalize_scaffold_text，功能：统一 BOM、CRLF、首尾空白和空行，用于 exact match 统计。"""

    text = str(text).replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.strip() for line in text.strip().split("\n") if line.strip())


def safe_rate(numerator: int, denominator: int) -> Optional[float]:
    """代码：safe_rate，功能：计算 rate，分母为 0 时返回 None，避免指标假装为 0。"""

    return None if denominator == 0 else float(numerator) / float(denominator)


def temperature_label(value: float) -> str:
    """代码：temperature_label，功能：把 0.9 变成 T0.9，作为输出目录名的一部分。"""

    return f"T{value:g}"


def sample_id_prefix(run_tag: str, temperature: float, seed: int) -> str:
    """代码：sample_id_prefix，功能：生成不会和 Base/SFT/不同温度冲突的 sample_id 前缀。"""

    safe_tag = str(run_tag).replace("/", "_").replace("\\", "_").replace(" ", "_")
    return f"{safe_tag}_{temperature_label(temperature)}_seed{seed}"


def load_prompt_from_meta(meta: Dict[str, Any]) -> str:
    """代码：load_prompt_from_meta，功能：读取 SFT 阶段冻结的 prompt，保证 sample 与 train 同口径。"""

    prompt = meta.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("sft_meta must contain non-empty prompt")
    if sha256_text(prompt) != meta.get("prompt_sha256"):
        raise ValueError("sft_meta prompt text does not match prompt_sha256")
    return prompt


def validate_bin_and_parser_contract(meta: Dict[str, Any], bin_config_path: Path, parser_contract_path: Path) -> Dict[str, Any]:
    """代码：validate_bin_and_parser_contract，功能：校验 bin_config 与 parser_contract 没有和 SFT meta 混用。"""

    bin_config_path = Path(bin_config_path)
    parser_contract_path = Path(parser_contract_path)
    actual_bin_sha = sha256_file(bin_config_path)
    if actual_bin_sha != meta.get("bin_config_sha256"):
        raise ValueError(f"bin_config sha256 mismatch: {actual_bin_sha} != {meta.get('bin_config_sha256')}")
    bin_config = json_load(bin_config_path)
    for key, meta_key in [("coord_bins", "coord_bins"), ("ratio_bins", "ratio_bins"), ("volume_bins", "volume_bins")]:
        expected = meta.get(meta_key) or meta.get("bin_config_summary", {}).get(key)
        if expected is not None and int(bin_config[key]) != int(expected):
            raise ValueError(f"{key} mismatch between bin_config and sft_meta")
    parser_contract = json_load(parser_contract_path)
    if parser_contract.get("grammar_version") != EXPECTED_GRAMMAR_VERSION:
        raise ValueError("parser_contract grammar_version is not scaffold_grammar_v2_compact_text")
    return {
        "bin_config": bin_config,
        "parser_contract": parser_contract,
        "bin_config_sha256": actual_bin_sha,
        "parser_contract_sha256": sha256_file(parser_contract_path),
    }


def set_all_seeds(seed: int) -> Dict[str, Any]:
    """代码：set_all_seeds，功能：统一 Python、numpy、torch、cuda 随机种子并记录确定性设置。"""

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ModuleNotFoundError:
        pass
    seed_info: Dict[str, Any] = {"seed": int(seed)}
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seed_info.update(
            {
                "torch_initial_seed": int(torch.initial_seed()),
                "torch_backends_cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "torch_backends_cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "torch_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            }
        )
    except ModuleNotFoundError:
        seed_info["torch"] = "not_imported"
    return seed_info


INDEXED_SAMPLE_SEED_MODE = "indexed_per_sample_v1"


def indexed_generation_seed(master_seed: int, sample_index: int, temperature: float) -> int:
    """Derive one stable CUDA/Python seed from the logical experiment seed and sample index."""

    if int(master_seed) < 0:
        raise ValueError("--seed must be non-negative when --per-sample-seed is enabled")
    if int(sample_index) < 0:
        raise ValueError("sample_index must be non-negative")
    payload = (
        f"scafvpa:{INDEXED_SAMPLE_SEED_MODE}:master={int(master_seed)}:"
        f"temperature={float(temperature):.17g}:sample_index={int(sample_index)}"
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") % (2**63)


def resolve_sample_index_range(args: argparse.Namespace) -> Tuple[int, int]:
    """Validate the global, half-open sample-index range owned by one sampler process."""

    total = int(args.num_samples)
    start = int(getattr(args, "sample_index_start", 0))
    end_arg = getattr(args, "sample_index_end", None)
    end = total if end_arg is None else int(end_arg)
    if total <= 0:
        raise ValueError("--num-samples must be positive")
    if not 0 <= start < end <= total:
        raise ValueError(
            "sample index range must satisfy 0 <= --sample-index-start < "
            "--sample-index-end <= --num-samples"
        )
    if (start != 0 or end != total) and not bool(getattr(args, "per_sample_seed", False)):
        raise ValueError(
            "a partial sample-index range requires --per-sample-seed; the legacy global RNG stream "
            "cannot be split reproducibly across processes"
        )
    if bool(getattr(args, "per_sample_seed", False)) and int(args.llm_batch_size) != 1:
        raise ValueError("--per-sample-seed requires --llm-batch-size 1")
    return start, end


def validate_stage2_eligible_sampling_args(args: argparse.Namespace, gpu_ids: Sequence[int]) -> None:
    """Validate the opt-in mode that counts only Stage2-consumable samples."""

    if not bool(getattr(args, "require_stage2_eligible", False)):
        return
    if len(gpu_ids) != 1:
        raise ValueError("--require-stage2-eligible requires exactly one --gpu id")
    if bool(getattr(args, "per_sample_seed", False)):
        raise ValueError("--require-stage2-eligible cannot use --per-sample-seed")
    if bool(getattr(args, "resume", False)):
        raise ValueError("--require-stage2-eligible does not support --resume; start a new output directory")
    if int(getattr(args, "sample_index_start", 0)) != 0 or getattr(args, "sample_index_end", None) is not None:
        raise ValueError("--require-stage2-eligible does not support --sample-index-start/--sample-index-end")
    maximum = getattr(args, "max_generation_attempts", None)
    if maximum is None:
        raise ValueError("--require-stage2-eligible requires --max-generation-attempts")
    if int(maximum) < int(args.num_samples):
        raise ValueError("--max-generation-attempts must be at least --num-samples")


def multi_gpu_shard_specs(num_samples: int, gpu_ids: Sequence[int]) -> List[Dict[str, int]]:
    """Split [0, num_samples) into deterministic, contiguous ranges for the specified physical GPUs."""

    if int(num_samples) <= 0:
        raise ValueError("num_samples must be positive")
    if not gpu_ids:
        raise ValueError("at least one GPU id is required")
    base, remainder = divmod(int(num_samples), len(gpu_ids))
    specs: List[Dict[str, int]] = []
    start = 0
    for position, gpu_id in enumerate(gpu_ids):
        count = base + (1 if position < remainder else 0)
        end = start + count
        specs.append({"gpu": int(gpu_id), "start": start, "end": end, "count": count})
        start = end
    assert start == int(num_samples)
    return specs


def package_versions() -> Dict[str, Any]:
    """代码：package_versions，功能：记录影响 LLM generation、Stage2 graph 和 Diffusion 的依赖版本。"""

    versions: Dict[str, Any] = {"python": sys.version, "platform": platform.platform()}
    for name in ["torch", "torch_geometric", "transformers", "peft", "pymatgen", "spglib", "numpy", "scipy"]:
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:
            versions[name] = f"unavailable: {exc}"
    try:
        import torch

        versions["cuda_runtime"] = torch.version.cuda
    except Exception:
        versions["cuda_runtime"] = None
    return versions


def generation_model_load_kwargs(dtype: Any, attention_implementation: str) -> Dict[str, Any]:
    """Build conservative model-loading kwargs without forcing an optional backend."""

    requested = str(attention_implementation)
    if requested not in {"auto", "eager", "sdpa", "flash_attention_2"}:
        raise ValueError(f"Unsupported attention implementation: {requested}")
    kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if requested != "auto":
        kwargs["attn_implementation"] = requested
    return kwargs


def expand_tokenized_prompt(
    input_ids: Any,
    attention_mask: Any,
    *,
    batch_count: int,
    device: Any,
) -> Tuple[Any, Any]:
    """Repeat one cached tokenized prompt for a generation batch."""

    if int(batch_count) <= 0:
        raise ValueError("batch_count must be positive")
    return (
        input_ids.repeat(int(batch_count), 1).to(device),
        attention_mask.repeat(int(batch_count), 1).to(device),
    )


def decode_mode_metadata(decode_mode: str, constraint_top_k: int) -> Dict[str, Any]:
    """Return stable generation metadata for D7 or dynamic-v4 decoding."""

    mode = str(decode_mode)
    if mode == "d7":
        return {
            "decode_mode": "d7",
            "decode_constraint": "none",
            "constraint_version": None,
            "constraint_top_k": None,
            "static_rules": [],
            "dynamic_rules": [],
        }
    if mode == "dynamic-v4":
        from shared.llm_sampling.scaffold_constrained_decoding import constraint_metadata

        metadata = dict(constraint_metadata(int(constraint_top_k)))
        metadata["decode_mode"] = "dynamic-v4"
        return metadata
    raise ValueError(f"Unsupported decode mode: {mode}")


def add_decode_mode_generation_kwargs(
    generate_kwargs: Dict[str, Any],
    *,
    decode_mode: str,
    tokenizer: Any,
    input_length: int,
    constraint_top_k: int,
    paired_constraint_replay: bool = False,
) -> Dict[str, Any]:
    """Add the G2_V4 logits processor only when dynamic-v4 is selected."""

    mode = str(decode_mode)
    if mode == "d7":
        return generate_kwargs
    if mode == "dynamic-v4":
        from shared.llm_sampling.scaffold_constrained_decoding import build_constraint_logits_processor

        processor_kwargs = {
            "input_length": int(input_length),
            "candidate_top_k": int(constraint_top_k),
        }
        # Preserve the V1 call contract unless the V2 paired replay audit is
        # explicitly requested.  This keeps legacy integrations that inspect
        # the builder signature byte-for-byte compatible.
        if paired_constraint_replay:
            processor_kwargs["paired_replay"] = True
        generate_kwargs["logits_processor"] = [
            build_constraint_logits_processor(
                tokenizer,
                **processor_kwargs,
            )
        ]
        return generate_kwargs
    raise ValueError(f"Unsupported decode mode: {mode}")


def load_generation_model(args: argparse.Namespace, meta: Dict[str, Any]) -> Tuple[Any, Any, Dict[str, Any]]:
    """代码：load_generation_model，功能：加载训练 tokenizer，resize base embedding，再按需加载 LoRA adapter。"""

    import torch
    from transformers import AutoModelForCausalLM

    tokenizer, tokenizer_info = load_scafvpa_tokenizer(
        args.tokenizer_path,
        padding_side="left",
        meta=meta,
    )
    dtype = torch.float16
    if getattr(args, "bf16", False):
        dtype = torch.bfloat16
    requested_attention = str(getattr(args, "attn_implementation", "auto"))
    adapter_path = str(args.adapter_path)
    adapter_info: Dict[str, Any] = {"adapter_path": adapter_path, "adapter_loaded": False}
    adapter_dir = Path(adapter_path)
    from shared.dpo_policy_optimization.policy_state import MANIFEST_FILENAME, STATE_FILENAME

    if (adapter_dir / MANIFEST_FILENAME).is_file():
        if not getattr(args, "bf16", False):
            raise RuntimeError("精确命名 DPO policy-state 采样必须显式传入 --bf16")
        if requested_attention != "auto":
            raise RuntimeError("精确命名 DPO policy-state 采样当前只接受 --attn-implementation auto")
        from shared.dpo_policy_optimization.load_dpo_model import load_dpo_model

        model, dpo_tokenizer, state_audit = load_dpo_model(
            adapter_dir,
            device_map=None,
        )
        if tokenizer.get_vocab() != dpo_tokenizer.get_vocab():
            raise RuntimeError("采样 tokenizer 与 DPO policy-state 绑定的 reference tokenizer 不一致")
        adapter_info.update(
            {
                "adapter_loaded": True,
                "artifact_mode": "exact_named_policy_state",
                "policy_state_load_audit": state_audit,
                "policy_state_manifest_sha256": sha256_file(adapter_dir / MANIFEST_FILENAME),
                "policy_trainable_state_sha256": sha256_file(adapter_dir / STATE_FILENAME),
            }
        )
    else:
        model_load_kwargs = generation_model_load_kwargs(dtype, requested_attention)
        model = AutoModelForCausalLM.from_pretrained(args.base_model_path, **model_load_kwargs)
        model.resize_token_embeddings(len(tokenizer))
    if (
        adapter_path.lower() not in {"none", "null", ""}
        and not (adapter_dir / MANIFEST_FILENAME).is_file()
    ):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        adapter_info["adapter_loaded"] = True
        for name in ["adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"]:
            file_path = adapter_dir / name
            if file_path.exists():
                adapter_info[f"{Path(name).stem}_sha256"] = sha256_file(file_path)
    if torch.cuda.is_available():
        model.to("cuda")
    model.config.use_cache = True
    model.eval()
    resolved_attention = getattr(model.config, "_attn_implementation", None)
    return tokenizer, model, {
        "tokenizer": tokenizer_info,
        "adapter": adapter_info,
        "requested_attn_implementation": requested_attention,
        "resolved_attn_implementation": resolved_attention,
        "use_cache": bool(model.config.use_cache),
    }


def finish_reason_proxy(*, eos_hit: bool, end_tag_hit: bool, max_new_tokens_hit: bool) -> str:
    """代码：finish_reason_proxy，功能：用 eos/end tag/max length 三个诊断字段组合生成结束原因。"""

    if max_new_tokens_hit:
        return "max_new_tokens"
    if eos_hit and end_tag_hit:
        return "end_tag_then_eos"
    if eos_hit and not end_tag_hit:
        return "eos_without_end_tag"
    if end_tag_hit and not eos_hit:
        return "end_tag_without_eos"
    return "unknown_no_eos_no_end_tag"


def generation_token_diagnostics(
    token_ids: Sequence[int],
    *,
    eos_token_id: int,
    pad_token_id: int,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """Compute per-sequence generation diagnostics without confusing batch padding for output tokens."""

    token_ids = [int(token_id) for token_id in token_ids]
    first_token_id = token_ids[0] if token_ids else None
    first_eos_index = next(
        (index for index, token_id in enumerate(token_ids) if token_id == int(eos_token_id)),
        None,
    )
    if first_eos_index is not None:
        effective_length = first_eos_index + 1
        eos_hit = True
        max_hit = False
    else:
        non_pad_indices = [
            index for index, token_id in enumerate(token_ids)
            if token_id != int(pad_token_id)
        ]
        effective_length = non_pad_indices[-1] + 1 if non_pad_indices else 0
        eos_hit = False
        max_hit = effective_length >= int(max_new_tokens)
    return {
        "first_generated_token_id": first_token_id,
        "first_token_is_eos": first_token_id == int(eos_token_id),
        "first_token_is_pad": first_token_id == int(pad_token_id),
        "first_eos_index": first_eos_index,
        "effective_generated_length": effective_length,
        "padded_generated_length": len(token_ids),
        "eos_hit": eos_hit,
        "max_new_tokens_hit": max_hit,
    }


def output_temperature_dir(output_dir: Path, temperature: float) -> Path:
    """代码：output_temperature_dir，功能：每个温度独立目录保存，避免三温度或 Base/SFT 互相覆盖。"""

    return Path(output_dir) / temperature_label(temperature)


def existing_jsonl_count(path: Path) -> int:
    """代码：existing_jsonl_count，功能：resume 时统计已经保存了多少条 raw generation。"""

    if not Path(path).exists():
        return 0
    with Path(path).open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def expected_sample_id(run_tag: str, temperature: float, master_seed: int, sample_index: int) -> str:
    """Return the stable logical sample id for a zero-based global sample index."""

    prefix = sample_id_prefix(run_tag, float(temperature), int(master_seed))
    return f"{prefix}_{int(sample_index) + 1:06d}"


def validate_existing_indexed_rows(
    raw_path: Path,
    *,
    run_tag: str,
    temperature: float,
    master_seed: int,
    start: int,
    end: int,
) -> int:
    """Reject a resumed indexed shard unless its already-written prefix is exactly the expected prefix."""

    count = 0
    for count, row in enumerate(read_jsonl(raw_path), start=1):
        sample_index = int(start) + count - 1
        if sample_index >= int(end):
            raise ValueError(f"{raw_path} has more rows than its assigned sample-index range")
        expected_id = expected_sample_id(run_tag, temperature, master_seed, sample_index)
        if row.get("sample_id") != expected_id:
            raise ValueError(f"{raw_path} row {count} has unexpected sample_id")
        if int(row.get("seed", -1)) != int(master_seed):
            raise ValueError(f"{raw_path} row {count} has a different master seed")
        if int(row.get("generation_seed", -1)) != indexed_generation_seed(master_seed, sample_index, temperature):
            raise ValueError(f"{raw_path} row {count} has an unexpected indexed generation seed")
    return count


def build_multi_gpu_child_command(
    args: argparse.Namespace,
    *,
    gpu: int,
    start: int,
    end: int,
    output_dir: Path,
) -> List[str]:
    """Build one shell-free, single-visible-GPU child command for a deterministic index range."""

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "sample-raw",
        "--gpu",
        str(int(gpu)),
        "--run-tag",
        str(args.run_tag),
        "--model-name",
        str(args.model_name),
        "--base-model-path",
        str(args.base_model_path),
        "--adapter-path",
        str(args.adapter_path),
        "--tokenizer-path",
        str(args.tokenizer_path),
        "--sft-meta",
        str(args.sft_meta),
        "--bin-config",
        str(args.bin_config),
        "--parser-contract",
        str(args.parser_contract),
        "--output-dir",
        str(output_dir),
        "--temperatures",
        *[str(float(temperature)) for temperature in args.temperatures],
        "--top-p",
        str(float(args.top_p)),
        "--num-samples",
        str(int(args.num_samples)),
        "--llm-batch-size",
        str(int(args.llm_batch_size)),
        "--max-new-tokens",
        str(int(args.max_new_tokens)),
        "--seed",
        str(int(args.seed)),
        "--sample-index-start",
        str(int(start)),
        "--sample-index-end",
        str(int(end)),
        "--per-sample-seed",
        "--decode-mode",
        str(args.decode_mode),
        "--constraint-top-k",
        str(int(args.constraint_top_k)),
        "--attn-implementation",
        str(args.attn_implementation),
    ]
    for flag, enabled in [
        ("--bf16", args.bf16),
        ("--resume", args.resume),
        ("--stop-at-end-tag", args.stop_at_end_tag),
        ("--paired-constraint-replay", args.paired_constraint_replay),
    ]:
        if enabled:
            command.append(flag)
    return command


def merge_multi_gpu_raw_outputs(
    args: argparse.Namespace,
    *,
    gpu_ids: Sequence[int],
    shard_specs: Sequence[Dict[str, int]],
    shard_root: Path,
) -> None:
    """Validate and atomically merge deterministic single-GPU shards into normal sample-raw output paths."""

    output_root = Path(args.output_dir)
    for temperature in args.temperatures:
        temperature = float(temperature)
        final_dir = output_temperature_dir(output_root, temperature)
        if final_dir.exists():
            raise FileExistsError(f"refusing to overwrite merged multi-GPU output: {final_dir}")
        rows: List[Dict[str, Any]] = []
        shard_audit: List[Dict[str, Any]] = []
        first_metadata: Optional[Dict[str, Any]] = None
        for spec in shard_specs:
            shard_dir = shard_root / f"gpu{spec['gpu']}" / temperature_label(temperature)
            raw_path = shard_dir / "raw_generations.jsonl"
            metadata_path = shard_dir / "raw_generation_metadata.json"
            if not raw_path.is_file() or not metadata_path.is_file():
                raise FileNotFoundError(f"missing completed multi-GPU shard output: {shard_dir}")
            metadata = json_load(metadata_path)
            if metadata.get("seed") != int(args.seed):
                raise ValueError(f"{metadata_path} does not have the requested master seed")
            if metadata.get("sample_seed_mode") != INDEXED_SAMPLE_SEED_MODE:
                raise ValueError(f"{metadata_path} does not use {INDEXED_SAMPLE_SEED_MODE}")
            if metadata.get("sample_index_range") != [spec["start"], spec["end"]]:
                raise ValueError(f"{metadata_path} has an unexpected sample-index range")
            shard_rows = list(read_jsonl(raw_path))
            if len(shard_rows) != spec["count"]:
                raise ValueError(f"{raw_path} has {len(shard_rows)} rows; expected {spec['count']}")
            for offset, row in enumerate(shard_rows):
                sample_index = spec["start"] + offset
                if row.get("sample_id") != expected_sample_id(args.run_tag, temperature, args.seed, sample_index):
                    raise ValueError(f"{raw_path} has an unexpected sample_id at logical index {sample_index}")
                if int(row.get("seed", -1)) != int(args.seed):
                    raise ValueError(f"{raw_path} has a different master seed at logical index {sample_index}")
                if int(row.get("generation_seed", -1)) != indexed_generation_seed(args.seed, sample_index, temperature):
                    raise ValueError(f"{raw_path} has an unexpected indexed seed at logical index {sample_index}")
            rows.extend(shard_rows)
            shard_audit.append(
                {
                    "gpu": int(spec["gpu"]),
                    "sample_index_range": [int(spec["start"]), int(spec["end"])],
                    "count": int(spec["count"]),
                    "raw_generations_jsonl": str(raw_path),
                    "raw_generation_metadata_json": str(metadata_path),
                }
            )
            first_metadata = metadata if first_metadata is None else first_metadata
        if len(rows) != int(args.num_samples):
            raise AssertionError("multi-GPU shard merge does not contain the requested number of rows")
        staging_dir = final_dir.parent / f".{final_dir.name}.multi-gpu-merge-{os.getpid()}"
        if staging_dir.exists():
            raise FileExistsError(f"stale multi-GPU merge staging directory exists: {staging_dir}")
        staging_dir.mkdir(parents=True)
        write_jsonl(staging_dir / "raw_generations.jsonl", rows)
        merged_metadata = dict(first_metadata or {})
        merged_metadata.update(
            {
                "command": "sample-raw-multi-gpu",
                "gpu_ids": [int(gpu_id) for gpu_id in gpu_ids],
                "num_samples": int(args.num_samples),
                "sample_index_range": [0, int(args.num_samples)],
                "sample_seed_mode": INDEXED_SAMPLE_SEED_MODE,
                "sample_seed_derivation": "sha256(master_seed, temperature, zero_based_sample_index) -> unsigned_63_bit",
                "sampling_strategy": "one logical indexed seed stream split across single-visible-GPU child processes",
                "shards": shard_audit,
                "merged_raw_generations_jsonl": str(final_dir / "raw_generations.jsonl"),
            }
        )
        json_dump(staging_dir / "raw_generation_metadata.json", merged_metadata)
        os.replace(staging_dir, final_dir)


def command_sample_raw_multi_gpu(args: argparse.Namespace, gpu_ids: Sequence[int]) -> None:
    """Run one logical indexed sample-raw experiment across one child process per requested GPU."""

    start, end = resolve_sample_index_range(args)
    if (start, end) != (0, int(args.num_samples)):
        raise ValueError("multi-GPU sample-raw owns the complete [0, --num-samples) logical sample range")
    if not args.per_sample_seed:
        raise ValueError("multi-GPU sample-raw requires --per-sample-seed")
    if args.overwrite:
        raise ValueError("multi-GPU sample-raw does not accept --overwrite; use a new output directory")
    shard_specs = multi_gpu_shard_specs(args.num_samples, gpu_ids)
    output_root = Path(args.output_dir)
    for temperature in args.temperatures:
        if output_temperature_dir(output_root, float(temperature)).exists():
            raise FileExistsError(
                f"{output_temperature_dir(output_root, float(temperature))} exists; use a new output directory"
            )
    shard_root = output_root / "_multi_gpu_shards"
    processes = []
    for spec in shard_specs:
        child_output_dir = shard_root / f"gpu{spec['gpu']}"
        child_command = build_multi_gpu_child_command(
            args,
            gpu=spec["gpu"],
            start=spec["start"],
            end=spec["end"],
            output_dir=child_output_dir,
        )
        processes.append((spec, subprocess.Popen(child_command)))
    failed = []
    for spec, process in processes:
        return_code = process.wait()
        if return_code != 0:
            failed.append(f"gpu={spec['gpu']} range=[{spec['start']},{spec['end']}) exit={return_code}")
    if failed:
        raise RuntimeError("one or more multi-GPU sample-raw children failed: " + "; ".join(failed))
    merge_multi_gpu_raw_outputs(args, gpu_ids=gpu_ids, shard_specs=shard_specs, shard_root=shard_root)
    print(
        f"[sample-raw-multi-gpu] merged {args.num_samples} logical samples across GPUs "
        f"{','.join(str(gpu_id) for gpu_id in gpu_ids)}",
        flush=True,
    )


def command_sample_raw(args: argparse.Namespace) -> None:
    """代码：command_sample_raw，功能：执行 LLM raw generation；默认保持只生成，opt-in 时只保留 Stage2 可消费样本。"""

    gpu_ids = parse_gpu_ids(args.gpu)
    validate_stage2_eligible_sampling_args(args, gpu_ids)
    if len(gpu_ids) > 1:
        command_sample_raw_multi_gpu(args, gpu_ids)
        return
    sample_index_start, sample_index_end = resolve_sample_index_range(args)
    apply_gpu_env(args.gpu)
    import torch

    decode_mode = str(getattr(args, "decode_mode", "d7"))
    constraint_info = decode_mode_metadata(decode_mode, args.constraint_top_k)
    mode_description = (
        "G2_V4 constrained decoding"
        if decode_mode == "dynamic-v4"
        else "D7 unconstrained decoding"
    )
    print(f"[sample-raw] decode_mode={decode_mode} ({mode_description})", flush=True)
    meta = json_load(Path(args.sft_meta))
    contract = validate_bin_and_parser_contract(meta, Path(args.bin_config), Path(args.parser_contract))
    stage2_eligible_mode = bool(args.require_stage2_eligible)
    stage2_max_natoms = args.max_natoms if args.max_natoms is not None else meta.get("max_natoms_train")
    prompt = load_prompt_from_meta(meta)
    seed_info = set_all_seeds(args.seed)
    tokenizer, model, model_info = load_generation_model(args, meta)
    prompt_sha = sha256_text(prompt)
    if prompt_sha != meta.get("prompt_sha256"):
        raise ValueError("Loaded prompt sha256 does not match sft_meta")
    device = next(model.parameters()).device
    tokenized_prompt = tokenizer(
        [prompt],
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
    )
    input_length = int(tokenized_prompt["input_ids"].shape[1])
    prompt_token_length = int(tokenized_prompt["attention_mask"].sum().item())
    prompt_input_ids = tokenized_prompt["input_ids"]
    prompt_attention_mask = tokenized_prompt["attention_mask"]

    for temperature in args.temperatures:
        temp_dir = output_temperature_dir(Path(args.output_dir), float(temperature))
        temp_dir.mkdir(parents=True, exist_ok=True)
        raw_path = temp_dir / "raw_generations.jsonl"
        rejection_path = temp_dir / "raw_generation_rejections.jsonl"
        meta_path = temp_dir / "raw_generation_metadata.json"
        if raw_path.exists() and not args.resume and not args.overwrite:
            raise FileExistsError(f"{raw_path} exists; use --resume or --overwrite")
        if args.overwrite and raw_path.exists() and not args.resume:
            raw_path.unlink()
        if args.overwrite and rejection_path.exists() and not args.resume:
            rejection_path.unlink()
        start_count = existing_jsonl_count(raw_path) if args.resume else 0
        expected_count = sample_index_end - sample_index_start
        if start_count > expected_count:
            raise ValueError(f"{raw_path} already has {start_count} rows, more than its assigned range of {expected_count}")
        if args.per_sample_seed and args.resume:
            start_count = validate_existing_indexed_rows(
                raw_path,
                run_tag=args.run_tag,
                temperature=float(temperature),
                master_seed=int(args.seed),
                start=sample_index_start,
                end=sample_index_end,
            )

        metadata = {
            "command": "sample-raw",
            "run_tag": args.run_tag,
            "model_name": args.model_name,
            "base_model_path": args.base_model_path,
            "adapter_path": args.adapter_path,
            "tokenizer_path": args.tokenizer_path,
            "temperature": float(temperature),
            "top_p": float(args.top_p),
            "seed": int(args.seed),
            "prompt_sha256": prompt_sha,
            "bin_config_sha256": contract["bin_config_sha256"],
            "parser_contract_sha256": contract["parser_contract_sha256"],
            "max_new_tokens": int(args.max_new_tokens),
            "llm_batch_size": int(args.llm_batch_size),
            "stop_at_end_tag": bool(args.stop_at_end_tag),
            "decode_mode": decode_mode,
            "constraint": constraint_info,
            "resume": bool(args.resume),
            "start_count": int(start_count),
            "seed_info": seed_info,
            "model_info": model_info,
            "package_versions": package_versions(),
            "require_stage2_eligible": stage2_eligible_mode,
        }
        if stage2_eligible_mode:
            metadata.update(
                {
                    "target_stage2_eligible_count": int(expected_count),
                    "max_generation_attempts": int(args.max_generation_attempts),
                    "min_atomic_number": int(args.min_atomic_number),
                    "max_atomic_number_exclusive": int(args.max_atomic_number_exclusive),
                    "min_natoms": int(args.min_natoms),
                    "max_natoms": stage2_max_natoms,
                    "stage2_dataset_ready_check": True,
                    "num_generation_attempts": 0,
                    "num_stage2_eligible": int(start_count),
                    "num_stage2_rejected": 0,
                    "rejection_failure_taxonomy": {},
                }
            )
        if args.per_sample_seed:
            metadata.update(
                {
                    "num_samples": int(args.num_samples),
                    "sample_index_range": [int(sample_index_start), int(sample_index_end)],
                    "sample_seed_mode": INDEXED_SAMPLE_SEED_MODE,
                    "sample_seed_derivation": "sha256(master_seed, temperature, zero_based_sample_index) -> unsigned_63_bit",
                }
            )
        json_dump(meta_path, metadata)

        next_index = sample_index_start + start_count if args.per_sample_seed else start_count
        generation_attempt_count = sample_index_start + start_count if args.per_sample_seed else start_count
        rejection_failure_taxonomy: Counter = Counter()
        while next_index < sample_index_end:
            batch_count = min(int(args.llm_batch_size), int(sample_index_end) - next_index)
            if stage2_eligible_mode:
                remaining_attempts = int(args.max_generation_attempts) - generation_attempt_count
                if remaining_attempts <= 0:
                    metadata.update(
                        {
                            "num_generation_attempts": generation_attempt_count,
                            "num_stage2_eligible": next_index,
                            "num_stage2_rejected": generation_attempt_count - next_index,
                            "rejection_failure_taxonomy": dict(rejection_failure_taxonomy),
                        }
                    )
                    json_dump(meta_path, metadata)
                    raise RuntimeError(
                        "stage2-eligible sampling exhausted --max-generation-attempts before collecting "
                        f"{expected_count} valid samples; collected {next_index}"
                    )
                batch_count = min(batch_count, remaining_attempts)
            generation_seed = None
            if args.per_sample_seed:
                generation_seed = indexed_generation_seed(int(args.seed), int(next_index), float(temperature))
                set_all_seeds(generation_seed)
            batch_input_ids, batch_attention_mask = expand_tokenized_prompt(
                prompt_input_ids,
                prompt_attention_mask,
                batch_count=batch_count,
                device=device,
            )
            generate_kwargs = {
                "input_ids": batch_input_ids,
                "attention_mask": batch_attention_mask,
                "max_new_tokens": int(args.max_new_tokens),
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": float(args.top_p),
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "use_cache": True,
            }
            add_decode_mode_generation_kwargs(
                generate_kwargs,
                decode_mode=decode_mode,
                tokenizer=tokenizer,
                input_length=input_length,
                constraint_top_k=args.constraint_top_k,
                paired_constraint_replay=bool(args.paired_constraint_replay),
            )
            if args.stop_at_end_tag:
                generate_kwargs["stop_strings"] = ["</crystal>"]
                generate_kwargs["tokenizer"] = tokenizer
            with torch.inference_mode():
                try:
                    outputs = model.generate(**generate_kwargs)
                except TypeError as exc:
                    if args.stop_at_end_tag:
                        raise RuntimeError("--stop-at-end-tag requires a transformers version supporting stop_strings") from exc
                    raise

            constraint_audit_by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            processors = generate_kwargs.get("logits_processor") or []
            for processor in processors:
                for audit in getattr(processor, "audit_records", []):
                    constraint_audit_by_row[int(audit["row_index"])].append(dict(audit))

            rows: List[Dict[str, Any]] = []
            rejected_rows: List[Dict[str, Any]] = []
            generated_batch = outputs[:, input_length:]
            for offset in range(batch_count):
                row_index = next_index + (len(rows) if stage2_eligible_mode else offset)
                generated_token_ids = generated_batch[offset].detach().cpu().tolist()
                diagnostics = generation_token_diagnostics(
                    generated_token_ids,
                    eos_token_id=int(tokenizer.eos_token_id),
                    pad_token_id=int(tokenizer.pad_token_id),
                    max_new_tokens=int(args.max_new_tokens),
                )
                raw_generation = tokenizer.decode(
                    generated_token_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                end_tag_hit = "</crystal>" in raw_generation
                step_audits = sorted(
                    constraint_audit_by_row.get(offset, []),
                    key=lambda item: int(item["generated_step_index"]),
                )
                rolling_constraint_mask_sha256 = hashlib.sha256(
                    json.dumps(
                        [
                            {
                                "step": audit["generated_step_index"],
                                "prefix": audit["prefix_token_ids_sha256"],
                                "state": audit["grammar_state_sha256"],
                                "allowed": audit["allowed_set_sha256"],
                            }
                            for audit in step_audits
                        ],
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                row = {
                        "sample_id": expected_sample_id(args.run_tag, float(temperature), int(args.seed), row_index),
                        "run_tag": args.run_tag,
                        "model_name": args.model_name,
                        "base_model_path": args.base_model_path,
                        "adapter_path": args.adapter_path,
                        "tokenizer_path": args.tokenizer_path,
                        "temperature": float(temperature),
                        "top_p": float(args.top_p),
                        "seed": int(args.seed),
                        "prompt_sha256": prompt_sha,
                        "bin_config_sha256": contract["bin_config_sha256"],
                        "max_new_tokens": int(args.max_new_tokens),
                        "input_length": input_length,
                        "prompt_token_length": prompt_token_length,
                        "attention_mask_sum": prompt_token_length,
                        "padding_side": tokenizer.padding_side,
                        "decode_mode": decode_mode,
                        "decode_constraint": constraint_info["decode_constraint"],
                        "constraint_version": constraint_info["constraint_version"],
                        "constraint_top_k": constraint_info["constraint_top_k"],
                        "requested_constraint_candidate_search_k": constraint_info["constraint_top_k"],
                        "sampling_top_k": None,
                        "constraint_num_audited_steps": len(step_audits),
                        "constraint_fallback_step_count": sum(
                            bool(audit["full_vocab_fallback_used"]) for audit in step_audits
                        ),
                        "constraint_allowed_count_min": min(
                            (int(audit["effective_allowed_candidate_count"]) for audit in step_audits),
                            default=None,
                        ),
                        "constraint_allowed_count_max": max(
                            (int(audit["effective_allowed_candidate_count"]) for audit in step_audits),
                            default=None,
                        ),
                        "constraint_mask_sha256": rolling_constraint_mask_sha256,
                        "paired_constraint_replay_enabled": bool(args.paired_constraint_replay),
                        "paired_constraint_replay_all_steps_equal": (
                            all(
                                audit.get("paired_k64_k512_replay", {}).get("same_boolean_allowed_mask")
                                for audit in step_audits
                            )
                            if step_audits and args.paired_constraint_replay
                            else None
                        ),
                        "paired_constraint_replay_first_difference": next(
                            (
                                {
                                    "step": audit["generated_step_index"],
                                    **audit["paired_k64_k512_replay"],
                                }
                                for audit in step_audits
                                if audit.get("paired_k64_k512_replay")
                                and not audit["paired_k64_k512_replay"]["same_boolean_allowed_mask"]
                            ),
                            None,
                        ),
                        "paired_constraint_replay_trace": (
                            [
                                {
                                    "step": audit["generated_step_index"],
                                    "prefix_sha256": audit["prefix_token_ids_sha256"],
                                    "grammar_state_sha256": audit["grammar_state_sha256"],
                                    "raw_logits_fp32_sha256": audit["raw_logits_fp32_sha256"],
                                    "raw_logits_original_dtype": audit["raw_logits_original_dtype"],
                                    "raw_logits_fp32_shape": audit["raw_logits_fp32_shape"],
                                    **audit["paired_k64_k512_replay"],
                                }
                                for audit in step_audits
                            ]
                            if args.paired_constraint_replay
                            else None
                        ),
                        "first_generated_token_id": diagnostics["first_generated_token_id"],
                        "first_token_is_eos": bool(diagnostics["first_token_is_eos"]),
                        "first_token_is_pad": bool(diagnostics["first_token_is_pad"]),
                        "first_eos_index": diagnostics["first_eos_index"],
                        "effective_generated_length": int(diagnostics["effective_generated_length"]),
                        "padded_generated_length": int(diagnostics["padded_generated_length"]),
                        "num_generated_tokens": int(diagnostics["effective_generated_length"]),
                        "eos_hit": bool(diagnostics["eos_hit"]),
                        "end_tag_hit": bool(end_tag_hit),
                        "max_new_tokens_hit": bool(diagnostics["max_new_tokens_hit"]),
                        "finish_reason_proxy": finish_reason_proxy(
                            eos_hit=bool(diagnostics["eos_hit"]),
                            end_tag_hit=end_tag_hit,
                            max_new_tokens_hit=bool(diagnostics["max_new_tokens_hit"]),
                        ),
                        "raw_generation": raw_generation,
                        "raw_generation_empty": raw_generation == "",
                        "diagnostic_generated_token_ids_head20": generated_token_ids[:20],
                        "diagnostic_generated_token_ids_tail20": generated_token_ids[-20:],
                        "generation_attempt_index": generation_attempt_count + offset,
                    }
                if generation_seed is not None:
                    row["generation_seed"] = generation_seed
                if stage2_eligible_mode:
                    eligibility = evaluate_one_generation(
                        row,
                        sample_index=row_index,
                        bin_config=contract["bin_config"],
                        min_atomic_number=int(args.min_atomic_number),
                        max_atomic_number_exclusive=int(args.max_atomic_number_exclusive),
                        min_natoms=int(args.min_natoms),
                        max_natoms=stage2_max_natoms,
                        require_diffusion_dataset_ready=True,
                    )
                    row["stage2_eligibility_checked"] = True
                    row["stage2_eligibility_success"] = bool(eligibility.get("stage2_interface_success"))
                    if eligibility.get("stage2_interface_success"):
                        rows.append(row)
                    else:
                        failed_stage = str(eligibility.get("failed_stage", "unknown"))
                        failure_type = str(eligibility.get("failure_type", "unknown"))
                        rejection_failure_taxonomy[f"{failed_stage}::{failure_type}"] += 1
                        rejected_rows.append(
                            {
                                **row,
                                "rejection_reason": {
                                    "failed_stage": failed_stage,
                                    "failure_type": failure_type,
                                    "error": eligibility.get("error"),
                                },
                            }
                        )
                else:
                    rows.append(row)
            write_jsonl(raw_path, rows, append=True)
            if rejected_rows:
                write_jsonl(rejection_path, rejected_rows, append=True)
            generation_attempt_count += batch_count
            next_index += len(rows) if stage2_eligible_mode else batch_count
            if stage2_eligible_mode:
                metadata.update(
                    {
                        "num_generation_attempts": generation_attempt_count,
                        "num_stage2_eligible": next_index,
                        "num_stage2_rejected": generation_attempt_count - next_index,
                        "rejection_failure_taxonomy": dict(rejection_failure_taxonomy),
                    }
                )
                json_dump(meta_path, metadata)
            if args.per_sample_seed:
                completed = next_index - sample_index_start
                print(
                    f"{temperature_label(float(temperature))}: wrote {completed}/{expected_count} raw generations "
                    f"for logical range [{sample_index_start},{sample_index_end})"
                )
            elif stage2_eligible_mode:
                print(
                    f"{temperature_label(float(temperature))}: accepted {next_index}/{expected_count} Stage2-eligible "
                    f"samples after {generation_attempt_count} generation attempts"
                )
            else:
                print(f"{temperature_label(float(temperature))}: wrote {next_index}/{args.num_samples} raw generations")


def extract_scaffold_strict(row: Dict[str, Any], *, allow_multiple_start_use_first: bool = False) -> Tuple[str, bool]:
    """代码：extract_scaffold_strict，功能：严格抽取唯一 scaffold，并把 trailing text 作为主评测失败。"""

    text = str(row.get("raw_generation", ""))
    start_count = text.count("<crystal>")
    if start_count == 0:
        raise ValueError("missing_start")
    if start_count > 1 and not allow_multiple_start_use_first:
        raise ValueError("multiple_start")
    start = text.find("<crystal>")
    end = text.find("</crystal>", start)
    if end < 0:
        if row.get("max_new_tokens_hit"):
            raise ValueError("missing_end_hit_max_new_tokens")
        raise ValueError("missing_end")
    scaffold = text[start : end + len("</crystal>")]
    trailing = bool(text[end + len("</crystal>") :].strip())
    if trailing:
        raise ValueError("trailing_text_after_end")
    return scaffold, trailing


def classify_exception(exc: BaseException) -> Tuple[str, str]:
    """代码：classify_exception，功能：把 parser/Decompiler/Stage2 异常映射到论文可用 failure taxonomy。"""

    message = str(exc)
    lower = message.lower()
    if message in {"missing_start", "missing_end", "missing_end_hit_max_new_tokens", "multiple_start", "trailing_text_after_end"}:
        return "extraction", message
    if "invalid_element_symbol" in lower:
        return "parser", "invalid_element_symbol"
    if "bin_out_of_range" in lower or "out of range 0.." in lower:
        return "parser", "bin_out_of_range"
    if "angles must be finite" in lower or "invalid compact angles" in lower:
        return "parser", "angle_out_of_range"
    if "counts sum" in lower and "does not equal natoms" in lower:
        return "parser", "counts_sum_mismatch"
    if "sites block has" in lower and "natoms" in lower:
        return "parser", "site_rows_count_mismatch"
    if "site element counts" in lower and "do not match" in lower:
        return "parser", "site_element_counts_mismatch"
    if "natoms must be" in lower or "natoms" in lower and "integer" in lower:
        return "parser", "natoms_not_integer"
    if "expected" in lower or "missing" in lower or "too short" in lower:
        return "parser", "missing_required_field"
    if "invalid_lattice_geometry" in lower or "invalid lattice angle geometry factor" in lower:
        return "decompiler", "invalid_lattice_geometry"
    if "canonical_natom" in lower:
        return "stage2_interface", "canonical_natom_changed"
    if "canonical_composition" in lower:
        return "stage2_interface", "canonical_composition_changed"
    if "stage2_domain_atomic_number_out_of_range" in lower or "atomic_number" in lower:
        return "stage2_interface", "stage2_domain_atomic_number_out_of_range"
    if "stage2_natom_out_of_range" in lower or "natom_out" in lower:
        return "stage2_interface", "stage2_natom_out_of_range"
    if "stage2_diffusion_input_failure" in lower:
        return "stage2_interface", "stage2_diffusion_input_failure"
    if "crystalnn" in lower or "graph" in lower:
        return "stage2_interface", "crystalnn_graph_failed"
    return "decompiler", "structure_build_failed"


def evaluate_one_generation(
    row: Dict[str, Any],
    *,
    sample_index: int,
    bin_config: Dict[str, Any],
    min_atomic_number: int,
    max_atomic_number_exclusive: int,
    min_natoms: int,
    max_natoms: Optional[int],
    allow_multiple_start_use_first: bool = False,
    require_diffusion_dataset_ready: bool = False,
) -> Dict[str, Any]:
    """代码：evaluate_one_generation，功能：按 extraction->parser->Decompiler->Stage2 interface 逐级返回 EvalRecord。"""

    from shared.scaffold_decompiler.Decompiler import DecompileError, decompile_scaffold_text_to_structure, parse_compact_scaffold_row, validate_compact_bins, validate_compact_elements
    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    sample_id = str(row.get("sample_id", sample_index))
    record: Dict[str, Any] = {
        "sample_id": sample_id,
        "raw_generation_id": sample_id,
        "run_tag": row.get("run_tag"),
        "model_name": row.get("model_name"),
        "temperature": row.get("temperature"),
        "top_p": row.get("top_p"),
        "seed": row.get("seed"),
        "raw_generation": row.get("raw_generation", ""),
        "extract_success": False,
        "parser_success": False,
        "bin_success": False,
        "decompiler_success": False,
        "stage2_interface_success": False,
    }
    try:
        scaffold, trailing = extract_scaffold_strict(row, allow_multiple_start_use_first=allow_multiple_start_use_first)
        record["extract_success"] = True
        record["trailing_text_after_end"] = trailing
        record["extracted_scaffold"] = scaffold
        record["canonicalized_scaffold"] = canonicalize_scaffold_text(scaffold)
    except Exception as exc:
        failed_stage, failure_type = classify_exception(exc)
        record.update({"failed_stage": failed_stage, "failure_type": failure_type, "error": str(exc)})
        return record

    try:
        parsed = parse_compact_scaffold_row({"token_text": record["canonicalized_scaffold"]})
        validate_compact_elements(parsed)
        validate_compact_bins(parsed, bin_config)
        record["parser_success"] = True
        record["bin_success"] = True
        record["natom"] = int(parsed["global"]["NATOM"])
        record["composition"] = dict(parsed["global"]["counts"])
        record["vol_bin"] = int(parsed["global"]["VOL_BIN"])
        record["ratio_ba_bin"] = int(parsed["global"]["RATIO_BA_BIN"])
        record["ratio_ca_bin"] = int(parsed["global"]["RATIO_CA_BIN"])
        record["site_rows"] = int(len(parsed.get("site_blocks", [])))
    except Exception as exc:
        failed_stage, failure_type = classify_exception(exc)
        record.update({"failed_stage": failed_stage, "failure_type": failure_type, "error": str(exc)})
        return record

    try:
        result = decompile_scaffold_text_to_structure(record["canonicalized_scaffold"], bin_config)
        record["decompiler_success"] = True
        record["decoded_checks"] = result["checks"]
    except DecompileError as exc:
        failed_stage, failure_type = classify_exception(exc)
        record.update({"failed_stage": failed_stage, "failure_type": failure_type, "error": str(exc)})
        return record

    try:
        canonical, canonical_checks = stage2.canonicalize_for_stage2(result["structure"], niggli=True, primitive=False)
        if not canonical_checks["canonical_natom_unchanged"]:
            raise ValueError("canonical_natom_changed")
        if not canonical_checks["canonical_composition_unchanged"]:
            raise ValueError("canonical_composition_changed")
        domain = stage2.check_stage2_domains(
            canonical,
            min_atomic_number=min_atomic_number,
            max_atomic_number_exclusive=max_atomic_number_exclusive,
            min_natoms=min_natoms,
            max_natoms=max_natoms,
        )
        if not domain["stage2_atomic_number_ok"]:
            raise ValueError("stage2_domain_atomic_number_out_of_range")
        if not domain["stage2_natom_ok"]:
            raise ValueError("stage2_natom_out_of_range")
        data_dict = stage2.structure_to_stage2_data_dict(canonical, graph_method="crystalnn", sample_index=sample_index)
        if int(data_dict.get("num_nodes", -1)) != int(data_dict["n_atom"]):
            raise ValueError("stage2_field_contract_failure: num_nodes != n_atom")
        edge_count = int(data_dict["edge_indices"].shape[0])
        if int(data_dict.get("num_bonds", -1)) != edge_count:
            raise ValueError("stage2_field_contract_failure: num_bonds != edge_indices.shape[0]")
        if require_diffusion_dataset_ready:
            dataset_item = stage2.ScafVPASampleDataset([data_dict])[0]
            if int(dataset_item.num_atoms.numel()) != 1 or int(dataset_item.num_atoms.item()) != int(data_dict["n_atom"]):
                raise ValueError("stage2_diffusion_input_failure: num_atoms contract")
            if tuple(dataset_item.frac_coords.shape) != (int(data_dict["n_atom"]), 3):
                raise ValueError("stage2_diffusion_input_failure: frac_coords contract")
            if tuple(dataset_item.edge_index.shape) != (2, edge_count):
                raise ValueError("stage2_diffusion_input_failure: edge_index contract")
        data_dict.update(
            {
                "sample_id": sample_id,
                "raw_generation_id": sample_id,
                "run_tag": row.get("run_tag"),
                "temperature": row.get("temperature"),
                "composition": record["composition"],
            }
        )
        data_hash = sha256_text(json.dumps(jsonable(data_dict), ensure_ascii=False, sort_keys=True))
        data_dict["input_data_dict_hash"] = data_hash
        record["stage2_interface_success"] = True
        record["stage2_diffusion_dataset_ready"] = bool(require_diffusion_dataset_ready)
        record["canonical_checks"] = canonical_checks
        record["stage2_domain_checks"] = domain
        record["stage2_data_dict"] = data_dict
        record["input_data_dict_hash"] = data_hash
    except Exception as exc:
        failed_stage, failure_type = classify_exception(exc)
        if "stage2_field_contract_failure" in str(exc):
            failed_stage, failure_type = "stage2_interface", "stage2_field_contract_failure"
        record.update({"failed_stage": failed_stage, "failure_type": failure_type, "error": str(exc)})
        return record

    return record


def load_reference_scaffolds(path: Path) -> set:
    """代码：load_reference_scaffolds，功能：读取 train/val SFT JSONL 的 completion/token_text 做 exact match 参考集。"""

    refs = set()
    for row in read_jsonl(Path(path)):
        text = row.get("completion") or row.get("token_text")
        if isinstance(text, str) and text.strip():
            refs.add(canonicalize_scaffold_text(text))
    return refs


def compute_funnel_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """代码：compute_funnel_metrics，功能：按 raw 与前一级分母同时输出 absolute/conditional rate。"""

    raw = len(records)
    extraction = sum(1 for row in records if row.get("extract_success"))
    parser = sum(1 for row in records if row.get("parser_success"))
    decompiler = sum(1 for row in records if row.get("decompiler_success"))
    interface = sum(1 for row in records if row.get("stage2_interface_success"))
    metrics = {
        "num_raw_generation": raw,
        "num_extraction_success": extraction,
        "num_parser_success": parser,
        "num_decompiler_success": decompiler,
        "num_stage2_interface_success": interface,
        "extraction_success_over_raw": safe_rate(extraction, raw),
        "parser_success_over_raw": safe_rate(parser, raw),
        "parser_success_over_extracted": safe_rate(parser, extraction),
        "decompiler_success_over_raw": safe_rate(decompiler, raw),
        "decompiler_success_over_parser": safe_rate(decompiler, parser),
        "stage2_interface_success_over_raw": safe_rate(interface, raw),
        "stage2_interface_success_over_decompiler": safe_rate(interface, decompiler),
    }
    return metrics


def compute_grammar_metrics(raw_rows: List[Dict[str, Any]], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """代码：compute_grammar_metrics，功能：专门统计 LLM 是否学会 compact scaffold 文本格式。"""

    raw = len(raw_rows)
    start = sum(1 for row in raw_rows if "<crystal>" in str(row.get("raw_generation", "")))
    end = sum(1 for row in raw_rows if "</crystal>" in str(row.get("raw_generation", "")))
    unique_start = sum(1 for row in raw_rows if str(row.get("raw_generation", "")).count("<crystal>") == 1)
    no_trailing = sum(1 for row in records if row.get("extract_success"))
    parser = sum(1 for row in records if row.get("parser_success"))
    counts_closure = sum(1 for row in records if row.get("parser_success") and row.get("natom") == sum(row.get("composition", {}).values()))
    site_closure = sum(1 for row in records if row.get("parser_success") and row.get("site_rows") == row.get("natom"))
    return {
        "start_tag_rate": safe_rate(start, raw),
        "end_tag_rate": safe_rate(end, raw),
        "unique_start_tag_rate": safe_rate(unique_start, raw),
        "no_trailing_text_rate": safe_rate(no_trailing, raw),
        "parser_success_rate_over_raw": safe_rate(parser, raw),
        "counts_closure_rate_over_parser_success": safe_rate(counts_closure, parser),
        "site_row_count_closure_rate_over_parser_success": safe_rate(site_closure, parser),
        "bin_range_pass_rate_over_raw": safe_rate(parser, raw),
        "angle_range_pass_rate_over_raw": safe_rate(parser, raw),
    }


def compute_raw_generation_diagnostics(raw_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate first-token and decoded-text diagnostics for checkpoint selection."""

    raw_count = len(raw_rows)
    first_eos_count = sum(bool(row.get("first_token_is_eos")) for row in raw_rows)
    first_pad_count = sum(bool(row.get("first_token_is_pad")) for row in raw_rows)
    empty_count = sum(
        bool(row.get("raw_generation_empty")) or str(row.get("raw_generation", "")) == ""
        for row in raw_rows
    )
    return {
        "first_token_eos_count": first_eos_count,
        "first_token_eos_rate": safe_rate(first_eos_count, raw_count),
        "first_token_pad_count": first_pad_count,
        "first_token_pad_rate": safe_rate(first_pad_count, raw_count),
        "empty_raw_generation_count": empty_count,
        "empty_raw_generation_rate": safe_rate(empty_count, raw_count),
        "finish_reason_counts": dict(
            Counter(str(row.get("finish_reason_proxy", "unknown")) for row in raw_rows)
        ),
    }


def compute_distribution(
    records: List[Dict[str, Any]],
    *,
    raw_count: int,
    train_refs: set,
    val_refs: set,
) -> Dict[str, Any]:
    """代码：compute_distribution，功能：统计重复率、多样性、train/val exact match 和基础生成分布。"""

    parser_rows = [row for row in records if row.get("parser_success")]
    scaffolds = [row["canonicalized_scaffold"] for row in parser_rows if row.get("canonicalized_scaffold")]
    unique_scaffolds = set(scaffolds)
    compositions = [json.dumps(row.get("composition", {}), sort_keys=True) for row in parser_rows]
    unique_comps = set(compositions)
    train_match = sum(1 for scaffold in scaffolds if scaffold in train_refs)
    val_match = sum(1 for scaffold in scaffolds if scaffold in val_refs)
    natom_dist = Counter(str(row.get("natom")) for row in parser_rows)
    element_dist: Counter = Counter()
    volume_dist = Counter(str(row.get("vol_bin")) for row in parser_rows)
    ratio_dist = Counter(f"{row.get('ratio_ba_bin')},{row.get('ratio_ca_bin')}" for row in parser_rows)
    for row in parser_rows:
        element_dist.update(row.get("composition", {}))
    denom = len(parser_rows)
    return {
        "num_parser_success": denom,
        "unique_scaffold_count": len(unique_scaffolds),
        "unique_scaffold_rate_over_parser_success": safe_rate(len(unique_scaffolds), denom),
        "duplicate_rate_over_parser_success": None if denom == 0 else 1.0 - float(len(unique_scaffolds)) / float(denom),
        "unique_scaffold_rate_over_raw": safe_rate(len(unique_scaffolds), raw_count),
        "unique_composition_count": len(unique_comps),
        "unique_composition_rate_over_parser_success": safe_rate(len(unique_comps), denom),
        "train_exact_match_rate": safe_rate(train_match, denom),
        "val_exact_match_rate": safe_rate(val_match, denom),
        "natom_distribution": dict(natom_dist),
        "element_distribution": dict(element_dist),
        "volume_bin_distribution": dict(volume_dist),
        "ratio_bin_distribution": dict(ratio_dist),
    }


def command_eval_funnel(args: argparse.Namespace) -> None:
    """代码：command_eval_funnel，功能：读取 raw_generations.jsonl 并输出逐级漏斗评测结果。"""

    import torch

    meta = json_load(Path(args.sft_meta))
    contract = validate_bin_and_parser_contract(meta, Path(args.bin_config), Path(args.parser_contract))
    max_natoms = args.max_natoms if args.max_natoms is not None else meta.get("max_natoms_train")
    raw_rows = list(read_jsonl(Path(args.raw_generations_jsonl)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for index, row in enumerate(raw_rows):
        records.append(
            evaluate_one_generation(
                row,
                sample_index=index,
                bin_config=contract["bin_config"],
                min_atomic_number=args.min_atomic_number,
                max_atomic_number_exclusive=args.max_atomic_number_exclusive,
                min_natoms=args.min_natoms,
                max_natoms=max_natoms,
                allow_multiple_start_use_first=args.allow_multiple_start_use_first,
                require_diffusion_dataset_ready=args.require_diffusion_dataset_ready,
            )
        )
    successes = [row for row in records if row.get("stage2_interface_success")]
    failures = [row for row in records if not row.get("stage2_interface_success")]
    data_records = [row["stage2_data_dict"] for row in successes]

    write_jsonl(output_dir / "funnel_all_records.jsonl", records)
    write_jsonl(output_dir / "funnel_successes.jsonl", successes)
    write_jsonl(output_dir / "funnel_failures.jsonl", failures)
    write_jsonl(output_dir / "stage2_data_dicts.jsonl", data_records)
    torch.save(
        {
            "schema_version": STAGE2_DATA_SCHEMA,
            "metadata": {
                "source_raw_generations_jsonl": str(args.raw_generations_jsonl),
                "sft_meta": str(args.sft_meta),
                "bin_config_sha256": contract["bin_config_sha256"],
                "parser_contract_sha256": contract["parser_contract_sha256"],
                "num_records": len(data_records),
                "min_atomic_number": args.min_atomic_number,
                "max_atomic_number_exclusive": args.max_atomic_number_exclusive,
                "min_natoms": args.min_natoms,
                "max_natoms": max_natoms,
            },
            "records": data_records,
        },
        output_dir / "stage2_data_dicts.pt",
    )

    failure_taxonomy = Counter(f"{row.get('failed_stage')}::{row.get('failure_type')}" for row in failures)
    metrics = compute_funnel_metrics(records)
    metrics.update(
        {
            "grammar_metrics": compute_grammar_metrics(raw_rows, records),
            "raw_generation_diagnostics": compute_raw_generation_diagnostics(raw_rows),
            "failure_taxonomy": dict(failure_taxonomy),
            "bin_config_sha256": contract["bin_config_sha256"],
            "parser_contract_sha256": contract["parser_contract_sha256"],
        }
    )
    json_dump(output_dir / "funnel_metrics.json", metrics)
    json_dump(output_dir / "failure_taxonomy.json", {"failure_taxonomy": dict(failure_taxonomy)})
    distribution = compute_distribution(
        records,
        raw_count=len(raw_rows),
        train_refs=load_reference_scaffolds(Path(args.reference_train_jsonl)),
        val_refs=load_reference_scaffolds(Path(args.reference_val_jsonl)),
    )
    json_dump(output_dir / "generation_distribution.json", distribution)


def resolve_checkpoint(path: Path) -> Path:
    """代码：resolve_checkpoint，功能：兼容 checkpoint 文件或目录参数，并解析实际加载的 model_final.pt。"""

    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        for name in ["model_final.pt", "model_493.pt"]:
            candidate = path / name
            if candidate.exists():
                return candidate
        candidates = sorted(path.glob("*.pt"))
        if candidates:
            return candidates[-1]
    raise FileNotFoundError(f"Cannot resolve Stage2 checkpoint from {path}")


def atomic_numbers_to_composition(atom_types: Sequence[int]) -> Dict[str, int]:
    """代码：atomic_numbers_to_composition，功能：从 refined atom_types 重新计算 composition，检查 Stage2 是否保持元素。"""

    try:
        from pymatgen.core.periodic_table import Element

        symbols = [Element.from_Z(int(z)).symbol for z in atom_types]
    except Exception:
        symbols = [str(int(z)) for z in atom_types]
    return dict(Counter(symbols))


def finite_list(values: Any) -> bool:
    """代码：finite_list，功能：检查嵌套 list/array/tensor 是否全部是有限数。"""

    try:
        import numpy as np

        return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
    except Exception:
        return False


def refined_validity(
    *,
    atom_types: Sequence[int],
    frac_coords: Sequence[Sequence[float]],
    lengths: Sequence[float],
    angles: Sequence[float],
    min_distance_threshold: float,
) -> Dict[str, Any]:
    """代码：refined_validity，功能：用轻量 PBC 几何门控评估 refined structure 是否闭环可用。"""

    result: Dict[str, Any] = {
        "finite_output": finite_list(frac_coords) and finite_list(lengths) and finite_list(angles),
        "positive_volume": False,
        "angle_range_ok": all(math.isfinite(float(a)) and 0.0 < float(a) < 180.0 for a in angles),
        "min_distance_method": "pymatgen_structure.distance_matrix_pbc_excluding_self",
        "min_pair_distance": None,
        "min_distance_hard_failure": False,
        "runtime_validity_gate_pass": False,
        "physical_validity_gate_pass_lite": False,
    }
    if not result["finite_output"]:
        return result
    try:
        import numpy as np
        from pymatgen.core import Lattice, Structure
        from pymatgen.core.periodic_table import Element

        species = [Element.from_Z(int(z)).symbol for z in atom_types]
        lattice = Lattice.from_parameters(*[float(x) for x in lengths], *[float(x) for x in angles])
        structure = Structure(lattice, species, frac_coords, coords_are_cartesian=False, to_unit_cell=True)
        result["positive_volume"] = bool(structure.lattice.volume > 0)
        result["runtime_validity_gate_pass"] = True
        if len(structure) > 1:
            distances = np.asarray(structure.distance_matrix, dtype=float)
            np.fill_diagonal(distances, np.inf)
            min_distance = float(np.min(distances))
            result["min_pair_distance"] = min_distance
            result["min_distance_hard_failure"] = bool(min_distance < min_distance_threshold)
        else:
            result["min_pair_distance"] = None
            result["min_distance_hard_failure"] = False
        result["physical_validity_gate_pass_lite"] = bool(
            result["runtime_validity_gate_pass"]
            and result["positive_volume"]
            and result["angle_range_ok"]
            and not result["min_distance_hard_failure"]
        )
    except Exception as exc:
        result["runtime_error"] = str(exc)
    return result


def split_flattened_outputs(
    frac_coords: Any,
    atom_types: Any,
    num_atoms: Any,
    lengths: Any,
    angles: Any,
    records: List[Dict[str, Any]],
    *,
    eval_id: int,
    stage2_seed: int,
    min_distance_threshold: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """代码：split_flattened_outputs，功能：按 num_atoms 把 CSPDiffusion 拼接输出拆回逐样本 refined structure。"""

    refined_rows: List[Dict[str, Any]] = []
    min_distances: List[float] = []
    runtime_pass = 0
    physical_pass = 0
    hard_fail = 0
    offset = 0
    for sample_index, record in enumerate(records):
        n_atom = int(num_atoms[sample_index])
        start = offset
        end = offset + n_atom
        offset = end
        sample_atom_types = [int(z) for z in atom_types[start:end]]
        sample_frac = frac_coords[start:end]
        sample_lengths = lengths[sample_index]
        sample_angles = angles[sample_index]
        composition = atomic_numbers_to_composition(sample_atom_types)
        input_comp = record.get("composition") or record.get("stage2_data_dict", {}).get("composition") or {}
        validity = refined_validity(
            atom_types=sample_atom_types,
            frac_coords=sample_frac,
            lengths=sample_lengths,
            angles=sample_angles,
            min_distance_threshold=min_distance_threshold,
        )
        if validity["runtime_validity_gate_pass"]:
            runtime_pass += 1
        if validity["physical_validity_gate_pass_lite"]:
            physical_pass += 1
        if validity["min_distance_hard_failure"]:
            hard_fail += 1
        if validity["min_pair_distance"] is not None:
            min_distances.append(float(validity["min_pair_distance"]))
        refined_rows.append(
            {
                "sample_id": record.get("sample_id"),
                "raw_generation_id": record.get("raw_generation_id", record.get("sample_id")),
                "run_tag": record.get("run_tag"),
                "temperature": record.get("temperature"),
                "stage2_seed": int(stage2_seed),
                "eval_id": int(eval_id),
                "natom": n_atom,
                "atom_types": sample_atom_types,
                "composition": composition,
                "input_composition": input_comp,
                "composition_preserved": composition == input_comp,
                "lengths": jsonable(sample_lengths),
                "angles": jsonable(sample_angles),
                "frac_coords": jsonable(sample_frac),
                "validity": validity,
            }
        )
    stats = {
        "runtime_validity_gate_pass": runtime_pass,
        "physical_validity_gate_pass_lite": physical_pass,
        "min_distance_hard_failure_count": hard_fail,
        "min_distances": min_distances,
    }
    return refined_rows, stats


def summarize_min_distances(values: List[float]) -> Dict[str, Any]:
    """代码：summarize_min_distances，功能：输出 min/mean/median/p1/p5，避免只看 hard failure rate。"""

    if not values:
        return {
            "min_distance_min": None,
            "min_distance_mean": None,
            "min_distance_median": None,
            "min_distance_p1": None,
            "min_distance_p5": None,
        }
    ordered = sorted(values)

    def pct(q: float) -> float:
        return float(ordered[int((len(ordered) - 1) * q)])

    return {
        "min_distance_min": float(min(values)),
        "min_distance_mean": float(statistics.mean(values)),
        "min_distance_median": float(statistics.median(values)),
        "min_distance_p1": pct(0.01),
        "min_distance_p5": pct(0.05),
    }


def load_stage2_records(path: Path, limit: Optional[int], *, sort_before_limit: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """代码：load_stage2_records，功能：优先读取 stage2_data_dicts.pt 字典 schema；默认保持原始顺序。"""

    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "records" not in payload:
        raise ValueError("stage2_data_dicts.pt must be a dict with records/metadata/schema_version")
    records = list(payload["records"])
    if sort_before_limit:
        records = sorted(records, key=lambda row: str(row.get("sample_id", "")))
    if limit is not None:
        records = records[: int(limit)]
    return records, dict(payload.get("metadata", {}))


def load_diffusion_model(checkpoint: Path, run_type: str, timesteps: int, device: Any) -> Any:
    """代码：load_diffusion_model，功能：构造 CSPDiffusion 并加载 CrysLLMGen Stage2 checkpoint。"""

    import torch
    from diffusion.structure_refinement.diffusion import CSPDiffusion

    model = CSPDiffusion(int(timesteps), str(run_type)).to(device)
    checkpoint_obj = torch.load(checkpoint, map_location=device, weights_only=False)
    state_dict = checkpoint_obj.get("model", checkpoint_obj)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def lattices_to_params_shape(lattices: Any) -> Tuple[Any, Any]:
    """Convert row-vector lattice matrices to lengths and inter-vector angles.

    This is the exact pure geometry used by the original CrysLLMGen
    ``diff_refinement.py`` helper.  Keeping it here prevents inference from
    importing that training entry point and its unrelated, optional
    ``config.py`` dependency.
    """

    import torch

    lengths = torch.sqrt(torch.sum(lattices**2, dim=-1))
    angles = torch.zeros_like(lengths)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        cosine = torch.sum(lattices[..., j, :] * lattices[..., k, :], dim=-1) / (
            lengths[..., j] * lengths[..., k]
        )
        angles[..., i] = torch.clamp(cosine, -1.0, 1.0)
    return lengths, torch.arccos(angles) * 180.0 / math.pi


def run_diffusion_for_records(
    *,
    records: List[Dict[str, Any]],
    checkpoint: Path,
    run_type: str,
    timesteps: int,
    diff_steps: int,
    batch_size: int,
    num_evals: int,
    stage2_seed: int,
    min_distance_threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """代码：run_diffusion_for_records，功能：shuffle=False/drop_last=False 运行 Stage2 并保留 coarse/refined 对齐信息。"""

    import torch
    from torch_geometric.data import DataLoader
    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    if int(diff_steps) < 1 or int(diff_steps) > int(timesteps):
        raise ValueError(f"diff_steps must be in [1, timesteps], got diff_steps={diff_steps}, timesteps={timesteps}")
    set_all_seeds(stage2_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_diffusion_model(checkpoint, run_type, timesteps, device)
    dataset = stage2.ScafVPASampleDataset(records)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, drop_last=False, pin_memory=torch.cuda.is_available())
    atom_starts: List[int] = []
    atom_ends: List[int] = []
    cursor = 0
    for record in records:
        n_atom = int(record["n_atom"])
        atom_starts.append(cursor)
        cursor += n_atom
        atom_ends.append(cursor)

    all_refined_frac: List[Any] = [[] for _ in range(int(num_evals))]
    all_refined_types: List[Any] = [[] for _ in range(int(num_evals))]
    all_refined_nums: List[Any] = [[] for _ in range(int(num_evals))]
    all_refined_lengths: List[Any] = [[] for _ in range(int(num_evals))]
    all_refined_angles: List[Any] = [[] for _ in range(int(num_evals))]
    refined_rows: List[Dict[str, Any]] = []
    runtime_success = 0
    batch_sizes: List[int] = []
    validity_runtime = 0
    validity_physical = 0
    hard_failures = 0
    min_distances: List[float] = []
    with torch.no_grad():
        global_sample_offset = 0
        for batch_index, batch in enumerate(loader):
            batch_size_actual = int(batch.num_atoms.shape[0])
            batch_sizes.append(batch_size_actual)
            batch_records = records[global_sample_offset : global_sample_offset + batch_size_actual]
            global_sample_offset += batch_size_actual
            batch = batch.to(device)
            for eval_id in range(int(num_evals)):
                print(f"Stage2 batch {batch_index + 1}/{len(loader)}, eval {eval_id + 1}/{num_evals}")
                outputs, _traj = model.sample(batch, step_lr=1e-5, diff_steps=int(diff_steps))
                frac = outputs["frac_coords"].detach().cpu()
                types = outputs["atom_types"].detach().cpu()
                nums = outputs["num_atoms"].detach().cpu()
                out_lengths, out_angles = lattices_to_params_shape(outputs["lattices"].detach().cpu())
                runtime_success += batch_size_actual
                rows, stats = split_flattened_outputs(
                    frac.tolist(),
                    types.tolist(),
                    nums.tolist(),
                    out_lengths.tolist(),
                    out_angles.tolist(),
                    batch_records,
                    eval_id=eval_id,
                    stage2_seed=stage2_seed,
                    min_distance_threshold=min_distance_threshold,
                )
                refined_rows.extend(rows)
                validity_runtime += int(stats["runtime_validity_gate_pass"])
                validity_physical += int(stats["physical_validity_gate_pass_lite"])
                hard_failures += int(stats["min_distance_hard_failure_count"])
                min_distances.extend(stats["min_distances"])
                all_refined_frac[eval_id].extend(frac.tolist())
                all_refined_types[eval_id].extend(types.tolist())
                all_refined_nums[eval_id].extend(nums.tolist())
                all_refined_lengths[eval_id].extend(out_lengths.tolist())
                all_refined_angles[eval_id].extend(out_angles.tolist())

    coarse_frac = []
    coarse_types = []
    coarse_lengths = []
    coarse_angles = []
    coarse_nums = []
    for record in records:
        coarse_frac.extend(jsonable(record["x_coord"]))
        coarse_types.extend(jsonable(record["a_type"]))
        coarse_lengths.append(jsonable(record["length"])[0])
        coarse_angles.append(jsonable(record["angle"])[0])
        coarse_nums.append(int(record["n_atom"]))
    diffusion_payload = {
        "schema_version": STAGE2_DIFFUSION_SCHEMA,
        "sample_ids": [record.get("sample_id") for record in records],
        "raw_generation_ids": [record.get("raw_generation_id", record.get("sample_id")) for record in records],
        "eval_ids": list(range(int(num_evals))),
        "atom_starts": atom_starts,
        "atom_ends": atom_ends,
        "input_data_dict_hashes": [record.get("input_data_dict_hash") for record in records],
        "coarse_frac_coords": coarse_frac,
        "coarse_lengths": coarse_lengths,
        "coarse_angles": coarse_angles,
        "refined_frac_coords": all_refined_frac,
        "refined_lengths": all_refined_lengths,
        "refined_angles": all_refined_angles,
        "atom_types": all_refined_types,
        "num_atoms": all_refined_nums,
    }
    runtime_denominator = max(1, len(records) * int(num_evals))
    run_metrics = {
        "num_batches": len(batch_sizes),
        "last_batch_size": batch_sizes[-1] if batch_sizes else 0,
        "num_diffusion_runtime_success": runtime_success,
        "num_refined_structure_build_success": validity_runtime,
        "runtime_validity_gate_pass_rate": safe_rate(validity_runtime, runtime_denominator),
        "physical_validity_gate_pass_rate_lite": safe_rate(validity_physical, runtime_denominator),
        "min_distance_threshold": float(min_distance_threshold),
        "min_distance_hard_failure_count": hard_failures,
        "min_distance_hard_failure_rate": safe_rate(hard_failures, runtime_denominator),
        "final_stability_proxy_available": "not_evaluated_by_design",
        "final_utility_computable": "not_evaluated_by_design",
    }
    run_metrics.update(summarize_min_distances(min_distances))
    return diffusion_payload, refined_rows, run_metrics


def write_run_type_decision(output_dir: Path, tested: Dict[str, str]) -> Dict[str, Any]:
    """代码：write_run_type_decision，功能：把 run_type smoke 结果写成正式 run 可读取的机器记录。"""

    chosen = None
    for candidate in ["sample", "train"]:
        if tested.get(candidate) == "pass":
            chosen = candidate
            break
    if chosen is None:
        chosen = next((key for key, value in tested.items() if value == "pass"), None)
    decision = {
        "chosen_run_type": chosen,
        "tested": tested,
        "reason": "first smoke-passing run_type is used for formal run-stage2" if chosen else "no run_type passed smoke",
    }
    json_dump(Path(output_dir) / "run_type_decision.json", decision)
    if chosen is None:
        raise RuntimeError(f"No run_type passed smoke: {tested}")
    return decision


def command_run_stage2(args: argparse.Namespace) -> None:
    """代码：command_run_stage2，功能：读取 funnel 产物，只对 Stage2 interface success 样本跑 Diffusion refine。"""

    apply_gpu_env(args.gpu)
    import torch

    if int(args.diff_steps) > int(args.timesteps):
        raise ValueError("--diff-steps cannot exceed --timesteps")
    seed_info = set_all_seeds(args.stage2_seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    success_marker = output_dir / "_SUCCESS.json"
    success_marker.unlink(missing_ok=True)
    checkpoint = resolve_checkpoint(Path(args.stage2_checkpoint or args.chkpt_name))
    checkpoint_sha = sha256_file_cached(checkpoint)
    records, data_metadata = load_stage2_records(
        Path(args.stage2_data_dicts_pt),
        args.num_stage2_samples,
        sort_before_limit=args.sort_by_sample_id_before_limit,
    )
    funnel_metrics = json_load(Path(args.funnel_metrics_json))

    if args.run_type_smoke:
        tested: Dict[str, str] = {}
        for run_type in args.run_type_smoke:
            try:
                smoke_records = records[: int(args.num_stage2_samples or 2)]
                run_diffusion_for_records(
                    records=smoke_records,
                    checkpoint=checkpoint,
                    run_type=run_type,
                    timesteps=args.timesteps,
                    diff_steps=args.diff_steps,
                    batch_size=args.stage2_batch_size,
                    num_evals=1,
                    stage2_seed=args.stage2_seed,
                    min_distance_threshold=args.min_distance_threshold,
                )
                tested[run_type] = "pass"
            except Exception as exc:
                tested[run_type] = f"fail: {exc}"
        decision = write_run_type_decision(output_dir, tested)
        run_type = decision["chosen_run_type"]
        run_type_source = "run_type_smoke"
    elif args.run_type_decision_json:
        decision = json_load(Path(args.run_type_decision_json))
        run_type = str(decision["chosen_run_type"])
        run_type_source = str(args.run_type_decision_json)
    else:
        run_type = str(args.run_type)
        run_type_source = "cli"

    start = time.time()
    try:
        diffusion_payload, refined_rows, run_metrics = run_diffusion_for_records(
            records=records,
            checkpoint=checkpoint,
            run_type=run_type,
            timesteps=args.timesteps,
            diff_steps=args.diff_steps,
            batch_size=args.stage2_batch_size,
            num_evals=args.num_evals,
            stage2_seed=args.stage2_seed,
            min_distance_threshold=args.min_distance_threshold,
        )
        diffusion_runtime_error = None
    except Exception as exc:
        diffusion_payload = {"schema_version": STAGE2_DIFFUSION_SCHEMA, "error": str(exc)}
        refined_rows = []
        run_metrics = {"num_diffusion_runtime_success": 0, "diffusion_runtime_error": str(exc)}
        diffusion_runtime_error = exc
    torch.save(diffusion_payload, output_dir / "stage2_diffusion.pt")
    write_jsonl(output_dir / "refined_structures.jsonl", refined_rows)
    raw_denominator = int(funnel_metrics.get("num_raw_generation", 0))
    interface_denominator = int(funnel_metrics.get("num_stage2_interface_success", len(records)))
    metrics = {
        "command": "run-stage2",
        "schema_version": STAGE2_DIFFUSION_SCHEMA,
        "num_sent_to_diffusion": len(records),
        "num_evals": int(args.num_evals),
        "stage2_seed": int(args.stage2_seed),
        "seed_info": seed_info,
        "stage2_batch_size": int(args.stage2_batch_size),
        "shuffle": False,
        "drop_last": False,
        "diff_steps": int(args.diff_steps),
        "timesteps": int(args.timesteps),
        "run_type": run_type,
        "run_type_source": run_type_source,
        "stage2_checkpoint_arg": args.stage2_checkpoint or args.chkpt_name,
        "resolved_checkpoint_file": str(checkpoint),
        "stage2_checkpoint_sha256": checkpoint_sha,
        "stage2_data_dicts_pt": str(args.stage2_data_dicts_pt),
        "funnel_metrics_json": str(args.funnel_metrics_json),
        "data_metadata": data_metadata,
        "elapsed_seconds": time.time() - start,
        "package_versions": package_versions(),
    }
    metrics.update(run_metrics)
    metrics["diffusion_success_over_raw"] = safe_rate(int(run_metrics.get("num_diffusion_runtime_success", 0)), raw_denominator)
    metrics["diffusion_success_over_interface"] = safe_rate(
        int(run_metrics.get("num_diffusion_runtime_success", 0)), interface_denominator
    )
    json_dump(output_dir / "stage2_metrics.json", metrics)
    if diffusion_runtime_error is not None:
        raise diffusion_runtime_error
    json_dump(
        success_marker,
        {
            "status": "success",
            "num_sent_to_diffusion": len(records),
            "num_diffusion_runtime_success": int(run_metrics["num_diffusion_runtime_success"]),
            "diff_steps": int(args.diff_steps),
            "timesteps": int(args.timesteps),
            "stage2_metrics_sha256": sha256_file(output_dir / "stage2_metrics.json"),
        },
    )


def add_sample_raw_parser(subparsers: Any) -> None:
    """代码：add_sample_raw_parser，功能：注册 sample-raw 命令行参数。"""

    parser = subparsers.add_parser("sample-raw")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--sft-meta", required=True)
    parser.add_argument("--bin-config", required=True)
    parser.add_argument("--parser-contract", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--temperatures", nargs="+", type=float, required=True)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--llm-batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--require-stage2-eligible",
        action="store_true",
        help=(
            "Keep generating until --num-samples records pass extraction, parser, Decompiler, "
            "CrystalNN, Stage2-domain, and PyG diffusion-input checks. Legacy raw sampling is unchanged when omitted."
        ),
    )
    parser.add_argument(
        "--max-generation-attempts",
        type=int,
        default=None,
        help="Required with --require-stage2-eligible; fail closed rather than loop forever if the target cannot be reached.",
    )
    parser.add_argument("--min-atomic-number", type=int, default=1)
    parser.add_argument("--max-atomic-number-exclusive", type=int, default=100)
    parser.add_argument("--min-natoms", type=int, default=1)
    parser.add_argument("--max-natoms", type=int, default=None)
    parser.add_argument(
        "--sample-index-start",
        type=int,
        default=0,
        help="Zero-based inclusive logical sample index; indexed multi-GPU children use disjoint ranges.",
    )
    parser.add_argument(
        "--sample-index-end",
        type=int,
        default=None,
        help="Zero-based exclusive logical sample index; defaults to --num-samples.",
    )
    parser.add_argument(
        "--per-sample-seed",
        action="store_true",
        help=(
            "Derive each sample RNG state from (--seed, temperature, global sample index). "
            "Required for --gpu with multiple ids and leaves the legacy single-GPU RNG path unchanged by default."
        ),
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stop-at-end-tag", action="store_true")
    parser.add_argument(
        "--decode-mode",
        choices=DECODE_MODES,
        default="d7",
        help="Decoding path: d7 is unconstrained (default); dynamic-v4 enables the G2_V4 grammar constraint.",
    )
    parser.add_argument("--constraint-top-k", type=int, default=512)
    parser.add_argument(
        "--paired-constraint-replay",
        action="store_true",
        help="Audit K64 versus K512 on every step using the same prefix and raw logits; use for the fixed 100-trace replay runs.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["auto", "eager", "sdpa", "flash_attention_2"],
        default="auto",
        help="Attention backend for model loading; auto keeps the Transformers default.",
    )
    parser.set_defaults(func=command_sample_raw)


def add_eval_funnel_parser(subparsers: Any) -> None:
    """代码：add_eval_funnel_parser，功能：注册 eval-funnel 命令行参数。"""

    parser = subparsers.add_parser("eval-funnel")
    parser.add_argument("--raw-generations-jsonl", required=True)
    parser.add_argument("--sft-meta", required=True)
    parser.add_argument("--bin-config", required=True)
    parser.add_argument("--parser-contract", required=True)
    parser.add_argument("--reference-train-jsonl", required=True)
    parser.add_argument("--reference-val-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-atomic-number", type=int, default=1)
    parser.add_argument("--max-atomic-number-exclusive", type=int, default=100)
    parser.add_argument("--min-natoms", type=int, default=1)
    parser.add_argument("--max-natoms", type=int, default=None)
    parser.add_argument("--allow-multiple-start-use-first", action="store_true")
    parser.add_argument(
        "--require-diffusion-dataset-ready",
        action="store_true",
        help="Also verify that each successful Stage2 data_dict converts to the exact PyG Dataset item consumed by Diffusion.",
    )
    parser.set_defaults(func=command_eval_funnel)


def add_run_stage2_parser(subparsers: Any) -> None:
    """代码：add_run_stage2_parser，功能：注册 run-stage2 命令行参数。"""

    parser = subparsers.add_parser("run-stage2")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--stage2-data-dicts-pt", required=True)
    parser.add_argument("--funnel-metrics-json", required=True)
    parser.add_argument("--stage2-checkpoint", default=None)
    parser.add_argument("--chkpt-name", dest="chkpt_name", default=None)
    parser.add_argument("--chkpt_name", dest="chkpt_name", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-type", default="sample")
    parser.add_argument("--run-type-decision-json", default=None)
    parser.add_argument("--run-type-smoke", nargs="*", default=None)
    parser.add_argument("--num-stage2-samples", type=int, default=None)
    parser.add_argument("--sort-by-sample-id-before-limit", action="store_true")
    parser.add_argument("--stage2-batch-size", type=int, default=32)
    parser.add_argument("--diff-steps", type=int, default=800)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--stage2-seed", type=int, default=0)
    parser.add_argument("--num-evals", type=int, default=1)
    parser.add_argument("--min-distance-threshold", type=float, default=DEFAULT_MIN_DISTANCE_THRESHOLD)
    parser.set_defaults(func=command_run_stage2)


def build_parser() -> argparse.ArgumentParser:
    """代码：build_parser，功能：构建三个子命令的 CLI。"""

    parser = argparse.ArgumentParser(description="ScafVPA SFT LLM generation funnel and Stage2 closed loop")
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_sample_raw_parser(subparsers)
    add_eval_funnel_parser(subparsers)
    add_run_stage2_parser(subparsers)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """代码：main，功能：解析 CLI 并分发到 sample-raw、eval-funnel 或 run-stage2。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "command", None) == "run-stage2" and not (args.stage2_checkpoint or args.chkpt_name):
        raise ValueError("run-stage2 requires --stage2-checkpoint or --chkpt-name")
    args.func(args)


if __name__ == "__main__":
    main()
