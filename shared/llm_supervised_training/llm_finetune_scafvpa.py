# -*- coding: utf-8 -*-
"""ScafVPA compact scaffold LoRA SFT and Stage2 sampling entrypoint.

代码：llm_finetune_scafvpa.py，功能：把 compact all-atom scaffold token_text 准备为 SFT 数据、
LoRA 微调 LLaMA2-7B、采样 scaffold，并把 Decompiler 输出对接到 CrysLLMGen Stage2 Diffusion。
代码：llm_finetune_scafvpa.py，功能：SFT completion 只来自 token_text，不使用原始 CIF 或 Decompiler 输出 CIF；
prompt 被 mask，只监督 scaffold completion 和 EOS；第一版不做 periodic shift augmentation。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer

IGNORE_INDEX = -100
DEFAULT_PAD_TOKEN = "[PAD]"
PROMPT_VERSION = "scafvpa_compact_unconditional_v1"
EXPECTED_GRAMMAR_VERSION = "scaffold_grammar_v2_compact_text"
MAX_NEW_TOKENS_MARGIN = 64
BOUNDARY_TOKENS = ["<crystal>", "</crystal>"]


def parse_gpu_ids(value: str) -> List[int]:
    """代码：parse_gpu_ids，功能：把 --gpu 0,1,2 解析为整数列表，并拒绝空字段。"""

    if value is None or not str(value).strip():
        raise ValueError("--gpu is required and cannot be empty")
    parts = str(value).split(",")
    if any(part.strip() == "" for part in parts):
        raise ValueError(f"Invalid --gpu value {value!r}")
    return [int(part.strip()) for part in parts]


def apply_gpu_env(gpu_value: str) -> None:
    """代码：apply_gpu_env，功能：在加载 torch/transformers 前设置 CUDA_VISIBLE_DEVICES。"""

    parse_gpu_ids(gpu_value)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_value)


def sha256_text(text: str) -> str:
    """代码：sha256_text，功能：计算 prompt/completion 文本的 sha256，用于训练数据版本冻结。"""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """代码：sha256_file，功能：计算 bin_config 文件 sha256，防止训练与 Decompiler 配置混用。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_load(path: Path) -> Dict[str, Any]:
    """代码：json_load，功能：读取 UTF-8 JSON 文件。"""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def json_dump(path: Path, data: Dict[str, Any]) -> None:
    """代码：json_dump，功能：写入格式化 JSON，便于实验审计。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(data), handle, ensure_ascii=False, indent=2, sort_keys=True)


def to_jsonable(value: Any) -> Any:
    """代码：to_jsonable，功能：把 Path/function/numpy/torch 等对象转换为 JSON 可保存类型。"""

    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return getattr(value, "__name__", repr(value))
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
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    """代码：read_jsonl，功能：逐行读取 JSONL，避免一次性把大训练集读入中间字符串。"""

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number} is not valid JSON") from exc


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """代码：write_jsonl，功能：逐行写 JSONL，并保证父目录存在。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def render_prompt_template(bin_config: Dict[str, Any]) -> str:
    """代码：render_prompt_template，功能：从 bin_config 自动渲染 prompt 中的合法范围说明。"""

    coord_max = int(bin_config["coord_bins"]) - 1
    ratio_max = int(bin_config["ratio_bins"]) - 1
    volume_max = int(bin_config["volume_bins"]) - 1
    return "\n".join(
        [
            "Below is a compact scaffold representation for an MP20 crystal.",
            "Generate exactly one valid compact scaffold text.",
            "Use this field order: start tag is <crystal>; formula; natoms; counts; sg_audit; vol_bin; ratio_ba_bin; ratio_ca_bin; angles; sites; end tag is </crystal>.",
            "Each count row is written as Element count. Each site row is written as Element xbin ybin zbin.",
            f"Rules: coord bins are integers in [0,{coord_max}]; vol_bin is in [0,{volume_max}]; ratio_ba_bin and ratio_ca_bin are in [0,{ratio_max}].",
            "Angles are integer degrees in [1,179]. The number of site rows must equal natoms, and site element counts must match the counts block.",
            "Output only the scaffold text.",
        ]
    )


def _token_ids(tokenizer: Any, text: str) -> List[int]:
    """代码：_token_ids，功能：兼容 Hugging Face tokenizer 返回对象或 dict 的 input_ids 读取方式。"""

    encoded = tokenizer(text, add_special_tokens=False)
    if isinstance(encoded, dict):
        return list(encoded["input_ids"])
    return list(encoded.input_ids)


def build_supervised_example(
    prompt: str,
    completion: str,
    tokenizer: Any,
    first_token_loss_weight: float = 1.0,
) -> Dict[str, List[Any]]:
    """代码：build_supervised_example，功能：构造 BOS + prompt\\n + completion + EOS 的 input_ids/labels。

    代码：build_supervised_example，功能：labels 中 BOS 与 prompt_ids 全部是 -100，只让 completion_ids 与 EOS
    参与监督，避免固定 instruction 模板主导 loss。
    """

    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer.eos_token_id is required for ScafVPA SFT")
    if float(first_token_loss_weight) < 1.0:
        raise ValueError("first_token_loss_weight must be at least 1.0")
    prompt_ids = _token_ids(tokenizer, prompt.rstrip() + "\n")
    completion_ids = _token_ids(tokenizer, completion)
    if not completion_ids:
        raise ValueError("completion tokenization is empty")
    input_ids: List[int] = []
    labels: List[int] = []
    loss_weights: List[float] = []
    if getattr(tokenizer, "bos_token_id", None) is not None:
        input_ids.append(int(tokenizer.bos_token_id))
        labels.append(IGNORE_INDEX)
        loss_weights.append(0.0)
    input_ids.extend(prompt_ids)
    labels.extend([IGNORE_INDEX] * len(prompt_ids))
    loss_weights.extend([0.0] * len(prompt_ids))
    input_ids.extend(completion_ids)
    labels.extend(completion_ids)
    loss_weights.extend([float(first_token_loss_weight)] + [1.0] * (len(completion_ids) - 1))
    input_ids.append(int(tokenizer.eos_token_id))
    labels.append(int(tokenizer.eos_token_id))
    loss_weights.append(1.0)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "loss_weights": loss_weights,
        "num_supervised_tokens": len(completion_ids) + 1,
    }


class ScaffoldDataset:
    """代码：ScaffoldDataset，功能：读取 prepare-sft 输出 JSONL，并在 __getitem__ 中完成 prompt mask。"""

    def __init__(self, jsonl_path: Path, tokenizer: Any, max_length: int, first_token_loss_weight: float = 1.0):
        self.jsonl_path = Path(jsonl_path)
        self.rows = list(read_jsonl(self.jsonl_path))
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.first_token_loss_weight = float(first_token_loss_weight)
        self.supervised_tokens = 0
        for row in self.rows:
            example = build_supervised_example(
                row["prompt"],
                row["completion"],
                self.tokenizer,
                self.first_token_loss_weight,
            )
            if len(example["input_ids"]) > self.max_length:
                raise ValueError(
                    f"{self.jsonl_path} sample {row.get('id')} length {len(example['input_ids'])} exceeds max_length={self.max_length}; "
                    "ScafVPA forbids silent truncation because truncated scaffold breaks </crystal>/counts/sites closure."
                )
            self.supervised_tokens += int(example["num_supervised_tokens"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        import torch

        row = self.rows[index]
        example = build_supervised_example(
            row["prompt"],
            row["completion"],
            self.tokenizer,
            self.first_token_loss_weight,
        )
        return {
            "input_ids": torch.tensor(example["input_ids"], dtype=torch.long),
            "labels": torch.tensor(example["labels"], dtype=torch.long),
            "loss_weights": torch.tensor(example["loss_weights"], dtype=torch.float32),
            "num_supervised_tokens": torch.tensor(example["num_supervised_tokens"], dtype=torch.long),
        }


class DataCollatorForScaffoldSFT:
    """代码：DataCollatorForScaffoldSFT，功能：input_ids 用 pad_token padding，labels 用 -100 padding。"""

    def __init__(self, tokenizer: Any):
        if tokenizer.pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id is required before building the collator")
        self.tokenizer = tokenizer

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        import torch

        input_ids = [item["input_ids"] for item in instances]
        labels = [item["labels"] for item in instances]
        loss_weights = [item["loss_weights"] for item in instances]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=int(self.tokenizer.pad_token_id)
        )
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        loss_weights = torch.nn.utils.rnn.pad_sequence(loss_weights, batch_first=True, padding_value=0.0)
        attention_mask = input_ids.ne(int(self.tokenizer.pad_token_id))
        num_supervised_tokens = torch.stack([item["num_supervised_tokens"] for item in instances]).sum()
        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss_weights": loss_weights,
            "attention_mask": attention_mask,
            "num_supervised_tokens": num_supervised_tokens,
        }


def compute_weighted_causal_loss(logits: Any, labels: Any, loss_weights: Any) -> Any:
    """Compute completion-only causal loss with an explicit first-token weight."""

    import torch

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_weights = loss_weights[..., 1:].contiguous()
    token_loss = torch.nn.functional.cross_entropy(
        shift_logits.float().view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view_as(shift_labels)
    valid_weights = shift_weights * shift_labels.ne(IGNORE_INDEX).to(shift_weights.dtype)
    return (token_loss * valid_weights).sum() / valid_weights.sum().clamp_min(1.0)


def extract_first_scaffold(text: str, *, allow_multiple_start_use_first: bool = False) -> str:
    """代码：extract_first_scaffold，功能：只从生成文本中抽取 scaffold，并严格区分缺失/多起始标签。"""

    start_count = text.count("<crystal>")
    if start_count == 0:
        raise ValueError("missing_start")
    if start_count > 1 and not allow_multiple_start_use_first:
        raise ValueError("multiple_start")
    start = text.find("<crystal>")
    end = text.find("</crystal>", start)
    if end == -1:
        raise ValueError("missing_end")
    return text[start : end + len("</crystal>")]


def classify_trailing_text(text: str, scaffold_text: str) -> bool:
    """代码：classify_trailing_text，功能：判断结束标签后是否继续生成了非空解释文本。"""

    end = text.find(scaffold_text) + len(scaffold_text)
    return bool(text[end:].strip())


def decode_generated_only(output_ids: Any, input_length: int, tokenizer: Any) -> str:
    """代码：decode_generated_only，功能：用 token 级切片去掉 prompt，不做字符串 replace。"""

    try:
        sliced = output_ids[input_length:]
        if hasattr(sliced, "detach"):
            sliced = sliced.detach().cpu().tolist()
    except TypeError:
        sliced = list(output_ids)[input_length:]
    return tokenizer.decode(sliced, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def normalize_completion_from_parsed(parsed: Dict[str, Any]) -> str:
    """代码：normalize_completion_from_parsed，功能：用 parser 规范化换行、空行和尾部空格，不添加 EOS。"""

    return "\n".join(parsed["scaffold_lines"])


def length_stats_for_rows(rows: List[Dict[str, Any]], tokenizer: Any) -> Dict[str, Any]:
    """代码：length_stats_for_rows，功能：分开统计 prompt/completion/总 token 长度，供 max_length 与采样长度使用。"""

    prompt_lengths: List[int] = []
    completion_lengths: List[int] = []
    total_lengths: List[int] = []
    for row in rows:
        prompt_ids = _token_ids(tokenizer, row["prompt"].rstrip() + "\n")
        completion_ids = _token_ids(tokenizer, row["completion"])
        total = len(prompt_ids) + len(completion_ids) + 1
        if getattr(tokenizer, "bos_token_id", None) is not None:
            total += 1
        prompt_lengths.append(len(prompt_ids))
        completion_lengths.append(len(completion_ids))
        total_lengths.append(total)
    return {
        "prompt_tokens": summarize_ints(prompt_lengths),
        "completion_tokens": summarize_ints(completion_lengths),
        "total_tokens_with_bos_eos": summarize_ints(total_lengths),
        "max_completion_tokens": max(completion_lengths) if completion_lengths else 0,
        "max_total_tokens": max(total_lengths) if total_lengths else 0,
    }


def summarize_ints(values: List[int]) -> Dict[str, Any]:
    """代码：summarize_ints，功能：给 token/natom 统计生成可读摘要。"""

    if not values:
        return {"count": 0, "min": None, "p50": None, "p90": None, "p99": None, "max": None}
    ordered = sorted(values)

    def pick(q: float) -> int:
        return ordered[int((len(ordered) - 1) * q)]

    return {"count": len(values), "min": ordered[0], "p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": ordered[-1]}


def load_tokenizer(tokenizer_path: str, *, padding_side: str = "right") -> Any:
    """加载 Transformers 5 TokenizersBackend，并允许 SFT 流程显式添加持久化 token。"""

    tokenizer, _provenance = load_scafvpa_tokenizer(
        tokenizer_path,
        padding_side=padding_side,
        require_persisted_special_tokens=False,
    )
    return tokenizer


def ensure_boundary_tokens(tokenizer: Any) -> Dict[str, Any]:
    """Add the two scaffold delimiters as ordinary, visible tokenizer entries."""

    tokenizer.add_tokens(BOUNDARY_TOKENS, special_tokens=False)
    token_ids = [int(tokenizer.convert_tokens_to_ids(token)) for token in BOUNDARY_TOKENS]
    if any(token_id == tokenizer.unk_token_id for token_id in token_ids):
        raise ValueError("Boundary token mapped to UNK")
    for token, token_id in zip(BOUNDARY_TOKENS, token_ids):
        if tokenizer.encode(token, add_special_tokens=False) != [token_id]:
            raise ValueError(f"Boundary token is not atomic: {token}")
        if tokenizer.decode([token_id], skip_special_tokens=True) != token:
            raise ValueError(f"Boundary token disappears during decode: {token}")
    return {
        "tokens": list(BOUNDARY_TOKENS),
        "token_ids": token_ids,
        "tokenizer_length": len(tokenizer),
    }


def validate_boundary_token_info(tokenizer: Any, boundary_info: Dict[str, Any]) -> None:
    """Verify a persisted D7 tokenizer still exposes the same visible atomic delimiters."""

    tokens = boundary_info.get("tokens")
    token_ids = boundary_info.get("token_ids")
    if tokens != BOUNDARY_TOKENS or not isinstance(token_ids, list) or len(token_ids) != len(BOUNDARY_TOKENS):
        raise ValueError("Invalid boundary_token_info in SFT metadata")
    for token, expected_id in zip(tokens, token_ids):
        actual_id = int(tokenizer.convert_tokens_to_ids(token))
        if actual_id != int(expected_id):
            raise ValueError(f"Boundary token id mismatch for {token}: {actual_id} != {expected_id}")
        if tokenizer.encode(token, add_special_tokens=False) != [actual_id]:
            raise ValueError(f"Boundary token is not atomic: {token}")
        if tokenizer.decode([actual_id], skip_special_tokens=True) != token:
            raise ValueError(f"Boundary token disappears during decode: {token}")


def ensure_pad_token(tokenizer: Any) -> int:
    """Add the one persisted PAD token before saving the D7 tokenizer contract."""

    if tokenizer.pad_token is not None:
        return 0
    return int(tokenizer.add_special_tokens({"pad_token": DEFAULT_PAD_TOKEN}))


def ensure_pad_token_and_resize(tokenizer: Any, model: Any) -> int:
    """代码：ensure_pad_token_and_resize，功能：优先添加独立 [PAD]，resize 后再注入 LoRA。"""

    added = ensure_pad_token(tokenizer)
    model.resize_token_embeddings(len(tokenizer))
    return added


def lora_targets_for_preset(preset: str) -> List[str]:
    """代码：lora_targets_for_preset，功能：把实验 preset 映射为 PEFT target_modules。"""

    if preset == "attn":
        return ["q_proj", "v_proj"]
    if preset == "all-linear":
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    raise ValueError(f"Unknown LoRA preset: {preset}")


def validate_lora_targets(model: Any, targets: Sequence[str]) -> None:
    """代码：validate_lora_targets，功能：启动前确认 target module 名称确实存在，避免 LoRA 静默漏注入。"""

    module_leaf_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    missing = [target for target in targets if target not in module_leaf_names]
    if missing:
        candidates = sorted(
            name for name, module in model.named_modules() if module.__class__.__name__.lower().find("linear") >= 0
        )
        preview = "\n".join(candidates[:80])
        raise ValueError(f"Missing LoRA target modules {missing}. Candidate Linear modules:\n{preview}")


def build_training_arguments_kwargs(args: argparse.Namespace, run_output_dir: Path, training_arguments_cls: Any) -> Dict[str, Any]:
    """代码：build_training_arguments_kwargs，功能：按当前 transformers 版本生成 TrainingArguments 参数。

    代码：build_training_arguments_kwargs，功能：Transformers 4.x 使用 evaluation_strategy，
    Transformers 5.x 使用 eval_strategy；这里用函数签名检测，避免服务器版本升级后再次因为参数名报错。
    """

    signature = inspect.signature(training_arguments_cls.__init__)
    accepted = set(signature.parameters)
    kwargs: Dict[str, Any] = {
        "output_dir": str(run_output_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.num_epochs,
        "learning_rate": args.lr,
        "lr_scheduler_type": args.lr_scheduler,
        "warmup_steps": args.num_warmup_steps,
        "fp16": args.fp16,
        "bf16": args.bf16,
        "logging_steps": args.logging_steps,
        "eval_steps": args.eval_freq,
        "save_steps": args.save_freq,
        "save_total_limit": args.save_total_limit,
        "report_to": [],
        "remove_unused_columns": False,
    }
    if "eval_strategy" in accepted:
        kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in accepted:
        kwargs["evaluation_strategy"] = "steps"
    else:
        raise TypeError("Current transformers TrainingArguments supports neither eval_strategy nor evaluation_strategy")
    if "save_strategy" in accepted:
        kwargs["save_strategy"] = "steps"
    if "logging_strategy" in accepted:
        kwargs["logging_strategy"] = "steps"
    if "seed" in accepted:
        kwargs["seed"] = int(args.seed)
    if "data_seed" in accepted:
        kwargs["data_seed"] = int(args.data_seed)
    return {key: value for key, value in kwargs.items() if key in accepted}


def build_milestone_checkpoint_callback(milestones: Sequence[int], save_at_each_epoch_end: bool) -> Any:
    """Return a Trainer callback without importing transformers before CUDA selection."""

    from transformers import TrainerCallback

    class MilestoneCheckpointCallback(TrainerCallback):
        def __init__(self, steps: Sequence[int], save_at_epoch_end: bool):
            self.milestones = {int(step) for step in steps if int(step) > 0}
            self.save_at_epoch_end = bool(save_at_epoch_end)

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if int(state.global_step) in self.milestones:
                control.should_save = True
                control.should_evaluate = True
            return control

        def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if self.save_at_epoch_end:
                control.should_save = True
                control.should_evaluate = True
            return control

    return MilestoneCheckpointCallback(milestones, save_at_each_epoch_end)


def build_trainer_tokenizer_kwargs(trainer_cls: Any, tokenizer: Any) -> Dict[str, Any]:
    """代码：build_trainer_tokenizer_kwargs，功能：兼容 Trainer(tokenizer=...) 与 Trainer(processing_class=...)。"""

    signature = inspect.signature(trainer_cls.__init__)
    accepted = set(signature.parameters)
    if "processing_class" in accepted:
        return {"processing_class": tokenizer}
    if "tokenizer" in accepted:
        return {"tokenizer": tokenizer}
    return {}


def stabilize_precision_args(args: argparse.Namespace, torch_module: Any) -> str:
    """代码：stabilize_precision_args，功能：在支持 BF16 的 GPU 上避免 LLaMA FP16 forward 溢出。

    代码：stabilize_precision_args，功能：用户命令仍可写 --fp16；如果当前 CUDA GPU 支持 BF16，
    脚本会自动切换为 bf16 训练，并在日志中打印实际精度，避免第一步 loss 变成 inf/nan。
    """

    requested = "bf16" if args.bf16 else ("fp16" if args.fp16 else "fp32")
    bf16_supported = bool(
        torch_module.cuda.is_available()
        and hasattr(torch_module.cuda, "is_bf16_supported")
        and torch_module.cuda.is_bf16_supported()
    )
    if args.fp16 and not args.bf16 and bf16_supported:
        print(
            "precision_auto_switch: requested fp16 but CUDA reports bf16 support; "
            "using bf16 for LLaMA SFT numerical stability."
        )
        args.fp16 = False
        args.bf16 = True
        return "bf16(auto_from_fp16)"
    if args.fp16 and not bf16_supported:
        print(
            "precision_warning: requested fp16 and bf16 is not reported as supported; "
            "if non-finite loss appears, rerun with --batch-size 1 or a BF16-capable GPU."
        )
    return requested


def validate_sft_rows_against_meta(rows: Iterable[Dict[str, Any]], meta: Dict[str, Any], path: Path) -> None:
    """代码：validate_sft_rows_against_meta，功能：训练启动时冻结 prompt/bin/grammar 版本，发现混用直接停止。"""

    expected_prompt_version = meta["prompt_version"]
    expected_prompt_sha = meta["prompt_sha256"]
    expected_grammar = meta["grammar_version"]
    expected_bin_sha = meta["bin_config_sha256"]
    for line_index, row in enumerate(rows, start=1):
        checks = {
            "prompt_version": expected_prompt_version,
            "prompt_sha256": expected_prompt_sha,
            "grammar_version": expected_grammar,
            "bin_config_sha256": expected_bin_sha,
        }
        for key, expected in checks.items():
            if row.get(key) != expected:
                raise ValueError(f"{path}:{line_index} has {key}={row.get(key)!r}, expected {expected!r}")
        if sha256_text(row["prompt"]) != expected_prompt_sha:
            raise ValueError(f"{path}:{line_index} prompt text does not match prompt_sha256")


def prepare_one_split(
    *,
    split_name: str,
    input_jsonl: Path,
    output_jsonl: Path,
    rejected_jsonl: Path,
    prompt: str,
    prompt_sha: str,
    bin_config: Dict[str, Any],
    bin_config_path: Path,
    bin_config_sha: str,
) -> Tuple[List[Dict[str, Any]], Counter, int]:
    """代码：prepare_one_split，功能：把原始 compact scaffold JSONL 转为 prompt/completion SFT JSONL。"""

    from shared.scaffold_decompiler.Decompiler import DecompileError, parse_compact_scaffold_row, validate_compact_bins, validate_compact_elements

    rows_out: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    reasons: Counter = Counter()
    input_count = 0
    for input_count, row in enumerate(read_jsonl(input_jsonl), start=1):
        row_id = row.get("material_id") or row.get("id") or f"{split_name}_{input_count}"
        try:
            if row.get("grammar_version") != EXPECTED_GRAMMAR_VERSION:
                raise ValueError(f"unexpected_grammar_version:{row.get('grammar_version')}")
            token_text = row.get("token_text")
            if not isinstance(token_text, str) or not token_text.strip().startswith("<crystal>"):
                raise ValueError("not_compact_scaffold_text")
            parsed = parse_compact_scaffold_row(row)
            validate_compact_elements(parsed)
            validate_compact_bins(parsed, bin_config)
            completion = normalize_completion_from_parsed(parsed)
            output_row = {
                "id": str(row_id),
                "prompt": prompt,
                "prompt_sha256": prompt_sha,
                "completion": completion,
                "grammar_version": EXPECTED_GRAMMAR_VERSION,
                "prompt_version": PROMPT_VERSION,
                "bin_config_id": str(bin_config.get("bin_config_id") or bin_config.get("config_id") or "unknown"),
                "bin_config_path": str(bin_config_path),
                "bin_config_sha256": bin_config_sha,
                "coord_bins": int(bin_config["coord_bins"]),
                "ratio_bins": int(bin_config["ratio_bins"]),
                "volume_bins": int(bin_config["volume_bins"]),
            }
            rows_out.append(output_row)
        except (DecompileError, ValueError, KeyError) as exc:
            reason = classify_exception(exc)
            reasons[reason] += 1
            rejected.append({"split": split_name, "id": str(row_id), "reason": reason, "error": str(exc), "row": row})
    write_jsonl(output_jsonl, rows_out)
    if rejected:
        rejected_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with rejected_jsonl.open("a", encoding="utf-8") as handle:
            for row in rejected:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return rows_out, reasons, input_count


def command_prepare_sft(args: argparse.Namespace) -> None:
    """代码：command_prepare_sft，功能：prepare-sft 子命令主流程。"""

    tokenizer = load_tokenizer(args.tokenizer_path, padding_side="right")
    tokenizer_path_for_meta = str(args.tokenizer_path)
    boundary_token_info = None
    if args.add_boundary_tokens:
        if not args.output_tokenizer_dir:
            raise ValueError("--output-tokenizer-dir is required with --add-boundary-tokens")
        ensure_pad_token(tokenizer)
        boundary_token_info = ensure_boundary_tokens(tokenizer)
        tokenizer_output_dir = Path(args.output_tokenizer_dir)
        tokenizer.save_pretrained(tokenizer_output_dir)
        tokenizer_path_for_meta = str(tokenizer_output_dir)
    bin_config_path = Path(args.bin_config)
    bin_config = json_load(bin_config_path)
    bin_config_sha = sha256_file(bin_config_path)
    prompt = render_prompt_template(bin_config)
    prompt_sha = sha256_text(prompt)
    rejected_path = Path(args.rejected_jsonl)
    if rejected_path.exists():
        rejected_path.unlink()
    train_rows, train_reasons, train_input = prepare_one_split(
        split_name="train",
        input_jsonl=Path(args.train_scaffold_jsonl),
        output_jsonl=Path(args.output_train_jsonl),
        rejected_jsonl=rejected_path,
        prompt=prompt,
        prompt_sha=prompt_sha,
        bin_config=bin_config,
        bin_config_path=bin_config_path,
        bin_config_sha=bin_config_sha,
    )
    val_rows, val_reasons, val_input = prepare_one_split(
        split_name="val",
        input_jsonl=Path(args.val_scaffold_jsonl),
        output_jsonl=Path(args.output_val_jsonl),
        rejected_jsonl=rejected_path,
        prompt=prompt,
        prompt_sha=prompt_sha,
        bin_config=bin_config,
        bin_config_path=bin_config_path,
        bin_config_sha=bin_config_sha,
    )
    natoms_train = []
    for row in train_rows:
        for line in row["completion"].splitlines():
            if line.startswith("natoms "):
                natoms_train.append(int(line.split()[1]))
                break
    reject_counter = train_reasons + val_reasons
    meta = {
        "schema_version": "scafvpa_sft_meta_v1",
        "prompt_version": PROMPT_VERSION,
        "prompt": prompt,
        "prompt_sha256": prompt_sha,
        "grammar_version": EXPECTED_GRAMMAR_VERSION,
        "bin_config_path": str(bin_config_path),
        "bin_config_sha256": bin_config_sha,
        "bin_config_summary": {
            key: bin_config.get(key)
            for key in [
                "bin_config_id",
                "config_id",
                "coord_bins",
                "ratio_bins",
                "volume_bins",
                "log_ba_min",
                "log_ba_max",
                "log_ca_min",
                "log_ca_max",
                "log_volume_min",
                "log_volume_max",
            ]
        },
        "tokenizer_path": tokenizer_path_for_meta,
        "tokenizer_len": len(tokenizer),
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "boundary_token_info": boundary_token_info,
        "num_input_train": train_input,
        "num_output_train": len(train_rows),
        "num_rejected_train": train_input - len(train_rows),
        "num_input_val": val_input,
        "num_output_val": len(val_rows),
        "num_rejected_val": val_input - len(val_rows),
        "reject_reasons_counter": dict(reject_counter),
        "length_stats_train": length_stats_for_rows(train_rows, tokenizer),
        "length_stats_val": length_stats_for_rows(val_rows, tokenizer),
        "min_natoms_train": min(natoms_train) if natoms_train else None,
        "max_natoms_train": max(natoms_train) if natoms_train else None,
        "natom_histogram_train": {str(k): v for k, v in sorted(Counter(natoms_train).items())},
        "site_order_note": "all-atom rows are compiler-sorted by (atomic_number, xbin, ybin, zbin, original_index), not original model_cell site order",
    }
    json_dump(Path(args.output_meta), meta)


def load_model_for_train(args: argparse.Namespace, run_output_dir: Path, meta: Dict[str, Any]) -> Tuple[Any, Any]:
    """代码：load_model_for_train，功能：加载 tokenizer/base model，resize [PAD]，再注入 LoRA。"""

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    tokenizer_path = args.tokenizer_path or args.base_model_path
    tokenizer = load_tokenizer(tokenizer_path, padding_side="right")
    boundary_token_info = meta.get("boundary_token_info")
    if args.use_boundary_added_tokens:
        if not boundary_token_info:
            raise ValueError("D7 requires boundary_token_info in --sft-meta")
        validate_boundary_token_info(tokenizer, boundary_token_info)
        expected_length = int(meta.get("tokenizer_len", len(tokenizer)))
        if len(tokenizer) != expected_length:
            raise ValueError(f"D7 tokenizer length mismatch: {len(tokenizer)} != {expected_length}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32),
        low_cpu_mem_usage=True,
    )
    ensure_pad_token_and_resize(tokenizer, model)
    tokenizer.save_pretrained(run_output_dir)
    targets = lora_targets_for_preset(args.lora_target_preset)
    if args.use_boundary_added_tokens and "lm_head" not in targets:
        targets = [*targets, "lm_head"]
    validate_lora_targets(model, targets)
    lora_kwargs: Dict[str, Any] = {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": targets,
        "lora_dropout": args.lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    if args.use_boundary_added_tokens:
        if "trainable_token_indices" not in inspect.signature(LoraConfig.__init__).parameters:
            raise RuntimeError("PEFT does not support trainable_token_indices; D7 cannot train boundary embeddings safely")
        embedding_module_names = {
            name for name, _ in model.named_modules()
            if name.split(".")[-1] == "embed_tokens"
        }
        if "model.embed_tokens" not in embedding_module_names:
            raise RuntimeError(
                "D7 expected model.embed_tokens for trainable_token_indices; found "
                f"{sorted(embedding_module_names)}"
            )
        lora_kwargs["trainable_token_indices"] = {"embed_tokens": boundary_token_info["token_ids"]}
    lora_config = LoraConfig(
        **lora_kwargs,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return tokenizer, model


def command_train(args: argparse.Namespace) -> None:
    """代码：command_train，功能：Trainer + PEFT LoRA 的 ScafVPA SFT 训练入口。"""

    apply_gpu_env(args.gpu)
    import torch
    from transformers import Trainer, TrainingArguments
    actual_precision = stabilize_precision_args(args, torch)

    class ScaffoldTrainer(Trainer):
        """代码：ScaffoldTrainer，功能：显式计算 prompt-masked causal LM loss，并避免额外字段传给模型 forward。"""

        def compute_loss(self, model: Any, inputs: Dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
            supervised_tokens = inputs.pop("num_supervised_tokens", None)
            labels = inputs.pop("labels")
            loss_weights = inputs.pop("loss_weights")
            outputs = model(**inputs)
            logits = outputs.logits
            loss = compute_weighted_causal_loss(logits, labels, loss_weights)
            if not torch.isfinite(loss):
                token_count = None
                if supervised_tokens is not None:
                    token_count = int(supervised_tokens.detach().cpu().item())
                raise FloatingPointError(
                    "Non-finite SFT loss detected. "
                    f"num_supervised_tokens={token_count}; "
                    "try --bf16 on BF16-capable GPUs or reduce --batch-size/--lr if this persists."
                )
            return (loss, outputs) if return_outputs else loss

    run_output_dir = Path(args.output_dir) / args.run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)
    meta = json_load(Path(args.sft_meta))
    validate_sft_rows_against_meta(read_jsonl(Path(args.train_jsonl)), meta, Path(args.train_jsonl))
    validate_sft_rows_against_meta(read_jsonl(Path(args.val_jsonl)), meta, Path(args.val_jsonl))
    tokenizer, model = load_model_for_train(args, run_output_dir, meta)
    train_dataset = ScaffoldDataset(
        Path(args.train_jsonl),
        tokenizer,
        args.max_length,
        args.first_token_loss_weight,
    )
    val_dataset = ScaffoldDataset(
        Path(args.val_jsonl),
        tokenizer,
        args.max_length,
        args.first_token_loss_weight,
    )
    data_collator = DataCollatorForScaffoldSFT(tokenizer)
    print(f"train_num_supervised_tokens={train_dataset.supervised_tokens}")
    print(f"val_num_supervised_tokens={val_dataset.supervised_tokens}")
    print(f"actual_precision={actual_precision}")
    training_kwargs = build_training_arguments_kwargs(args, run_output_dir, TrainingArguments)
    print(f"training_arguments_kwargs={training_kwargs}")
    training_args = TrainingArguments(**training_kwargs)
    trainer = ScaffoldTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[
            build_milestone_checkpoint_callback(
                args.checkpoint_milestones,
                args.save_at_each_epoch_end,
            )
        ],
        **build_trainer_tokenizer_kwargs(ScaffoldTrainer, tokenizer),
    )
    trainer.train(resume_from_checkpoint=args.resume_dir)
    trainer.save_model(str(run_output_dir))
    tokenizer.save_pretrained(run_output_dir)
    final_adapter_dir = run_output_dir / "final_adapter"
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(final_adapter_dir)
    shutil.copy2(args.sft_meta, run_output_dir / "scafvpa_sft_meta.json")
    json_dump(
        run_output_dir / "scafvpa_train_config.json",
        {
            "cli_args": vars(args),
            "training_arguments_kwargs": training_kwargs,
            "actual_precision": actual_precision,
            "train_num_supervised_tokens": train_dataset.supervised_tokens,
            "val_num_supervised_tokens": val_dataset.supervised_tokens,
        },
    )


def classify_exception(exc: BaseException) -> str:
    """代码：classify_exception，功能：把 parser/Decompiler/Stage2 异常映射到稳定 failure 类型。"""

    message = str(exc)
    if "missing_start" in message:
        return "missing_start"
    if "missing_end" in message:
        return "missing_end"
    if "multiple_start" in message:
        return "multiple_start"
    if "trailing_text_after_end" in message:
        return "trailing_text_after_end"
    if "bin_out_of_range" in message or "out of range" in message:
        return "bin_out_of_range"
    if "invalid_lattice_geometry" in message or "Invalid lattice angle geometry factor" in message:
        return "invalid_lattice_geometry"
    if "stage2_atomic_number_out_of_range" in message:
        return "stage2_atomic_number_out_of_range"
    if "stage2_natom_out_of_range" in message:
        return "stage2_natom_out_of_range"
    if "invalid_element_symbol" in message:
        return "parser_failed"
    return "decompiler_failed"


def safe_sample_index(sample_id: str) -> int:
    """代码：safe_sample_index，功能：把 sample_id 转为 PyG Data 可保存的整数索引，非数字时用哈希截断。"""

    try:
        return int(sample_id)
    except ValueError:
        return int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8], 16)


def max_new_tokens_from_meta(meta: Dict[str, Any], explicit: Optional[int]) -> int:
    """代码：max_new_tokens_from_meta，功能：默认用 max_completion_tokens + margin，显式传入时强校验。"""

    max_completion = int(meta["length_stats_train"]["max_completion_tokens"])
    minimum = max_completion + MAX_NEW_TOKENS_MARGIN
    if explicit is not None:
        if int(explicit) < minimum:
            raise ValueError(f"--max-new-tokens={explicit} is smaller than max_completion_tokens+margin={minimum}")
        return int(explicit)
    return minimum


def load_lora_model_for_generation(args: argparse.Namespace) -> Tuple[Any, Any]:
    """代码：load_lora_model_for_generation，功能：加载训练 tokenizer，resize base model，再加载 adapter。"""

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    tokenizer = load_tokenizer(args.tokenizer_path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    ensure_pad_token_and_resize(tokenizer, model)
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()
    return tokenizer, model


def validate_stage2_config(stage2_config_path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    """代码：validate_stage2_config，功能：检查 Stage2 checkpoint/config 与 MP20/crystalnn/niggli 路线一致。"""

    if not stage2_config_path.exists():
        raise FileNotFoundError(f"--stage2-config not found: {stage2_config_path}")
    if stage2_config_path.suffix.lower() in {".yml", ".yaml"}:
        import yaml

        with stage2_config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    else:
        config = json_load(stage2_config_path)
    text = json.dumps(config, ensure_ascii=False).lower()
    if "mp20" not in text and "mp_20" not in text:
        raise ValueError("stage2_config must declare MP20/mp_20 route")
    if "crystalnn" not in text:
        raise ValueError("stage2_config must declare graph_method=crystalnn")
    if "niggli" in config and bool(config["niggli"]) is not True:
        raise ValueError("stage2_config niggli must be true")
    if "primitive" in config and bool(config["primitive"]) is not False:
        raise ValueError("stage2_config primitive must be false")
    atom_vocab = config.get("max_atomic_number_exclusive") or config.get("num_atom_types") or config.get("atom_type_dim")
    if atom_vocab is not None and int(atom_vocab) < int(args.max_atomic_number_exclusive):
        raise ValueError("stage2 atom type domain is smaller than --max-atomic-number-exclusive")
    return config


def run_stage2_diffusion(
    *,
    data_dicts: List[Dict[str, Any]],
    chkpt_name: str,
    stage2_config: Dict[str, Any],
    stage2_batch_size: int,
    num_evals: int,
    diff_steps: int,
    out_prefix: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """代码：run_stage2_diffusion，功能：把 ScafVPA data_dict 批量送入 CrysLLMGen CSPDiffusion.sample。"""

    import numpy as np
    import torch
    from torch_geometric.data import DataLoader
    from diffusion.structure_refinement.diffusion import CSPDiffusion
    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    if not data_dicts:
        empty = {"frac_coords": [], "atom_types": [], "lengths": [], "angles": [], "num_atoms": [], "data_dict": []}
        torch.save(empty, str(out_prefix) + "_diffusion.pt")
        return empty, []
    chkpt_path = Path(chkpt_name)
    if not chkpt_path.is_file():
        raise FileNotFoundError(f"--chkpt-name not found: {chkpt_path}")
    dataset = stage2.ScafVPASampleDataset(data_dicts)
    loader = DataLoader(dataset, batch_size=stage2_batch_size, shuffle=False, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timesteps = int(stage2_config.get("timesteps", stage2_config.get("num_timesteps", 1000)))
    run_type = str(stage2_config.get("run_type", stage2_config.get("task", "gen")))
    model = CSPDiffusion(timesteps, run_type).to(device)
    checkpoint = torch.load(chkpt_path, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    frac_coords, atom_types, lengths, angles, num_atoms = [], [], [], [], []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            eval_frac, eval_types, eval_lengths, eval_angles, eval_nums = [], [], [], [], []
            for eval_index in range(num_evals):
                print(f"Stage2 batch {batch_index + 1}/{len(loader)}, eval {eval_index + 1}/{num_evals}")
                outputs, _traj = model.sample(batch, step_lr=float(stage2_config.get("step_lr", 1e-5)), diff_steps=diff_steps)
                eval_frac.append(outputs["frac_coords"].detach().cpu())
                eval_types.append(outputs["atom_types"].detach().cpu())
                eval_nums.append(outputs["num_atoms"].detach().cpu())
                lattices = outputs["lattices"].detach().cpu()
                out_lengths, out_angles = lattices_to_params_shape(lattices)
                eval_lengths.append(out_lengths)
                eval_angles.append(out_angles)
            frac_coords.append(torch.stack(eval_frac, dim=0))
            atom_types.append(torch.stack(eval_types, dim=0))
            num_atoms.append(torch.stack(eval_nums, dim=0))
            lengths.append(torch.stack(eval_lengths, dim=0))
            angles.append(torch.stack(eval_angles, dim=0))
    result = {
        "frac_coords": torch.cat(frac_coords, dim=1),
        "atom_types": torch.cat(atom_types, dim=1),
        "lengths": torch.cat(lengths, dim=1),
        "angles": torch.cat(angles, dim=1),
        "num_atoms": torch.cat(num_atoms, dim=1),
        "data_dict": data_dicts,
    }
    torch.save(result, str(out_prefix) + "_diffusion.pt")
    refined_rows: List[Dict[str, Any]] = []
    for eval_index in range(result["num_atoms"].shape[0]):
        for sample_index, data_dict in enumerate(data_dicts):
            refined_rows.append(
                {
                    "eval_index": int(eval_index),
                    "sample_index": int(data_dict.get("sample_index", sample_index)),
                    "sample_id": str(data_dict.get("sample_id", sample_index)),
                    "num_atoms": int(result["num_atoms"][eval_index, sample_index].item()),
                    "atom_types": result["atom_types"][eval_index, sample_index].tolist(),
                    "lengths": result["lengths"][eval_index, sample_index].tolist(),
                    "angles": result["angles"][eval_index, sample_index].tolist(),
                    "frac_coords": result["frac_coords"][eval_index, sample_index].tolist(),
                }
            )
    return result, refined_rows


def lattices_to_params_shape(lattices: Any) -> Tuple[Any, Any]:
    """代码：lattices_to_params_shape，功能：复用 CrysLLMGen 公式把 lattice matrix 转 length/angle。"""

    import numpy as np
    import torch

    lengths = torch.sqrt(torch.sum(lattices ** 2, dim=-1))
    angles = torch.zeros_like(lengths)
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        angles[..., i] = torch.clamp(
            torch.sum(lattices[..., j, :] * lattices[..., k, :], dim=-1) / (lengths[..., j] * lengths[..., k]),
            -1.0,
            1.0,
        )
    angles = torch.arccos(angles) * 180.0 / np.pi
    return lengths, angles


def evaluate_scaffold_text(
    *,
    generated_text: str,
    sample_id: str,
    bin_config: Dict[str, Any],
    args: argparse.Namespace,
    meta: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """代码：evaluate_scaffold_text，功能：抽取 scaffold、Decompiler、canonical、Stage2 data_dict 的单样本漏斗。"""

    from shared.scaffold_decompiler.Decompiler import DecompileError, decompile_scaffold_text_to_structure, parse_compact_scaffold_row, validate_compact_bins
    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    try:
        scaffold_text = extract_first_scaffold(
            generated_text, allow_multiple_start_use_first=bool(args.allow_multiple_start_use_first)
        )
        if classify_trailing_text(generated_text, scaffold_text):
            raise ValueError("trailing_text_after_end")
        trailing = False
        parsed = parse_compact_scaffold_row({"token_text": scaffold_text})
        validate_compact_bins(parsed, bin_config)
    except Exception as exc:
        return None, {"sample_id": sample_id, "failure_type": classify_exception(exc), "error": str(exc), "raw_generation": generated_text}
    try:
        result = decompile_scaffold_text_to_structure(scaffold_text, bin_config)
    except DecompileError as exc:
        return None, {"sample_id": sample_id, "failure_type": classify_exception(exc), "error": str(exc), "scaffold_text": scaffold_text}
    try:
        canonical, canonical_checks = stage2.canonicalize_for_stage2(result["structure"], niggli=True, primitive=False)
        if not canonical_checks["canonical_natom_unchanged"] or not canonical_checks["canonical_composition_unchanged"]:
            raise ValueError("stage2_interface_failed: canonical changed natom or composition")
        max_natoms = args.max_natoms if args.max_natoms is not None else meta.get("max_natoms_train")
        domain = stage2.check_stage2_domains(
            canonical,
            min_atomic_number=args.min_atomic_number,
            max_atomic_number_exclusive=args.max_atomic_number_exclusive,
            min_natoms=args.min_natoms,
            max_natoms=max_natoms,
        )
        if not domain["stage2_atomic_number_ok"]:
            raise ValueError("stage2_atomic_number_out_of_range")
        if not domain["stage2_natom_ok"]:
            raise ValueError("stage2_natom_out_of_range")
        data_dict = stage2.structure_to_stage2_data_dict(
            canonical, graph_method="crystalnn", sample_index=safe_sample_index(sample_id)
        )
        data_dict["sample_id"] = sample_id
    except Exception as exc:
        return None, {"sample_id": sample_id, "failure_type": classify_exception(exc), "error": str(exc), "scaffold_text": scaffold_text}
    success = {
        "sample_id": sample_id,
        "scaffold_text": scaffold_text,
        "trailing_text_after_end": trailing,
        "parsed": result["parsed"],
        "decoded_checks": result["checks"],
        "canonical_checks": canonical_checks,
        "stage2_domain_checks": domain,
        "stage2_data_dict": data_dict,
    }
    return success, None


def command_eval_generations(args: argparse.Namespace) -> None:
    """代码：command_eval_generations，功能：离线评估 raw_generation JSONL，输出统一指标与失败明细。"""

    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = json_load(Path(args.sft_meta))
    bin_config_path = Path(args.bin_config)
    if sha256_file(bin_config_path) != meta["bin_config_sha256"]:
        raise ValueError("--bin-config sha256 does not match sft meta")
    bin_config = json_load(bin_config_path)
    successes: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    raw_count = 0
    for raw_count, row in enumerate(read_jsonl(Path(args.generated_jsonl)), start=1):
        generated_text = row.get("scaffold_text") or row["raw_generation"]
        success, failure = evaluate_scaffold_text(
            generated_text=generated_text,
            sample_id=str(row.get("sample_id", raw_count - 1)),
            bin_config=bin_config,
            args=args,
            meta=meta,
        )
        if success:
            successes.append(success)
        else:
            failures.append(failure or {})
    write_jsonl(output_dir / "generation_eval_successes.jsonl", [stage2.jsonable(row) for row in successes])
    write_jsonl(output_dir / "generation_failures.jsonl", failures)
    metrics = {
        "num_raw_generations": raw_count,
        "num_extracted_scaffolds": len(successes),
        "num_parser_success": len(successes),
        "num_decompiler_success": len(successes),
        "num_stage2_interface_success": len(successes),
        "failure_reasons": dict(Counter(row.get("failure_type", "unknown") for row in failures)),
        "min_atomic_number": args.min_atomic_number,
        "max_atomic_number_exclusive": args.max_atomic_number_exclusive,
    }
    json_dump(output_dir / "generation_eval_metrics.json", metrics)


def command_sample_stage2(args: argparse.Namespace) -> None:
    """代码：command_sample_stage2，功能：LLM 采样 -> Decompiler -> Stage2 data_dict，并保存完整审计产物。"""

    apply_gpu_env(args.gpu)
    import torch
    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    meta = json_load(Path(args.sft_meta))
    bin_config_path = Path(args.bin_config)
    if sha256_file(bin_config_path) != meta["bin_config_sha256"]:
        raise ValueError("--bin-config sha256 does not match sft meta")
    bin_config = json_load(bin_config_path)
    stage2_config = validate_stage2_config(Path(args.stage2_config), args)
    max_new_tokens = max_new_tokens_from_meta(meta, args.max_new_tokens)
    tokenizer, model = load_lora_model_for_generation(args)
    prompt = meta["prompt"]
    raw_rows: List[Dict[str, Any]] = []
    extracted_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    stage2_dicts: List[Dict[str, Any]] = []
    sample_index = 0
    while sample_index < args.num_samples:
        batch_count = min(args.llm_batch_size, args.num_samples - sample_index)
        prompts = [prompt] * batch_count
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
        batch = {key: value.to(model.device) for key, value in batch.items()}
        with torch.no_grad():
            outputs = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        input_length = int(batch["input_ids"].shape[1])
        for offset in range(batch_count):
            current_id = str(sample_index + offset)
            generated_text = decode_generated_only(outputs[offset], input_length, tokenizer)
            raw_rows.append({"sample_id": current_id, "prompt": prompt, "raw_generation": generated_text})
            success, failure = evaluate_scaffold_text(
                generated_text=generated_text,
                sample_id=current_id,
                bin_config=bin_config,
                args=args,
                meta=meta,
            )
            if success:
                extracted_rows.append(
                    {
                        "sample_id": current_id,
                        "scaffold_text": success["scaffold_text"],
                        "trailing_text_after_end": success["trailing_text_after_end"],
                        "min_atomic_number": args.min_atomic_number,
                        "max_atomic_number_exclusive": args.max_atomic_number_exclusive,
                    }
                )
                stage2_dicts.append(success["stage2_data_dict"])
            else:
                failures.append(failure or {})
        sample_index += batch_count
    out_prefix = Path(args.out_prefix)
    write_jsonl(Path(str(out_prefix) + "_raw_generations.jsonl"), raw_rows)
    write_jsonl(Path(str(out_prefix) + "_extracted_scaffolds.jsonl"), extracted_rows)
    write_jsonl(Path(str(out_prefix) + "_failures.jsonl"), failures)
    write_jsonl(Path(str(out_prefix) + "_stage2_data_dicts.jsonl"), [stage2.jsonable(row) for row in stage2_dicts])
    summary = {
        "num_raw_generations": len(raw_rows),
        "num_extracted_scaffolds": len(extracted_rows),
        "num_parser_success": len(extracted_rows),
        "num_decompiler_success": len(extracted_rows),
        "num_stage2_interface_success": len(stage2_dicts),
        "num_sent_to_diffusion": len(stage2_dicts),
        "num_diffusion_success": 0,
        "failure_reasons": dict(Counter(row.get("failure_type", "unknown") for row in failures)),
        "min_atomic_number": args.min_atomic_number,
        "max_atomic_number_exclusive": args.max_atomic_number_exclusive,
        "max_new_tokens": max_new_tokens,
    }
    diffusion_result, refined_rows = run_stage2_diffusion(
        data_dicts=stage2_dicts,
        chkpt_name=args.chkpt_name,
        stage2_config=stage2_config,
        stage2_batch_size=args.stage2_batch_size,
        num_evals=args.num_evals,
        diff_steps=args.diff_steps,
        out_prefix=out_prefix,
    )
    summary["num_diffusion_success"] = int(len(stage2_dicts)) if stage2_dicts else 0
    summary["diffusion_output_keys"] = list(diffusion_result.keys())
    write_jsonl(Path(str(out_prefix) + "_refined_structures.jsonl"), refined_rows)
    json_dump(Path(str(out_prefix) + "_summary.json"), summary)


def add_prepare_sft_parser(subparsers: Any) -> None:
    """代码：add_prepare_sft_parser，功能：注册 prepare-sft CLI 参数。"""

    parser = subparsers.add_parser("prepare-sft")
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--train-scaffold-jsonl", required=True)
    parser.add_argument("--val-scaffold-jsonl", required=True)
    parser.add_argument("--bin-config", required=True)
    parser.add_argument("--output-train-jsonl", required=True)
    parser.add_argument("--output-val-jsonl", required=True)
    parser.add_argument("--output-meta", required=True)
    parser.add_argument("--rejected-jsonl", required=True)
    parser.add_argument("--add-boundary-tokens", action="store_true")
    parser.add_argument("--output-tokenizer-dir", default=None)
    parser.set_defaults(func=command_prepare_sft)


def add_train_parser(subparsers: Any) -> None:
    """代码：add_train_parser，功能：注册 train CLI 参数。"""

    parser = subparsers.add_parser("train")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--use-boundary-added-tokens", action="store_true")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", required=True)
    parser.add_argument("--sft-meta", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lora-target-preset", choices=["attn", "all-linear"], required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--num-epochs", type=float, default=10)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler", default="cosine")
    parser.add_argument("--eval-freq", type=int, default=1000)
    parser.add_argument("--save-freq", type=int, default=5000)
    parser.add_argument("--num-warmup-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--resume-dir", default=None)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--first-token-loss-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-milestones",
        type=int,
        nargs="*",
        default=[500, 1000, 2000, 4000, 8000, 12000, 16000, 20000],
    )
    parser.add_argument("--save-at-each-epoch-end", action="store_true")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp16", action="store_true")
    precision.add_argument("--bf16", action="store_true")
    parser.set_defaults(func=command_train)


def add_sample_stage2_parser(subparsers: Any) -> None:
    """代码：add_sample_stage2_parser，功能：注册 sample-stage2 CLI 参数。"""

    parser = subparsers.add_parser("sample-stage2")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--base-model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--sft-meta", required=True)
    parser.add_argument("--bin-config", required=True)
    parser.add_argument("--chkpt-name", "--chkpt_name", dest="chkpt_name", required=True)
    parser.add_argument("--stage2-config", required=True)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--llm-batch-size", type=int, default=1)
    parser.add_argument("--stage2-batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--diff-steps", type=int, default=800)
    parser.add_argument("--num-evals", type=int, default=1)
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--allow-multiple-start-use-first", action="store_true")
    parser.add_argument("--min-atomic-number", type=int, default=1)
    parser.add_argument("--max-atomic-number-exclusive", type=int, default=100)
    parser.add_argument("--min-natoms", type=int, default=1)
    parser.add_argument("--max-natoms", type=int, default=None)
    parser.set_defaults(func=command_sample_stage2)


def add_eval_generations_parser(subparsers: Any) -> None:
    """代码：add_eval_generations_parser，功能：注册 eval-generations CLI 参数。"""

    parser = subparsers.add_parser("eval-generations")
    parser.add_argument("--generated-jsonl", required=True)
    parser.add_argument("--sft-meta", required=True)
    parser.add_argument("--bin-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allow-multiple-start-use-first", action="store_true")
    parser.add_argument("--min-atomic-number", type=int, default=1)
    parser.add_argument("--max-atomic-number-exclusive", type=int, default=100)
    parser.add_argument("--min-natoms", type=int, default=1)
    parser.add_argument("--max-natoms", type=int, default=None)
    parser.set_defaults(func=command_eval_generations)


def build_arg_parser() -> argparse.ArgumentParser:
    """代码：build_arg_parser，功能：构造四个子命令的统一 CLI。"""

    parser = argparse.ArgumentParser(description="ScafVPA compact scaffold LoRA SFT and Stage2 interface")
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_prepare_sft_parser(subparsers)
    add_train_parser(subparsers)
    add_sample_stage2_parser(subparsers)
    add_eval_generations_parser(subparsers)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """代码：main，功能：解析 CLI 并分发到对应子命令。"""

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
