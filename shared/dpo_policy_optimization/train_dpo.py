"""使用 TRL 1.0.0 继续训练 checkpoint-40704 的 adapter-native DPO。"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import file_fingerprint, package_versions, read_json, read_jsonl, strict_jsonable, write_json_atomic
from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer
from shared.dpo_policy_optimization.dpo_v2_runtime import audit_preference_lengths_v2, audit_preference_lengths_v3, prompt_contract_v2, prompt_contract_v3, trl_loss_source_contract, validate_trl_dpo_config_v2
from shared.dpo_policy_optimization.load_dpo_model import ADAPTER_NATIVE_REFERENCE, load_dpo_model, load_sft_policy, validate_reference
from shared.dpo_policy_optimization.policy_state import save_exact_policy_state
from shared.dpo_policy_optimization.prepare_adapter_native_reference import AUDIT_FILENAME, expected_input_ids

# Kept as an explicit compatibility surface for the read-only V1/V2/V3 suites.
LEGACY_CONTRACT_CHOICES = dict(choices=("v1", "v2", "v3"))


def scan_token_lengths(tokenizer: Any, rows: Sequence[Mapping[str, str]], *, model_limit: int) -> dict[str, Any]:
    lengths = []
    offending = []
    for index, row in enumerate(rows):
        pair_id = row.get("pair_id", f"row-{index}")
        chosen = expected_input_ids(tokenizer, row["prompt"], row["chosen"])
        rejected = expected_input_ids(tokenizer, row["prompt"], row["rejected"])
        maximum = max(len(chosen), len(rejected))
        lengths.append(maximum)
        if maximum > min(2048, model_limit):
            offending.append({"pair_id": pair_id, "length": maximum})
    if offending:
        raise RuntimeError(f"发现 {len(offending)} 个超长 pair，禁止静默截断：{offending[:10]}")
    observed = max(lengths, default=0)
    if observed == 0:
        raise RuntimeError("preference data 为空")
    return {
        "num_rows": len(rows),
        "observed_max_length": observed,
        "max_length": min(2048, model_limit, int(math.ceil(observed / 8.0) * 8)),
        "offending": [],
    }


def verify_v3_formal_length_contract(
    preference_dir: Path,
    *,
    length_audit: Mapping[str, Any],
    prompt_contract: Mapping[str, Any],
    formal_length_audit: Path | None = None,
    formal_prompt_contract: Path | None = None,
) -> dict[str, Any]:
    """Require training to consume the exact formal tokenizer preflight."""

    if (formal_length_audit is None) != (formal_prompt_contract is None):
        raise ValueError(
            "--formal-length-audit and --formal-prompt-contract must be supplied together"
        )
    formal_length_path = (
        Path(formal_length_audit)
        if formal_length_audit is not None
        else preference_dir / "preference_length_audit_v3.json"
    )
    formal_prompt_path = (
        Path(formal_prompt_contract)
        if formal_prompt_contract is not None
        else preference_dir / "prompt_contract_v3.json"
    )
    for formal_path in (formal_length_path, formal_prompt_path):
        if not formal_path.is_file():
            raise FileNotFoundError(f"V3 training requires formal preflight artifact: {formal_path}")
    if read_json(formal_length_path) != dict(length_audit):
        raise RuntimeError("V3 serialized preference lengths differ from formal preflight audit")
    if read_json(formal_prompt_path) != dict(prompt_contract):
        raise RuntimeError("V3 training tokenizer/prompt contract differs from formal preflight")
    return {
        "schema": "scafvpa_v3_formal_training_contract_verification",
        "length_audit_match": True,
        "prompt_contract_match": True,
        "formal_length_audit": str(formal_length_path.resolve()),
        "formal_prompt_contract": str(formal_prompt_path.resolve()),
        "passed": True,
    }


def verify_fulltrain_formal_length_contract(
    preference_dir: Path, *, length_audit: Mapping[str, Any], prompt_contract: Mapping[str, Any],
    formal_length_audit: Path | None = None,
    formal_prompt_contract: Path | None = None,
) -> dict[str, Any]:
    if (formal_length_audit is None) != (formal_prompt_contract is None):
        raise ValueError("--formal-length-audit and --formal-prompt-contract must be supplied together")
    length_path = formal_length_audit if formal_length_audit is not None else preference_dir / "preference_length_audit_fulltrain.json"
    prompt_path = formal_prompt_contract if formal_prompt_contract is not None else preference_dir / "prompt_contract_fulltrain.json"
    if not length_path.is_file() or not prompt_path.is_file():
        raise FileNotFoundError("FullTrain training requires formal no-truncation preflight artifacts")
    if read_json(length_path) != dict(length_audit):
        raise RuntimeError("FullTrain serialized preference lengths differ from formal preflight")
    expected_prompt = read_json(prompt_path)
    comparable = {k: v for k, v in expected_prompt.items() if k not in {"schema", "contract_version", "scientific_truncation_policy", "prompt_contract_sha256"}}
    observed = {k: v for k, v in prompt_contract.items() if k not in {"schema", "contract_version", "scientific_truncation_policy", "prompt_contract_sha256"}}
    if comparable != observed:
        raise RuntimeError("FullTrain tokenizer/prompt contract differs from formal preflight")
    return {"schema": "scafvpa_fulltrain_formal_training_contract_verification", "passed": True}


def build_dpo_config_kwargs(config_cls: Any, *, output_dir: Path, max_length: int, train_size: int, do_eval: bool = True) -> dict[str, Any]:
    """按实际 TRL 1.0.0 签名构造参数；关键能力缺失时明确失败。"""

    parameters = inspect.signature(config_cls.__init__).parameters
    kwargs = {
        "output_dir": str(output_dir),
        "beta": 0.1,
        "loss_type": "sigmoid",
        "loss_weights": [1.0],
        "ld_alpha": None,
        "f_divergence_type": "reverse_kl",
        "label_smoothing": 0.0,
        "use_weighting": False,
        "sync_ref_model": False,
        # Force the regular Python _compute_loss path whose source contract is
        # audited in dpo_v2_runtime; the Liger branch has different semantics.
        "use_liger_kernel": False,
        "learning_rate": 5e-7,
        "num_train_epochs": 1.0,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "warmup_ratio": 0.1,
        "weight_decay": 0.0,
        "bf16": True,
        "gradient_checkpointing": True,
        "max_grad_norm": 1.0,
        "optim": "adamw_torch",
        "lr_scheduler_type": "cosine",
        "seed": 42,
        # PeftModel 同时挂载 default/ref 时，Trainer 的通用 checkpoint 会序列化
        # 含共享 embedding/lm_head 的双 adapter 状态，不能作为可靠恢复点。
        "save_strategy": "no",
        "logging_steps": max(1, train_size // 50),
        "report_to": "none",
        "remove_unused_columns": False,
        "max_length": int(max_length),
        # TRL 构造 DPOTrainer 时会先创建 ref adapter；本项目随后还要补齐
        # TrainableTokens 的 default→ref 复制，因此不能在构造阶段预计算 reference。
        "precompute_ref_log_probs": False,
    }
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "epoch" if do_eval else "no"
    elif "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "epoch" if do_eval else "no"
    else:
        raise RuntimeError("TRL DPOConfig 缺少 eval/evaluation strategy 参数")
    required = {
        "beta",
        "loss_type",
        "loss_weights",
        "ld_alpha",
        "f_divergence_type",
        "label_smoothing",
        "use_weighting",
        "sync_ref_model",
        "use_liger_kernel",
        "max_length",
        "precompute_ref_log_probs",
    }
    missing = sorted(name for name in required if name not in parameters)
    if missing:
        raise RuntimeError(f"TRL DPOConfig 缺少设计所需参数：{missing}；实际签名：{inspect.signature(config_cls.__init__)}")
    unsupported = sorted(name for name in kwargs if name not in parameters)
    if unsupported:
        raise RuntimeError(f"DPOConfig 参数与安装版本不一致：{unsupported}")
    return kwargs


def _single_logits(model: Any, token_ids: list[int]) -> Any:
    import torch

    device = next(model.parameters()).device
    tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        return model(
            input_ids=tensor,
            attention_mask=torch.ones_like(tensor),
            use_cache=False,
        ).logits.detach().float().cpu()


def compare_logits_detailed(left: Any, right: Any, tokenizer: Any) -> dict[str, Any]:
    """记录 logits 最大误差的准确位置，避免只留下不可诊断的单个标量。"""

    import torch

    if tuple(left.shape) != tuple(right.shape):
        raise RuntimeError(
            f"logits shape 不一致：left={tuple(left.shape)} right={tuple(right.shape)}"
        )
    delta = torch.abs(left.float() - right.float())
    if delta.ndim != 3:
        raise RuntimeError(f"期望三维 causal-LM logits，实际 shape={tuple(delta.shape)}")
    flat_index = int(delta.reshape(-1).argmax().item())
    batch_position_index, vocabulary_id = divmod(
        flat_index,
        int(delta.shape[-1]),
    )
    batch_index, position = divmod(
        batch_position_index,
        int(delta.shape[-2]),
    )
    maximum = float(delta[batch_index, position, vocabulary_id].item())
    return {
        "shape": list(delta.shape),
        "max_abs_error": maximum,
        "max_error_batch_index": batch_index,
        "max_error_position": position,
        "max_error_vocabulary_id": vocabulary_id,
        "max_error_token": tokenizer.convert_ids_to_tokens(vocabulary_id),
        "left_value_at_max_error": float(
            left[batch_index, position, vocabulary_id].item()
        ),
        "right_value_at_max_error": float(
            right[batch_index, position, vocabulary_id].item()
        ),
        "nonzero_value_count": int(torch.count_nonzero(delta).item()),
        "argmax_changed_position_count": int(
            torch.count_nonzero(left.argmax(dim=-1) != right.argmax(dim=-1)).item()
        ),
    }


def reference_parameter_name(name: str) -> str | None:
    """把 default adapter 参数名映射到 ref，并覆盖 TrainableTokens 的尾缀形式。"""

    if ".default." in name:
        return name.replace(".default.", ".ref.", 1)
    if name.endswith(".default"):
        return f"{name[:-len('.default')]}.ref"
    return None


def synchronize_reference_adapter(model: Any) -> dict[str, Any]:
    """完整复制 default→ref，并在训练前冻结 ref。

    TRL 1.0.0 自带复制只匹配 ``.default.``。checkpoint-40704 的
    ``trainable_tokens_delta.default`` 以 ``.default`` 结尾，必须在这里补齐。
    """

    import torch

    if "default" not in model.peft_config or "ref" not in model.peft_config:
        raise RuntimeError(f"DPOTrainer 未创建 default/ref 双 adapter：{sorted(model.peft_config)}")
    parameters = dict(model.named_parameters())
    pairs = []
    trainable_token_pairs = []
    dtype_promotions = []
    for default_name, default_parameter in parameters.items():
        ref_name = reference_parameter_name(default_name)
        if ref_name is None:
            continue
        ref_parameter = parameters.get(ref_name)
        if ref_parameter is None:
            raise RuntimeError(f"ref adapter 缺少与 {default_name} 对应的参数：{ref_name}")
        if default_parameter.shape != ref_parameter.shape:
            raise RuntimeError(
                f"default/ref 参数 shape 不一致：{default_name}={tuple(default_parameter.shape)}，"
                f"{ref_name}={tuple(ref_parameter.shape)}"
            )
        if ref_parameter.dtype != default_parameter.dtype:
            if not ref_parameter.is_floating_point() or not default_parameter.is_floating_point():
                raise RuntimeError(
                    f"default/ref 非浮点参数 dtype 不一致，禁止隐式转换："
                    f"{default_name}={default_parameter.dtype}，{ref_name}={ref_parameter.dtype}"
                )
            old_dtype = str(ref_parameter.dtype)
            # DPOTrainer.add_adapter() 新建的 ref 会继承 BF16 base dtype，而从磁盘
            # 加载且 autocast_adapter_dtype=True 的 default 是 FP32。必须先提升 ref，
            # 再复制；直接 copy_ 会把 FP32 量化为 BF16，破坏 step-0 reference。
            ref_parameter.data = ref_parameter.data.to(
                device=default_parameter.device,
                dtype=default_parameter.dtype,
            )
            dtype_promotions.append(
                {
                    "default_name": default_name,
                    "ref_name": ref_name,
                    "from_dtype": old_dtype,
                    "to_dtype": str(default_parameter.dtype),
                }
            )
        with torch.no_grad():
            ref_parameter.copy_(default_parameter)
        ref_parameter.requires_grad_(False)
        pairs.append((default_name, ref_name))
        if "trainable_tokens_delta" in default_name:
            trainable_token_pairs.append((default_name, ref_name))
    if not pairs:
        raise RuntimeError("没有找到可同步的 default adapter 参数")
    if not trainable_token_pairs:
        raise RuntimeError("没有同步 checkpoint-40704 的 TrainableTokens 参数")

    model.set_adapter("default")
    parameters = dict(model.named_parameters())
    maximum = 0.0
    ref_trainable = []
    default_trainable_numel = 0
    default_parameter_names = {default_name for default_name, _ref_name in pairs}
    for default_name, ref_name in pairs:
        default_parameter = parameters[default_name]
        ref_parameter = parameters[ref_name]
        ref_parameter.requires_grad_(False)
        maximum = max(
            maximum,
            float(torch.max(torch.abs(default_parameter.detach().float() - ref_parameter.detach().float())).item()),
        )
        if ref_parameter.requires_grad:
            ref_trainable.append(ref_name)
        if default_parameter.requires_grad:
            default_trainable_numel += default_parameter.numel()
    if maximum != 0.0:
        raise RuntimeError(f"default→ref 参数复制后仍存在最大绝对误差：{maximum}")
    if ref_trainable:
        raise RuntimeError(f"ref adapter 仍有可训练参数：{ref_trainable[:10]}")
    if default_trainable_numel == 0:
        raise RuntimeError("default SFT adapter 没有可训练参数")
    unexpected_trainable = [
        name
        for name, parameter in parameters.items()
        if parameter.requires_grad and name not in default_parameter_names
    ]
    if unexpected_trainable:
        raise RuntimeError(f"发现 default adapter 之外的可训练参数：{unexpected_trainable[:10]}")
    return {
        "passed": True,
        "copied_parameter_tensor_count": len(pairs),
        "copied_trainable_tokens_tensor_count": len(trainable_token_pairs),
        "dtype_promoted_parameter_tensor_count": len(dtype_promotions),
        "dtype_promotions": dtype_promotions,
        "default_trainable_numel": default_trainable_numel,
        "ref_trainable_numel": 0,
        "unexpected_trainable_parameter_count": 0,
        "parameter_copy_max_abs_error": maximum,
        "trainable_tokens_pairs": trainable_token_pairs,
    }


def _adapter_logits(model: Any, token_ids: list[int], adapter_name: str) -> Any:
    """计算指定 adapter 的 logits，并始终把模型恢复到可训练 default。"""

    model.set_adapter(adapter_name)
    model.eval()
    logits = _single_logits(model, token_ids)
    model.set_adapter("default")
    for name, parameter in model.named_parameters():
        if reference_parameter_name(name) is None and (".ref." in name or name.endswith(".ref")):
            parameter.requires_grad_(False)
    return logits


def unwrap_trainer_model_for_canonical_forward(trainer: Any) -> tuple[Any, dict[str, Any]]:
    """移除 Accelerate 的混合精度 forward 包装，恢复生产加载使用的原生前向。"""

    unwrap_parameters = inspect.signature(
        trainer.accelerator.unwrap_model
    ).parameters
    if "keep_fp32_wrapper" not in unwrap_parameters:
        raise RuntimeError(
            "当前 Accelerate.unwrap_model 缺少 keep_fp32_wrapper 参数，"
            "无法构建可与磁盘重载模型直接比较的原生 forward"
        )

    prepared_model = trainer.model_wrapped
    wrapper_detected = hasattr(prepared_model, "_original_forward")
    model = trainer.accelerator.unwrap_model(
        prepared_model,
        keep_fp32_wrapper=False,
    )
    wrapper_remaining = hasattr(model, "_original_forward")
    if wrapper_remaining:
        raise RuntimeError(
            "Accelerate 混合精度 forward 包装在显式 unwrap 后仍然存在，"
            "禁止继续保存或执行重载审计"
        )
    if model is not trainer.model:
        raise RuntimeError(
            "当前实验声明为单卡训练，但 Accelerate unwrap 后的模型不是 "
            "trainer.model；禁止在无法证明对象身份时保存"
        )
    model.eval()
    return model, {
        "canonical_forward_mode": "raw_unwrapped_forward",
        "accelerate_fp32_wrapper_detected": wrapper_detected,
        "accelerate_fp32_wrapper_removed": not wrapper_remaining,
        "unwrap_keep_fp32_wrapper": False,
    }


def _tensor_row(values: Any, row: int) -> list[int]:
    """把 torch tensor 的一行转换成普通整数列表，便于进行精确审计。"""

    return list(map(int, values[row].detach().cpu().tolist()))


def _unpadded_batch_row(batch: Mapping[str, Any], key: str, row: int) -> list[int]:
    if key not in batch:
        raise RuntimeError(f"TRL collator batch 缺少 {key}；实际字段：{sorted(batch)}")
    if "attention_mask" not in batch:
        raise RuntimeError(f"TRL collator batch 缺少 attention_mask；实际字段：{sorted(batch)}")
    values = _tensor_row(batch[key], row)
    attention = _tensor_row(batch["attention_mask"], row)
    if len(values) != len(attention):
        raise RuntimeError(f"{key} 与 attention_mask 的长度不一致")
    return [value for value, keep in zip(values, attention) if keep == 1]


def expected_completion_mask(tokenizer: Any, prompt: str, completion: str) -> list[int]:
    """复现 SFT 序列中 prompt/response loss 边界：BOS 与 prompt 为 0，completion 与 EOS 为 1。"""

    prompt_ids = tokenizer(prompt.rstrip() + "\n", add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    prompt_length = len(prompt_ids) + (1 if tokenizer.bos_token_id is not None else 0)
    completion_length = len(completion_ids) + 1
    return [0] * prompt_length + [1] * completion_length


def audit_trl_collator_batch(trainer: Any, tokenizer: Any, rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """按 TRL 1.0.0 的真实合并 batch 对照 SFT token 序列与 completion mask。"""

    batch = next(iter(trainer.get_train_dataloader()))
    required = {"input_ids", "attention_mask", "completion_mask"}
    missing = sorted(required - set(batch))
    if missing:
        raise RuntimeError(
            f"TRL 1.0.0 collator batch 缺少 {missing}；实际字段：{sorted(batch)}"
        )
    batch_rows = int(batch["input_ids"].shape[0])
    if batch_rows != 2:
        raise RuntimeError(
            "token contract 审计要求 per_device_train_batch_size=1，"
            f"TRL 1.0.0 应返回一条 chosen 和一条 rejected，实际为 {batch_rows} 行"
        )
    # TRL 1.0.0 DataCollatorForPreference 固定把 chosen 放在前半、rejected 放在后半。
    chosen = _unpadded_batch_row(batch, "input_ids", 0)
    rejected = _unpadded_batch_row(batch, "input_ids", 1)
    chosen_mask = _unpadded_batch_row(batch, "completion_mask", 0)
    rejected_mask = _unpadded_batch_row(batch, "completion_mask", 1)
    for index, row in enumerate(rows):
        expected_chosen = expected_input_ids(tokenizer, row["prompt"], row["chosen"])
        expected_rejected = expected_input_ids(tokenizer, row["prompt"], row["rejected"])
        expected_chosen_mask = expected_completion_mask(tokenizer, row["prompt"], row["chosen"])
        expected_rejected_mask = expected_completion_mask(tokenizer, row["prompt"], row["rejected"])
        if (
            chosen == expected_chosen
            and rejected == expected_rejected
            and chosen_mask == expected_chosen_mask
            and rejected_mask == expected_rejected_mask
        ):
            return {
                "passed": True,
                "matched_train_row": index,
                "chosen_length": len(expected_chosen),
                "rejected_length": len(expected_rejected),
                "completion_mask_checked": True,
                "trl_batch_layout": "chosen-first-half/rejected-second-half",
                "batch_keys": sorted(batch),
            }
    raise RuntimeError(
        "TRL 1.0.0 collator 的真实 chosen/rejected token IDs 或 completion_mask "
        "与 SFT 契约不一致；为避免在错误边界上训练，已在首个 optimizer step 前停止"
    )


def load_preference_data(
    train_jsonl: Path | Sequence[Path],
    validation_jsonl: Path | None,
    *,
    expected_train_pairs: int | None = None,
) -> tuple[list[Path], list[dict[str, str]], list[dict[str, str]]]:
    train_paths = [train_jsonl] if isinstance(train_jsonl, Path) else list(train_jsonl)
    train_rows = [row for path in train_paths for row in read_jsonl(path)]
    validation_rows = list(read_jsonl(validation_jsonl)) if validation_jsonl is not None else []
    if not train_rows:
        raise RuntimeError("DPO training preference data is empty")
    if expected_train_pairs is not None and len(train_rows) != expected_train_pairs:
        raise ValueError(f"Expected {expected_train_pairs} training pairs, loaded {len(train_rows)}")
    all_rows = [*train_rows, *validation_rows]
    for row in all_rows:
        if set(row) != {"prompt", "chosen", "rejected"}:
            raise ValueError("minimal preference JSONL 每行必须且只能包含 prompt/chosen/rejected")
        if not row["prompt"].endswith("\n") or row["prompt"].endswith("\n\n"):
            raise ValueError("DPO prompt 必须恰好遵循 SFT 尾随换行契约")
    return train_paths, train_rows, validation_rows


def train(
    *,
    train_jsonl: Path | Sequence[Path],
    validation_jsonl: Path | None,
    output_dir: Path,
    reference_path: Path = ADAPTER_NATIVE_REFERENCE,
    contract_version: str = "v1",
    formal_length_audit: Path | None = None,
    formal_prompt_contract: Path | None = None,
    expected_train_pairs: int | None = None,
) -> dict[str, Any]:
    train_paths, train_rows, validation_rows = load_preference_data(
        train_jsonl, validation_jsonl, expected_train_pairs=expected_train_pairs,
    )
    all_rows = [*train_rows, *validation_rows]
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    validate_reference(reference_path)
    versions = package_versions(["torch", "transformers", "peft", "trl", "datasets", "accelerate"])
    expected_versions = {"trl": "1.0.0", "peft": "0.18.1", "transformers": "5.5.3"}
    mismatches = {name: (versions.get(name), value) for name, value in expected_versions.items() if versions.get(name) != value}
    if mismatches:
        raise RuntimeError(f"DPO 关键依赖版本与已确认环境不一致：{mismatches}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("正式 DPO 需要支持 bf16 的 CUDA GPU")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("adapter-native DPO 必须只暴露一张 GPU；请使用单个 CUDA_VISIBLE_DEVICES 编号")
    stale_checkpoints = sorted((output_dir / "checkpoints").glob("checkpoint-*"))
    stale_final_adapter = output_dir / "final_adapter"
    if stale_checkpoints or stale_final_adapter.exists():
        raise RuntimeError(
            "检测到旧 DPO checkpoint 或旧 final_adapter。既有失败产物不符合当前精确命名 policy-state 契约，"
            "禁止 resume 或原地覆盖；请先按运行文档归档整个失败实验目录后干净重跑。"
        )
    tokenizer, tokenizer_provenance = load_scafvpa_tokenizer(
        reference_path,
        padding_side="right",
    )
    model_limit = int(getattr(tokenizer, "model_max_length", 2048))
    formal_contract_verification: dict[str, Any] | None = None
    if contract_version == "v2":
        length_audit = audit_preference_lengths_v2(tokenizer, [*train_rows, *validation_rows])
        prompt_contract = prompt_contract_v2(tokenizer, trl_version=versions["trl"])
        trl_loss_contract = trl_loss_source_contract()
    elif contract_version in {"v3", "fulltrain"}:
        # V3 keeps V2 tokenization and loss semantics, but its audited L4b
        # dataset requires the separately frozen 1024-token no-truncation capacity.
        length_audit = audit_preference_lengths_v3(tokenizer, all_rows)
        prompt_contract = prompt_contract_v3(tokenizer, trl_version=versions["trl"])
        if contract_version == "v3":
            formal_contract_verification = verify_v3_formal_length_contract(
                train_paths[0].parent,
                length_audit=length_audit,
                prompt_contract=prompt_contract,
                formal_length_audit=formal_length_audit,
                formal_prompt_contract=formal_prompt_contract,
            )
        else:
            prompt_contract = {
                **prompt_contract,
                "contract_version": "fulltrain",
                "scientific_truncation_policy": "forbidden_by_preflight",
            }
            formal_contract_verification = verify_fulltrain_formal_length_contract(
                train_paths[0].parent, length_audit=length_audit, prompt_contract=prompt_contract,
                formal_length_audit=formal_length_audit,
                formal_prompt_contract=formal_prompt_contract,
            )
        trl_loss_contract = trl_loss_source_contract()
    elif contract_version == "v1":
        length_audit = scan_token_lengths(tokenizer, [*train_rows, *validation_rows], model_limit=model_limit)
        prompt_contract = None
        trl_loss_contract = None
        formal_contract_verification = None
    else:
        raise ValueError(f"unsupported DPO contract version: {contract_version}")
    model, loaded_tokenizer, model_provenance = load_sft_policy(
        reference_path=reference_path,
        is_trainable=True,
        device_map=None,
        device=torch.device("cuda:0"),
    )
    if len(loaded_tokenizer) != len(tokenizer):
        raise RuntimeError("训练模型与长度扫描使用的 tokenizer 不一致")
    first_ids = expected_input_ids(tokenizer, train_rows[0]["prompt"], train_rows[0]["chosen"])
    model.eval()
    source_sft_logits = _single_logits(model, first_ids)
    dpo_args = DPOConfig(**build_dpo_config_kwargs(
        DPOConfig, output_dir=output_dir / "checkpoints", max_length=length_audit["max_length"],
        train_size=len(train_rows), do_eval=bool(validation_rows),
    ))
    trl_resolved_config_contract = validate_trl_dpo_config_v2(dpo_args)
    trainer_parameters = inspect.signature(DPOTrainer.__init__).parameters
    required_trainer = {"model", "ref_model", "args", "train_dataset", "eval_dataset", "processing_class", "peft_config"}
    missing = sorted(required_trainer - set(trainer_parameters))
    if missing:
        raise RuntimeError(f"TRL DPOTrainer 缺少设计所需参数：{missing}；实际签名：{inspect.signature(DPOTrainer.__init__)}")
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(validation_rows) if validation_rows else None,
        processing_class=tokenizer,
        peft_config=None,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_parameter_audit = synchronize_reference_adapter(trainer.model)
    token_contract_audit = audit_trl_collator_batch(trainer, tokenizer, train_rows)
    write_json_atomic(output_dir / "token_contract_audit.json", token_contract_audit)
    policy = trainer.model
    default_initial = _adapter_logits(policy, first_ids, "default")
    ref_initial = _adapter_logits(policy, first_ids, "ref")
    initial_default_error = float(torch.max(torch.abs(default_initial - source_sft_logits)).item())
    initial_ref_error = float(torch.max(torch.abs(ref_initial - source_sft_logits)).item())
    initial_default_ref_error = float(torch.max(torch.abs(default_initial - ref_initial)).item())
    if max(initial_default_error, initial_ref_error, initial_default_ref_error) > 5e-4:
        raise RuntimeError(
            "adapter-native DPO 的 default/ref 在 step 0 没有复现原始 SFT logits："
            f"default={initial_default_error} ref={initial_ref_error} pair={initial_default_ref_error}"
        )
    adapter_audit = {
        "mode": "adapter_native_sft_continuation",
        "step0_default_vs_source_sft_max_abs_error": initial_default_error,
        "step0_ref_vs_source_sft_max_abs_error": initial_ref_error,
        "step0_default_vs_ref_max_abs_error": initial_default_ref_error,
        "reference_parameter_audit": reference_parameter_audit,
        "precompute_ref_log_probs": False,
        "说明": "default 从原 SFT adapter 继续训练；ref 是完整冻结副本，二者在 step 0 必须等价",
    }
    write_json_atomic(output_dir / "adapter_reference_audit.json", adapter_audit)
    train_result = trainer.train()
    eval_metrics = trainer.evaluate() if validation_rows else {"eval_skipped_fulltrain": True}
    final_adapter = output_dir / "final_adapter"

    # Trainer.train() 会通过 Accelerate.prepare() 原地把 model.forward 替换为
    # BF16 autocast + FP32 输出包装。磁盘重载模型和后续推理使用未包装的原生
    # forward，因此最终保存审计必须先移除该训练期包装，不能比较两种执行语义。
    wrapped_enabled_final = _adapter_logits(policy, first_ids, "default")
    wrapped_reference_final = _adapter_logits(policy, first_ids, "ref")
    policy, canonical_forward_audit = unwrap_trainer_model_for_canonical_forward(
        trainer
    )
    enabled_final = _adapter_logits(policy, first_ids, "default")
    reference_final = _adapter_logits(policy, first_ids, "ref")
    canonical_repeat = _adapter_logits(policy, first_ids, "default")
    canonical_forward_audit.update(
        {
            "wrapped_vs_canonical_policy": compare_logits_detailed(
                wrapped_enabled_final,
                enabled_final,
                tokenizer,
            ),
            "wrapped_vs_canonical_reference": compare_logits_detailed(
                wrapped_reference_final,
                reference_final,
                tokenizer,
            ),
            "canonical_reference_vs_source_sft": compare_logits_detailed(
                reference_final,
                source_sft_logits,
                tokenizer,
            ),
            "canonical_repeatability": compare_logits_detailed(
                enabled_final,
                canonical_repeat,
                tokenizer,
            ),
        }
    )
    if (
        canonical_forward_audit[
            "canonical_reference_vs_source_sft"
        ]["max_abs_error"]
        > 5e-4
    ):
        raise RuntimeError(
            "移除 Accelerate forward 包装后，冻结 ref 未复现原始 SFT："
            f"{canonical_forward_audit['canonical_reference_vs_source_sft']}"
        )
    if canonical_forward_audit["canonical_repeatability"]["max_abs_error"] != 0.0:
        raise RuntimeError(
            "原生 forward 对同一模型和输入重复计算不稳定："
            f"{canonical_forward_audit['canonical_repeatability']}"
        )
    adapter_audit["canonical_forward_audit"] = canonical_forward_audit
    adapter_audit["final_policy_vs_initial_sft_reference_max_abs_error"] = float(
        torch.max(torch.abs(enabled_final - reference_final)).item()
    )

    # 扩展词表后，PEFT 会自动把 embedding/lm_head 一并写入 adapter 产物。
    # 这些模块属于共享 base 状态；若保存时同一 PeftModel 仍挂载 ref，完整模块
    # state_dict 可能携带 ref 的 TrainableTokens 状态。先完成内存审计，再删除 ref，
    # 保证最终目录只封装训练后的 default policy。
    policy.set_adapter("default")
    policy.delete_adapter("ref")
    saved_adapter_names = sorted(policy.peft_config)
    if saved_adapter_names != ["default"]:
        raise RuntimeError(
            "保存最终 DPO adapter 前仍存在非 default adapter："
            f"{saved_adapter_names}"
        )
    adapter_audit["final_saved_adapters"] = saved_adapter_names
    post_delete_logits = _adapter_logits(policy, first_ids, "default")
    post_delete_error = float(
        torch.max(torch.abs(post_delete_logits - enabled_final)).item()
    )
    adapter_audit["pre_vs_post_ref_delete_max_abs_error"] = post_delete_error
    if post_delete_error != 0.0:
        raise RuntimeError(
            "删除 ref adapter 改变了 default policy logits，禁止保存："
            f"max_abs_error={post_delete_error}"
        )
    adapter_audit["final_policy_state"] = save_exact_policy_state(
        policy,
        final_adapter,
        source_reference_audit=model_provenance["reference"],
    )
    tokenizer.save_pretrained(output_dir / "tokenizer")
    write_json_atomic(output_dir / "adapter_reference_audit.json", adapter_audit)
    train_metrics = strict_jsonable(dict(train_result.metrics))
    eval_clean = strict_jsonable(dict(eval_metrics))
    write_json_atomic(output_dir / "train_metrics.json", train_metrics)
    write_json_atomic(output_dir / "eval_metrics.json", eval_clean)
    # 在写 _SUCCESS 前释放训练对象并从磁盘严格重载 adapter；成功标记只代表可复现加载的产物。
    del trainer, policy, model
    gc.collect()
    torch.cuda.empty_cache()
    reloaded_model, reloaded_tokenizer, policy_state_load_audit = load_dpo_model(
        final_adapter,
        reference_path=reference_path,
        device_map="auto",
    )
    if len(reloaded_tokenizer) != len(tokenizer):
        raise RuntimeError("最终 DPO adapter 重载后的 tokenizer 长度与训练时不一致")
    reloaded_logits = _adapter_logits(reloaded_model, first_ids, "default")
    policy_reload_comparison = compare_logits_detailed(
        reloaded_logits,
        enabled_final,
        tokenizer,
    )
    reload_error = policy_reload_comparison["max_abs_error"]
    del reloaded_model
    gc.collect()
    torch.cuda.empty_cache()

    # 最终 adapter 和原始 SFT adapter 都会携带扩展词表的 embedding/lm_head。
    # 不能把两者依次 load_adapter 到同一个模型，否则第二次加载会改写共享 base
    # 权重并污染第一次加载的 policy。这里使用两个顺序、隔离的单模型重载。
    reloaded_reference_model, reloaded_reference_tokenizer, _reference_provenance = load_sft_policy(
        reference_path=reference_path,
        is_trainable=False,
        device_map="auto",
    )
    if len(reloaded_reference_tokenizer) != len(tokenizer):
        raise RuntimeError("原始 SFT reference 重载后的 tokenizer 长度与训练时不一致")
    reloaded_reference_logits = _adapter_logits(reloaded_reference_model, first_ids, "default")
    reference_reload_comparison = compare_logits_detailed(
        reloaded_reference_logits,
        source_sft_logits,
        tokenizer,
    )
    reference_reload_error = reference_reload_comparison["max_abs_error"]
    reload_audit = {
        "passed": (
            policy_state_load_audit["parameter_max_abs_error"] == 0.0
            and reload_error <= 5e-4
            and reference_reload_error <= 5e-4
        ),
        "reload_mode": "canonical_raw_forward_exact_named_policy_state_on_isolated_audited_sft",
        "canonical_forward_audit": canonical_forward_audit,
        "policy_state_load_audit": policy_state_load_audit,
        "max_abs_error": reload_error,
        "policy_reload_comparison": policy_reload_comparison,
        "reference_vs_source_sft_max_abs_error": reference_reload_error,
        "reference_reload_comparison": reference_reload_comparison,
        "atol": 5e-4,
        "adapter_path": str(final_adapter.resolve()),
        "reference_path": str(reference_path.resolve()),
    }
    write_json_atomic(output_dir / "final_adapter_reload_audit.json", reload_audit)
    if not reload_audit["passed"]:
        raise RuntimeError(
            "最终 adapter-native DPO 产物重载审计失败："
            f"policy={reload_error} reference={reference_reload_error}"
        )
    del reloaded_reference_model
    gc.collect()
    torch.cuda.empty_cache()
    result = {
        "num_train_pairs": len(train_rows),
        "num_validation_pairs": len(validation_rows),
        "train_metrics": train_metrics,
        "eval_metrics": eval_clean,
        "length_audit": length_audit,
        "token_contract_audit": token_contract_audit,
        "tokenizer_provenance": tokenizer_provenance,
        "adapter_mode": "continue_original_sft_adapter_with_frozen_ref_copy",
        "source_sft_adapter_config": strict_jsonable(model_provenance["reference"]["sft_adapter_config"]),
        "dpo_config": build_dpo_config_kwargs(
            DPOConfig, output_dir=output_dir / "checkpoints", max_length=length_audit["max_length"],
            train_size=len(train_rows), do_eval=bool(validation_rows),
        ),
        "trl_resolved_config_contract": trl_resolved_config_contract,
        "formal_contract_verification": formal_contract_verification,
        "versions": versions,
        "final_adapter": str(final_adapter),
        "final_adapter_reload_audit": reload_audit,
    }
    write_json_atomic(
        output_dir / "config.resolved.json",
        {
            "adapter_mode": result["adapter_mode"],
            "source_sft_adapter_config": result["source_sft_adapter_config"],
            "dpo": result["dpo_config"],
            "length": length_audit,
            "contract_version": contract_version,
            "prompt_contract": prompt_contract,
            "trl_loss_contract": trl_loss_contract,
            "trl_resolved_config_contract": trl_resolved_config_contract,
            "formal_contract_verification": formal_contract_verification,
        },
    )
    write_json_atomic(
        output_dir / "provenance.json",
        {
            "schema_version": (
                "scafvpa_adapter_native_dpo_training_provenance_fulltrain_v1"
                if contract_version == "fulltrain"
                else "scafvpa_adapter_native_dpo_training_provenance_v3"
                if contract_version == "v3"
                else "scafvpa_adapter_native_dpo_training_provenance_v2"
            ),
            "train_preference": (
                file_fingerprint(train_paths[0]) if len(train_paths) == 1
                else [file_fingerprint(path) for path in train_paths]
            ),
            "num_train_pairs": len(train_rows),
            "num_validation_pairs": len(validation_rows),
            "validation_preference": file_fingerprint(validation_jsonl) if validation_jsonl is not None else None,
            "reference_audit": file_fingerprint(reference_path / AUDIT_FILENAME),
            "versions": versions,
            "tokenizer": tokenizer_provenance,
            "contract_version": contract_version,
            "prompt_contract": prompt_contract,
            "trl_loss_contract": trl_loss_contract,
            "trl_resolved_config_contract": trl_resolved_config_contract,
            "formal_contract_verification": formal_contract_verification,
        },
    )
    write_json_atomic(output_dir / "_SUCCESS.json", {"status": "success", **result})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="训练一组 ScafVPA DPO adapter")
    parser.add_argument("--train-jsonl", type=Path, nargs="+", required=True, help="one or more preference JSONLs; every supplied row is used for training")
    parser.add_argument("--validation-jsonl", type=Path, required=False, help="optional held-out preference JSONL; omit to use all supplied pairs for training")
    parser.add_argument("--expected-train-pairs", type=int, default=None, help="optional expected combined training-pair count; checked against loaded data")
    parser.add_argument("--output-dir", type=Path, required=True, help="本组 DPO 输出目录")
    parser.add_argument(
        "--reference-path",
        type=Path,
        default=ADAPTER_NATIVE_REFERENCE,
        help="共享 adapter-native SFT reference 清单",
    )
    parser.add_argument(
        "--contract-version",
        choices=("v1", "v2", "v3", "fulltrain"),
        default="v1",
        help="V2 freezes max_length=504; V3 freezes max_length=1024; both forbid any truncation",
    )
    parser.add_argument(
        "--formal-length-audit",
        type=Path,
        default=None,
        help="explicit formal V3/FullTrain preference-length audit; must be paired with --formal-prompt-contract",
    )
    parser.add_argument(
        "--formal-prompt-contract",
        type=Path,
        default=None,
        help="explicit formal V3/FullTrain prompt contract; must be paired with --formal-length-audit",
    )
    args = parser.parse_args()
    print(json.dumps(train(train_jsonl=args.train_jsonl, validation_jsonl=args.validation_jsonl, output_dir=args.output_dir, reference_path=args.reference_path, contract_version=args.contract_version, formal_length_audit=args.formal_length_audit, formal_prompt_contract=args.formal_prompt_contract, expected_train_pairs=args.expected_train_pairs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
