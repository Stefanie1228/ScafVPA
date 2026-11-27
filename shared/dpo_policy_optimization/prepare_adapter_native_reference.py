"""构建并严格审计 adapter-native D7 SFT reference 清单。

本模块不合并 LoRA，也不保存 7B 全量模型。它验证原始 Llama-2 基座、
checkpoint-40704 SFT adapter 和 tokenizer 契约，并把可复现的输入指纹写入
共享清单目录。DPO 训练只能在该清单审计通过后开始。
"""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from shared.runtime_support.dpo_candidate_io import file_fingerprint, read_json, read_jsonl, stable_json_sha256, write_json_atomic
from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer
from shared.runtime_support.scafvpa_64bin_contract import ADAPTER_NATIVE_REFERENCE as DEFAULT_OUTPUT, BASE_MODEL, SFT_ADAPTER, SFT_META, SFT_VALIDATION, TOKENIZER_PATH, assert_64bin_sft_paths, validate_64bin_sft_assets


AUDIT_FILENAME = "adapter_native_reference_audit.json"


def expected_input_ids(tokenizer: Any, prompt: str, completion: str) -> list[int]:
    """复现 SFT 的 ``BOS + prompt换行 + completion + EOS`` 契约。"""

    prompt_ids = tokenizer(prompt.rstrip() + "\n", add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    values: list[int] = []
    if tokenizer.bos_token_id is not None:
        values.append(int(tokenizer.bos_token_id))
    values.extend(map(int, prompt_ids))
    values.extend(map(int, completion_ids))
    values.append(int(tokenizer.eos_token_id))
    return values


def _load_sft_model(base_model: Path, adapter: Path, tokenizer: Any, device: Any) -> Any:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=None,
    )
    model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(
        model,
        adapter,
        is_trainable=False,
        autocast_adapter_dtype=True,
    )
    model.to(device)
    model.eval()
    return model


def _logits(model: Any, tokenizer: Any, rows: Iterable[dict[str, Any]]) -> list[Any]:
    import torch

    result = []
    device = next(model.parameters()).device
    with torch.inference_mode():
        for row in rows:
            ids = expected_input_ids(tokenizer, row["prompt"], row["completion"])
            tensor = torch.tensor([ids], dtype=torch.long, device=device)
            result.append(
                model(
                    input_ids=tensor,
                    attention_mask=torch.ones_like(tensor),
                    use_cache=False,
                ).logits.detach().float().cpu()
            )
    return result


def _compare_logits(reference: list[Any], candidate: list[Any], *, atol: float) -> dict[str, Any]:
    import torch

    if len(reference) != len(candidate):
        raise RuntimeError("adapter-native 磁盘重载的 logits 记录数不一致")
    errors = [
        float(torch.max(torch.abs(left - right)).item())
        for left, right in zip(reference, candidate)
    ]
    maximum = max(errors, default=0.0)
    result = {
        "passed": maximum <= atol,
        "max_abs_error": maximum,
        "per_record_max_abs_error": errors,
        "atol": atol,
    }
    if not result["passed"]:
        raise RuntimeError(
            f"SFT adapter 磁盘重载 logits 最大绝对误差 {maximum} 超过容差 {atol}"
        )
    return result


def _parameter_audit(model: Any) -> dict[str, Any]:
    dtype_numel: Counter[str] = Counter()
    adapter_names = []
    trainable_names = []
    trainable_token_names = []
    for name, parameter in model.named_parameters():
        if "lora_" in name or "trainable_tokens_delta" in name:
            adapter_names.append(name)
            dtype_numel[str(parameter.dtype)] += parameter.numel()
        if parameter.requires_grad:
            trainable_names.append(name)
        if "trainable_tokens_delta" in name:
            trainable_token_names.append(name)
    if not adapter_names:
        raise RuntimeError("没有检测到 SFT LoRA/TrainableTokens 参数")
    if not trainable_token_names:
        raise RuntimeError("没有检测到 checkpoint-40704 的 TrainableTokens 参数")
    if trainable_names:
        raise RuntimeError(f"只读 reference 意外包含可训练参数：{trainable_names[:10]}")
    return {
        "adapter_parameter_tensor_count": len(adapter_names),
        "adapter_parameter_numel_by_dtype": dict(sorted(dtype_numel.items())),
        "trainable_parameter_tensor_count": 0,
        "trainable_tokens_parameter_names": trainable_token_names,
    }


def prepare_reference(
    *,
    base_model: Path = BASE_MODEL,
    adapter: Path = SFT_ADAPTER,
    tokenizer_path: Path = TOKENIZER_PATH,
    meta_path: Path = SFT_META,
    validation_path: Path = SFT_VALIDATION,
    output_dir: Path = DEFAULT_OUTPUT,
    num_audit_records: int = 3,
    atol: float = 5e-4,
) -> dict[str, Any]:
    """验证 adapter-native reference；只应在单张服务器 GPU 上运行。"""

    import torch

    assert_64bin_sft_paths(
        adapter=adapter, tokenizer=tokenizer_path, meta=meta_path, validation=validation_path
    )
    sft_asset_contract = validate_64bin_sft_assets()
    if not torch.cuda.is_available():
        raise RuntimeError("adapter-native reference 审计需要 CUDA GPU")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "reference 审计必须只暴露一张 GPU；请把 CUDA_VISIBLE_DEVICES 设为单个编号"
        )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("可见 GPU 不支持 BF16")
    if num_audit_records <= 0:
        raise ValueError("num_audit_records 必须大于 0")

    adapter_config = file_fingerprint(adapter / "adapter_config.json")
    adapter_tensor = file_fingerprint(adapter / "adapter_model.safetensors")
    meta = read_json(meta_path)
    tokenizer, tokenizer_audit = load_scafvpa_tokenizer(
        tokenizer_path,
        padding_side="right",
        meta=meta,
    )
    rows = list(read_jsonl(validation_path))[:num_audit_records]
    if len(rows) != num_audit_records:
        raise RuntimeError(
            f"SFT validation 不足 {num_audit_records} 条，实际为 {len(rows)} 条"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    output_tokenizer_files = {}
    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        path = output_dir / filename
        if path.is_file():
            output_tokenizer_files[filename] = file_fingerprint(path)
    for required_filename in ("tokenizer.json", "tokenizer_config.json"):
        if required_filename not in output_tokenizer_files:
            raise FileNotFoundError(f"保存后的 tokenizer 缺少 {required_filename}")
    device = torch.device("cuda:0")

    first = _load_sft_model(base_model, adapter, tokenizer, device)
    parameter_audit = _parameter_audit(first)
    before = _logits(first, tokenizer, rows)
    del first
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = _load_sft_model(base_model, adapter, tokenizer, device)
    after = _logits(reloaded, tokenizer, rows)
    reload_check = _compare_logits(before, after, atol=atol)
    del reloaded
    gc.collect()
    torch.cuda.empty_cache()

    manifest = {
        "schema_version": "scafvpa_adapter_native_reference_v1",
        "reference_mode": "adapter_native_sft_continuation",
        "merged_model_created": False,
        "base_model_path": str(base_model.resolve()),
        "sft_adapter_path": str(adapter.resolve()),
        "tokenizer_source_path": str(tokenizer_path.resolve()),
        "base_model_config": file_fingerprint(base_model / "config.json"),
        "sft_adapter_config": adapter_config,
        "sft_adapter_tensor": adapter_tensor,
        "tokenizer_contract": tokenizer_audit,
        "output_tokenizer_files": output_tokenizer_files,
        "validation_source": file_fingerprint(validation_path),
        "sft_asset_contract": sft_asset_contract,
        "num_audit_records": len(rows),
        "parameter_audit": parameter_audit,
        "reload_check": reload_check,
        "output_dir": str(output_dir.resolve()),
        "说明": (
            "reference 是原始 BF16 Llama-2 基座加 checkpoint-40704 SFT adapter；"
            "未执行 merge_and_unload，也未保存 7B 全量模型"
        ),
    }
    audit_path = output_dir / AUDIT_FILENAME
    write_json_atomic(audit_path, manifest)
    write_json_atomic(
        output_dir / "_SUCCESS.json",
        {
            "status": "success",
            "schema_version": "scafvpa_adapter_native_reference_success_v1",
            "audit_file": AUDIT_FILENAME,
            "manifest_sha256": stable_json_sha256(manifest),
        },
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建并审计 adapter-native D7 SFT reference 清单")
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--adapter", type=Path, default=SFT_ADAPTER)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--sft-meta", type=Path, default=SFT_META)
    parser.add_argument("--sft-validation", type=Path, default=SFT_VALIDATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-audit-records", type=int, default=3)
    parser.add_argument("--atol", type=float, default=5e-4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = prepare_reference(
        base_model=args.base_model,
        adapter=args.adapter,
        tokenizer_path=args.tokenizer,
        meta_path=args.sft_meta,
        validation_path=args.sft_validation,
        output_dir=args.output_dir,
        num_audit_records=args.num_audit_records,
        atol=args.atol,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("__ADAPTER_NATIVE_REFERENCE_SUCCESS__")


if __name__ == "__main__":
    main()
