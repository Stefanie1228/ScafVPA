"""合并 D7 SFT adapter，并验证合并前后及磁盘重载的 logits 等价性。"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from shared.runtime_support.dpo_candidate_io import file_fingerprint, read_json, read_jsonl, stable_json_sha256, write_json_atomic
from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer, validate_tokenizer_instance
from shared.runtime_support.scafvpa_64bin_contract import BASE_MODEL, SFT_ADAPTER, SFT_META, SFT_VALIDATION, TOKENIZER_PATH, assert_64bin_sft_paths, validate_64bin_sft_assets


DEFAULT_OUTPUT = Path("/yourpath")


def expected_input_ids(tokenizer: Any, prompt: str, completion: str) -> list[int]:
    """复现 SFT 的 BOS + prompt换行 + completion + EOS。"""

    prompt_ids = tokenizer(prompt.rstrip() + "\n", add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    values = []
    if tokenizer.bos_token_id is not None:
        values.append(int(tokenizer.bos_token_id))
    values.extend(map(int, prompt_ids))
    values.extend(map(int, completion_ids))
    values.append(int(tokenizer.eos_token_id))
    return values


def validate_tokenizer(tokenizer: Any, meta: dict[str, Any]) -> dict[str, Any]:
    """兼容旧测试入口，并按 Transformers 5 真实 backend 契约验证。"""

    return validate_tokenizer_instance(
        tokenizer,
        padding_side="right",
        meta=meta,
        require_persisted_special_tokens=True,
    )


def _logits(model: Any, tokenizer: Any, rows: Iterable[dict[str, Any]], device: Any) -> list[Any]:
    import torch

    result = []
    model.eval()
    with torch.inference_mode():
        for row in rows:
            ids = expected_input_ids(tokenizer, row["prompt"], row["completion"])
            tensor = torch.tensor([ids], dtype=torch.long, device=device)
            result.append(model(input_ids=tensor, attention_mask=torch.ones_like(tensor)).logits.detach().float().cpu())
    return result


def compare_logits(reference: list[Any], candidate: list[Any], *, atol: float, label: str) -> dict[str, Any]:
    import torch

    if len(reference) != len(candidate):
        raise RuntimeError(f"{label} 的 logits 记录数不一致")
    errors = [float(torch.max(torch.abs(left - right)).item()) for left, right in zip(reference, candidate)]
    maximum = max(errors, default=0.0)
    if maximum > atol:
        raise RuntimeError(f"{label} logits 最大绝对误差 {maximum} 超过容差 {atol}")
    return {"label": label, "max_abs_error": maximum, "per_record_max_abs_error": errors, "atol": atol, "passed": True}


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
    """执行 7B 模型合并；只应在服务器 GPU 环境运行。"""

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    assert_64bin_sft_paths(
        adapter=adapter, tokenizer=tokenizer_path, meta=meta_path, validation=validation_path
    )
    validate_64bin_sft_assets()
    for path in (base_model, adapter, tokenizer_path, meta_path, validation_path):
        if not Path(path).exists():
            raise FileNotFoundError(f"共享 reference 输入不存在：{path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = read_json(meta_path)
    tokenizer, token_audit = load_scafvpa_tokenizer(
        tokenizer_path,
        padding_side="right",
        meta=meta,
    )
    rows = list(read_jsonl(validation_path))[:num_audit_records]
    if not rows:
        raise RuntimeError("SFT validation 为空，无法执行 merge 等价性审计")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(model, adapter)
    device = next(model.parameters()).device
    before = _logits(model, tokenizer, rows, device)
    merged = model.merge_and_unload()
    after = _logits(merged, tokenizer, rows, next(merged.parameters()).device)
    merge_check = compare_logits(before, after, atol=atol, label="SFT adapter 与内存 merged model")
    merged.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    # 单卡运行时不能让内存 merged 模型与磁盘重载模型同时常驻 GPU。
    del model, merged
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = AutoModelForCausalLM.from_pretrained(
        output_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    disk = _logits(reloaded, tokenizer, rows, next(reloaded.parameters()).device)
    reload_check = compare_logits(before, disk, atol=atol, label="SFT adapter 与磁盘重载 merged model")
    del reloaded
    gc.collect()
    torch.cuda.empty_cache()
    manifest = {
        "schema_version": "scafvpa_merged_sft_reference_v1",
        "base_model": file_fingerprint(base_model / "config.json"),
        "sft_adapter_config": file_fingerprint(adapter / "adapter_config.json"),
        "tokenizer_contract": token_audit,
        "validation_source": file_fingerprint(validation_path),
        "num_audit_records": len(rows),
        "merge_check": merge_check,
        "reload_check": reload_check,
        "output_dir": str(output_dir.resolve()),
        "output_config_sha256": file_fingerprint(output_dir / "config.json")["sha256"],
    }
    write_json_atomic(output_dir / "reference_equivalence_audit.json", manifest)
    write_json_atomic(output_dir / "_SUCCESS.json", {"status": "success", "manifest_sha256": stable_json_sha256(manifest)})
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="合并并审计 D7 SFT reference model")
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL, help="Llama-2-7b 基座目录")
    parser.add_argument("--adapter", type=Path, default=SFT_ADAPTER, help="D7 SFT adapter 目录")
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH, help="SFT tokenizer 目录")
    parser.add_argument("--sft-meta", type=Path, default=SFT_META, help="SFT meta JSON")
    parser.add_argument("--sft-validation", type=Path, default=SFT_VALIDATION, help="SFT validation JSONL")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="共享 merged reference 输出目录")
    parser.add_argument("--num-audit-records", type=int, default=3, help="logits 等价审计记录数")
    parser.add_argument("--atol", type=float, default=5e-4, help="bf16 logits 最大绝对误差容限")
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


if __name__ == "__main__":
    main()
