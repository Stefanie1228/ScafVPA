"""严格加载 adapter-native SFT reference 或最终 SFT+DPO adapter。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from shared.runtime_support.dpo_candidate_io import file_fingerprint, read_json, stable_json_sha256
from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer
from shared.dpo_policy_optimization.policy_state import load_exact_policy_state
from shared.dpo_policy_optimization.prepare_adapter_native_reference import AUDIT_FILENAME, BASE_MODEL, DEFAULT_OUTPUT, SFT_ADAPTER
from shared.runtime_support.scafvpa_64bin_contract import ADAPTER_NATIVE_REFERENCE as CONTRACT_REFERENCE, assert_reference_audit_is_64bin, validate_64bin_sft_assets


ADAPTER_NATIVE_REFERENCE = CONTRACT_REFERENCE


def validate_reference(reference_path: Path | str) -> dict[str, Any]:
    """验证共享清单及其指向的原始 base/adapter 未被替换。"""

    path = Path(reference_path).resolve()
    expected = ADAPTER_NATIVE_REFERENCE.resolve()
    if path != expected:
        raise ValueError(f"DPO 只能使用已审计的 adapter-native SFT reference：{expected}")
    validate_64bin_sft_assets()
    success_path = path / "_SUCCESS.json"
    audit_path = path / AUDIT_FILENAME
    if not success_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("adapter-native SFT reference 缺少审计或成功标记")
    success = read_json(success_path)
    audit = read_json(audit_path)
    if success.get("status") != "success":
        raise RuntimeError(f"adapter-native reference 成功标记异常：{success}")
    if audit.get("schema_version") != "scafvpa_adapter_native_reference_v1":
        raise RuntimeError(f"adapter-native reference schema 异常：{audit.get('schema_version')}")
    if audit.get("reference_mode") != "adapter_native_sft_continuation":
        raise RuntimeError(f"reference_mode 异常：{audit.get('reference_mode')}")
    if audit.get("merged_model_created") is not False:
        raise RuntimeError("reference 清单意外声明创建了 merged model")
    if audit.get("reload_check", {}).get("passed") is not True:
        raise RuntimeError(f"adapter-native reference 重载审计未通过：{audit.get('reload_check')}")
    if success.get("manifest_sha256") != stable_json_sha256(audit):
        raise RuntimeError("adapter-native reference 审计 JSON 与成功标记哈希不一致")
    assert_reference_audit_is_64bin(audit)

    live_files = {
        "base_model_config": BASE_MODEL / "config.json",
        "sft_adapter_config": SFT_ADAPTER / "adapter_config.json",
        "sft_adapter_tensor": SFT_ADAPTER / "adapter_model.safetensors",
    }
    for field, live_path in live_files.items():
        expected_fingerprint = audit.get(field)
        if not isinstance(expected_fingerprint, dict):
            raise RuntimeError(f"reference 审计缺少 {field}")
        actual = file_fingerprint(live_path)
        if actual["sha256"] != expected_fingerprint.get("sha256"):
            raise RuntimeError(f"reference 输入已变化：{live_path}")
    output_tokenizer_files = audit.get("output_tokenizer_files")
    if not isinstance(output_tokenizer_files, dict):
        raise RuntimeError("reference 审计缺少保存后 tokenizer 文件指纹")
    for required_filename in ("tokenizer.json", "tokenizer_config.json"):
        expected_fingerprint = output_tokenizer_files.get(required_filename)
        if not isinstance(expected_fingerprint, dict):
            raise RuntimeError(f"reference 审计缺少 {required_filename} 指纹")
        actual = file_fingerprint(path / required_filename)
        if actual["sha256"] != expected_fingerprint.get("sha256"):
            raise RuntimeError(f"reference tokenizer 文件已变化：{path / required_filename}")
    return audit


def _load_base(tokenizer: Any, *, device_map: str | dict[str, Any] | None) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=device_map,
    )
    model.resize_token_embeddings(len(tokenizer))
    return model


def load_sft_policy(
    *,
    reference_path: Path | str = ADAPTER_NATIVE_REFERENCE,
    is_trainable: bool,
    device_map: str | dict[str, Any] | None = None,
    device: Any | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """加载原始 BF16 基座与 checkpoint-40704；训练时保持 default adapter 可训练。"""

    from peft import PeftModel

    audit = validate_reference(reference_path)
    tokenizer, tokenizer_provenance = load_scafvpa_tokenizer(
        reference_path,
        padding_side="right",
    )
    base = _load_base(tokenizer, device_map=device_map)
    model = PeftModel.from_pretrained(
        base,
        SFT_ADAPTER,
        adapter_name="default",
        is_trainable=is_trainable,
        autocast_adapter_dtype=True,
    )
    if device is not None:
        model.to(device)
    model.set_adapter("default")
    return model, tokenizer, {
        "reference": audit,
        "tokenizer": tokenizer_provenance,
    }


def load_dpo_model(
    adapter_path: Path | str,
    *,
    reference_path: Path | str = ADAPTER_NATIVE_REFERENCE,
    device_map: str | dict[str, Any] | None = "auto",
) -> tuple[Any, Any, dict[str, Any]]:
    """加载已审计 SFT policy，再按精确参数名覆盖 DPO 训练状态。"""

    adapter = Path(adapter_path)
    model, tokenizer, provenance = load_sft_policy(
        reference_path=reference_path,
        is_trainable=False,
        device_map=device_map,
    )
    state_audit = load_exact_policy_state(
        model,
        adapter,
        source_reference_audit=provenance["reference"],
    )
    model.set_adapter("default")
    model.eval()
    return model, tokenizer, state_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="验证并加载 ScafVPA 最终 SFT+DPO adapter")
    parser.add_argument("--adapter-path", type=Path, required=True, help="DPO final_adapter 目录")
    parser.add_argument(
        "--reference-path",
        type=Path,
        default=ADAPTER_NATIVE_REFERENCE,
        help="已审计 adapter-native reference 清单目录",
    )
    args = parser.parse_args()
    model, tokenizer, state_audit = load_dpo_model(
        args.adapter_path,
        reference_path=args.reference_path,
    )
    print(
        json.dumps(
            {
                "状态": "加载成功",
                "模式": "adapter-native SFT+DPO continuation",
                "model_class": type(model).__name__,
                "tokenizer_length": len(tokenizer),
                "adapters": sorted(model.peft_config),
                "policy_state_load_audit": state_audit,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
