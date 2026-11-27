"""保存并重载 DPO 后精确命名的可训练 policy 参数。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from shared.runtime_support.dpo_candidate_io import file_fingerprint, read_json, stable_json_sha256, write_json_atomic


SCHEMA_VERSION = "scafvpa_dpo_exact_named_policy_state_v1"
STATE_FILENAME = "policy_trainable_state.safetensors"
MANIFEST_FILENAME = "policy_state_manifest.json"


def _is_default_adapter_parameter(name: str) -> bool:
    return ".default." in name or name.endswith(".default")


def _tensor_specs(state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": int(tensor.numel()),
        }
        for name, tensor in sorted(state.items())
    }


def collect_trainable_parameter_state(
    model: Any,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """按完整 ``named_parameters`` 名称复制全部 default 可训练参数。"""

    state: dict[str, Any] = {}
    unexpected = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if not _is_default_adapter_parameter(name):
            unexpected.append(name)
            continue
        state[name] = parameter.detach().cpu().contiguous().clone()
    if unexpected:
        raise RuntimeError(
            "发现 default adapter 之外的可训练参数，禁止保存不完整 policy："
            f"{unexpected[:20]}"
        )
    if not state:
        raise RuntimeError("没有找到可保存的 default adapter 可训练参数")
    if not any("lora_" in name for name in state):
        raise RuntimeError("精确 policy-state 缺少 LoRA 可训练参数")
    if not any("trainable_tokens_delta" in name for name in state):
        raise RuntimeError("精确 policy-state 缺少扩展 token 可训练参数")
    return state, _tensor_specs(state)


def apply_exact_parameter_state(
    model: Any,
    state: Mapping[str, Any],
    tensor_specs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """按完整参数名覆盖已加载的 SFT policy，并逐张量验证零误差。"""

    import torch

    state_names = set(state)
    spec_names = set(tensor_specs)
    if state_names != spec_names:
        raise RuntimeError(
            "policy state 与 manifest 参数集合不一致："
            f"state_only={sorted(state_names - spec_names)[:20]} "
            f"manifest_only={sorted(spec_names - state_names)[:20]}"
        )
    parameters = dict(model.named_parameters())
    missing = sorted(state_names - set(parameters))
    if missing:
        raise RuntimeError(f"目标 SFT policy 缺少精确命名参数：{missing[:20]}")

    maximum = 0.0
    total_numel = 0
    with torch.no_grad():
        for name in sorted(state):
            source = state[name]
            target = parameters[name]
            spec = tensor_specs[name]
            expected_shape = tuple(int(value) for value in spec["shape"])
            expected_dtype = str(spec["dtype"])
            if tuple(source.shape) != expected_shape:
                raise RuntimeError(
                    f"policy state shape 与 manifest 不一致：{name}，"
                    f"state={tuple(source.shape)} manifest={expected_shape}"
                )
            if str(source.dtype) != expected_dtype:
                raise RuntimeError(
                    f"policy state dtype 与 manifest 不一致：{name}，"
                    f"state={source.dtype} manifest={expected_dtype}"
                )
            if tuple(target.shape) != expected_shape:
                raise RuntimeError(
                    f"目标 SFT policy 参数 shape 不一致：{name}，"
                    f"target={tuple(target.shape)} saved={expected_shape}"
                )
            if str(target.dtype) != expected_dtype:
                raise RuntimeError(
                    f"目标 SFT policy 参数 dtype 不一致：{name}，"
                    f"target={target.dtype} saved={expected_dtype}"
                )
            target.copy_(source.to(device=target.device))
            error = float(
                torch.max(
                    torch.abs(target.detach().float().cpu() - source.detach().float().cpu())
                ).item()
            )
            maximum = max(maximum, error)
            total_numel += int(target.numel())
    if maximum != 0.0:
        raise RuntimeError(f"精确命名 policy 参数覆盖后仍有误差：{maximum}")
    return {
        "mode": "exact_named_parameter_overlay_on_audited_sft",
        "parameter_count": len(state),
        "parameter_numel": total_numel,
        "parameter_max_abs_error": maximum,
        "missing_parameter_count": 0,
        "unexpected_state_parameter_count": 0,
        "parameter_names": sorted(state),
    }


def save_exact_policy_state(
    model: Any,
    output_dir: Path,
    *,
    source_reference_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """把精确命名的可训练参数写为 safetensors，并绑定 SFT reference。"""

    from safetensors.torch import save_file

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise RuntimeError(f"最终 policy-state 目录已存在，禁止原地覆盖：{output_dir}")
    state, specs = collect_trainable_parameter_state(model)
    output_dir.mkdir(parents=True, exist_ok=False)
    state_path = output_dir / STATE_FILENAME
    temporary_path = output_dir / ".policy_trainable_state.tmp.safetensors"
    save_file(state, str(temporary_path), metadata={"format": "pt"})
    temporary_path.replace(state_path)
    state_fingerprint = file_fingerprint(state_path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_reference_manifest_sha256": stable_json_sha256(source_reference_audit),
        "state_file": {
            "filename": STATE_FILENAME,
            "bytes": state_fingerprint["bytes"],
            "sha256": state_fingerprint["sha256"],
        },
        "parameter_count": len(state),
        "parameter_numel": sum(int(tensor.numel()) for tensor in state.values()),
        "tensors": specs,
    }
    write_json_atomic(output_dir / MANIFEST_FILENAME, manifest)
    return {
        "mode": "exact_named_parameter_state",
        "schema_version": SCHEMA_VERSION,
        "parameter_count": manifest["parameter_count"],
        "parameter_numel": manifest["parameter_numel"],
        "state_file": state_fingerprint,
        "manifest_file": file_fingerprint(output_dir / MANIFEST_FILENAME),
    }


def load_exact_policy_state(
    model: Any,
    policy_dir: Path | str,
    *,
    source_reference_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """验证来源清单和文件指纹后，把 policy-state 覆盖到原始 SFT policy。"""

    from safetensors.torch import load_file

    policy_dir = Path(policy_dir)
    manifest_path = policy_dir / MANIFEST_FILENAME
    state_path = policy_dir / STATE_FILENAME
    if not manifest_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(
            f"最终 policy-state 缺少 {MANIFEST_FILENAME} 或 {STATE_FILENAME}：{policy_dir}"
        )
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"最终 policy-state schema 异常：{manifest.get('schema_version')}")
    current_reference_hash = stable_json_sha256(source_reference_audit)
    if manifest.get("source_reference_manifest_sha256") != current_reference_hash:
        raise RuntimeError("最终 policy-state 绑定的 SFT reference 与当前已审计 reference 不一致")
    expected_file = manifest.get("state_file")
    if not isinstance(expected_file, dict):
        raise RuntimeError("policy-state manifest 缺少 state_file 指纹")
    if expected_file.get("filename") != STATE_FILENAME:
        raise RuntimeError("policy-state manifest 的 state_file 文件名异常")
    actual_file = file_fingerprint(state_path)
    if (
        expected_file.get("sha256") != actual_file["sha256"]
        or int(expected_file.get("bytes", -1)) != actual_file["bytes"]
    ):
        raise RuntimeError("policy-state safetensors 文件指纹与 manifest 不一致")
    specs = manifest.get("tensors")
    if not isinstance(specs, dict):
        raise RuntimeError("policy-state manifest 缺少 tensors")
    state = load_file(str(state_path), device="cpu")
    audit = apply_exact_parameter_state(model, state, specs)
    if audit["parameter_count"] != int(manifest.get("parameter_count", -1)):
        raise RuntimeError("policy-state 参数数量与 manifest 不一致")
    if audit["parameter_numel"] != int(manifest.get("parameter_numel", -1)):
        raise RuntimeError("policy-state 参数总量与 manifest 不一致")
    audit["schema_version"] = SCHEMA_VERSION
    audit["state_file"] = actual_file
    audit["manifest_file"] = file_fingerprint(manifest_path)
    return audit
