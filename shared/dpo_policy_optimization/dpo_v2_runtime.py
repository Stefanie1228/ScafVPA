"""Prompt, held-out and constrained-decoding runtime contracts for DPO V2."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import textwrap
from typing import Any, Mapping, Sequence

from shared.runtime_support.dpo_candidate_io import package_versions, stable_json_dumps, stable_json_sha256
from shared.dpo_policy_optimization.prepare_sft_reference import expected_input_ids


MAX_LENGTH_V2 = 504
MAX_LENGTH_V3 = 1024
TRL_DPO_V2_VERSION = "1.0.0"


def _source_record(label: str, function: Any) -> tuple[dict[str, Any], str]:
    """Return a reproducible Python-source record for one installed TRL callable."""

    if function is None or not callable(function):
        raise RuntimeError(f"TRL 1.0.0 runtime contract is missing {label}")
    try:
        source = textwrap.dedent(inspect.getsource(function))
        signature = str(inspect.signature(function))
    except (OSError, TypeError, ValueError) as error:
        raise RuntimeError(f"cannot inspect TRL callable {label}: {error}") from error
    return (
        {
            "module": str(getattr(function, "__module__", "")),
            "qualname": str(getattr(function, "__qualname__", "")),
            "signature": signature,
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        },
        source,
    )


def _require_source_semantics(label: str, source: str, fragments: Sequence[str]) -> list[str]:
    """Check version-pinned loss semantics while ignoring formatting whitespace."""

    normalized = "".join(source.split())
    missing = [fragment for fragment in fragments if "".join(fragment.split()) not in normalized]
    if missing:
        raise RuntimeError(
            f"TRL 1.0.0 {label} violates the ScafVPA semantic contract; "
            f"missing normalized source fragments: {missing}"
        )
    return list(fragments)


def build_trl_loss_source_contract_v2(
    *,
    trl_version: str,
    trainer_cls: Any,
    collator_cls: Any,
    selective_log_softmax_fn: Any,
) -> dict[str, Any]:
    """Freeze the actual TRL 1.0.0 DPO execution path, not removed legacy APIs."""

    if str(trl_version) != TRL_DPO_V2_VERSION:
        raise RuntimeError(
            f"DPO V2 requires TRL {TRL_DPO_V2_VERSION}, observed {trl_version!r}"
        )
    callables: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    specifications = (
        ("DPOTrainer._compute_loss", getattr(trainer_cls, "_compute_loss", None)),
        ("DPOTrainer.compute_loss", getattr(trainer_cls, "compute_loss", None)),
        (
            "DPOTrainer.compute_ref_log_probs",
            getattr(trainer_cls, "compute_ref_log_probs", None),
        ),
        (
            "DataCollatorForPreference.torch_call",
            getattr(collator_cls, "torch_call", None),
        ),
        ("trl.trainer.utils.selective_log_softmax", selective_log_softmax_fn),
    )
    for label, function in specifications:
        record, source = _source_record(label, function)
        callables[label] = record
        sources[label] = source

    checks = {
        "DPOTrainer._compute_loss": _require_source_semantics(
            "DPOTrainer._compute_loss",
            sources["DPOTrainer._compute_loss"],
            (
                "shift_completion_mask = completion_mask[..., 1:].contiguous()",
                "per_token_logps[shift_completion_mask == 0] = 0.0",
                "logps = per_token_logps.sum(dim=1)",
                "chosen_logps, rejected_logps = logps.chunk(2, dim=0)",
                "chosen_logratios = chosen_logps - ref_chosen_logps",
                "rejected_logratios = rejected_logps - ref_rejected_logps",
                'if self.f_divergence_type == "reverse_kl":',
                'if loss_type == "sigmoid":',
                "per_sequence_loss = -F.logsigmoid(self.beta * delta_score)",
            ),
        ),
        "DPOTrainer.compute_loss": _require_source_semantics(
            "DPOTrainer.compute_loss",
            sources["DPOTrainer.compute_loss"],
            ("return self._compute_loss(model, inputs, return_outputs)",),
        ),
        "DPOTrainer.compute_ref_log_probs": _require_source_semantics(
            "DPOTrainer.compute_ref_log_probs",
            sources["DPOTrainer.compute_ref_log_probs"],
            (
                "ref_per_token_logps[shift_completion_mask == 0] = 0.0",
                "ref_logps = ref_per_token_logps.sum(dim=1)",
                "ref_chosen_logps, ref_rejected_logps = ref_logps.chunk(2, dim=0)",
                "return ref_chosen_logps, ref_rejected_logps",
            ),
        ),
        "DataCollatorForPreference.torch_call": _require_source_semantics(
            "DataCollatorForPreference.torch_call",
            sources["DataCollatorForPreference.torch_call"],
            (
                "input_ids = prompt_chosen_ids + prompt_rejected_ids",
                "completion_mask = chosen_mask + rejected_mask",
            ),
        ),
    }
    return {
        "schema": "scafvpa_trl_loss_source_contract_v2",
        "trl_version": str(trl_version),
        "implementation_layout": "trl_1_0_0_compute_loss_pipeline",
        "loss_type": "sigmoid",
        "f_divergence_type": "reverse_kl",
        "heldout_primary_reduction": (
            "completion_sequence_log_probability_sum_including_eos"
        ),
        "callables": callables,
        "semantic_validation": {"passed": True, "required_fragments": checks},
    }


def validate_trl_dpo_config_v2(config: Any) -> dict[str, Any]:
    """Reject any resolved TRL setting that changes the approved standard DPO loss."""

    loss_type = getattr(config, "loss_type", None)
    if isinstance(loss_type, str):
        loss_type = [loss_type]
    elif loss_type is not None:
        loss_type = list(loss_type)
    loss_weights = getattr(config, "loss_weights", None)
    if loss_weights is not None:
        loss_weights = list(loss_weights)
    resolved = {
        "beta": getattr(config, "beta", None),
        "loss_type": loss_type,
        "loss_weights": loss_weights,
        "ld_alpha": getattr(config, "ld_alpha", None),
        "f_divergence_type": getattr(config, "f_divergence_type", None),
        "label_smoothing": getattr(config, "label_smoothing", None),
        "use_weighting": getattr(config, "use_weighting", None),
        "sync_ref_model": getattr(config, "sync_ref_model", None),
        "use_liger_kernel": getattr(config, "use_liger_kernel", None),
        "precompute_ref_log_probs": getattr(config, "precompute_ref_log_probs", None),
    }
    expected = {
        "beta": 0.1,
        "loss_type": ["sigmoid"],
        "loss_weights": [1.0],
        "ld_alpha": None,
        "f_divergence_type": "reverse_kl",
        "label_smoothing": 0.0,
        "use_weighting": False,
        "sync_ref_model": False,
        "use_liger_kernel": False,
        "precompute_ref_log_probs": False,
    }
    mismatches = {
        name: {"observed": resolved[name], "expected": expected_value}
        for name, expected_value in expected.items()
        if resolved[name] != expected_value
    }
    if mismatches:
        raise RuntimeError(f"TRL DPO V2 resolved config violates the scientific contract: {mismatches}")
    return {
        "schema": "scafvpa_trl_dpo_resolved_config_v2",
        "passed": True,
        "resolved": resolved,
    }


def prompt_contract_v2(tokenizer: Any, *, trl_version: str | None = None) -> dict[str, Any]:
    version = trl_version if trl_version is not None else package_versions(["trl"])["trl"]
    if version != "1.0.0":
        raise RuntimeError(f"DPO V2 requires TRL 1.0.0, observed {version!r}")
    contract = {
        "schema": "scafvpa_prompt_contract_v2",
        "trl_version": version,
        "prompt_transform": "prompt.rstrip() + '\\n'",
        "max_length": MAX_LENGTH_V2,
        "scientific_truncation_policy": "forbidden_by_preflight",
        "add_special_tokens": False,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "completion_includes_eos": True,
    }
    contract["prompt_contract_sha256"] = stable_json_sha256(contract)
    return contract


def prompt_contract_v3(tokenizer: Any, *, trl_version: str | None = None) -> dict[str, Any]:
    """Freeze the V3-only capacity while retaining V2 token semantics."""

    contract = prompt_contract_v2(tokenizer, trl_version=trl_version)
    contract.pop("prompt_contract_sha256", None)
    contract.update({
        "schema": "scafvpa_prompt_contract_v3",
        "mining_contract_version": "v3",
        "max_length": MAX_LENGTH_V3,
        "max_length_origin": {
            "value": MAX_LENGTH_V3,
            "unit": "tokens",
            "threshold_type": "engineering_frozen_v3",
            "source": "ScafVPA main experiment design; covers real three-group formal L4b observed maximum 514",
            "scope": "origin_D7, g2_v4_k64, g2_v4_k512 DPO and held-out",
            "observed_formal_max_length": 514,
            "approved_capacity": 1024,
        },
    })
    contract["prompt_contract_sha256"] = stable_json_sha256(contract)
    return contract


def _audit_preference_lengths(
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    contract_version: str,
    max_length: int,
) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("preference dataset is empty")
    model_limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_limit, int) and 0 < model_limit < max_length:
        raise RuntimeError(
            f"DPO {contract_version.upper()} max_length={max_length} exceeds tokenizer "
            f"model_max_length={model_limit}"
        )
    observed = 0
    offending = []
    for index, row in enumerate(rows):
        chosen = expected_input_ids(tokenizer, str(row["prompt"]), str(row["chosen"]))
        rejected = expected_input_ids(tokenizer, str(row["prompt"]), str(row["rejected"]))
        chosen_length, rejected_length = len(chosen), len(rejected)
        length = max(chosen_length, rejected_length)
        observed = max(observed, length)
        if length > max_length:
            offending.append({
                "row_index": index,
                "pair_id": row.get("pair_id"),
                "chosen_length": chosen_length,
                "rejected_length": rejected_length,
                "length": length,
            })
    audit = {
        "schema": f"scafvpa_preference_length_audit_{contract_version}",
        "contract_version": contract_version,
        "num_rows": len(rows),
        "max_length": max_length,
        "observed_max_length": observed,
        "headroom_tokens": max_length - observed,
        "offending_rows": offending,
        "truncated_token_count": 0,
        "scientific_truncation_policy": "forbidden_by_preflight",
    }
    if offending:
        raise RuntimeError(
            f"DPO {contract_version.upper()} forbids truncation; "
            f"observed_max_length={observed}, max_length={max_length}, "
            f"offending_count={len(offending)}, offending rows: {offending[:20]}"
        )
    return audit


def audit_preference_lengths_v2(tokenizer: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return _audit_preference_lengths(
        tokenizer, rows, contract_version="v2", max_length=MAX_LENGTH_V2
    )


def audit_preference_lengths_v3(tokenizer: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return _audit_preference_lengths(
        tokenizer, rows, contract_version="v3", max_length=MAX_LENGTH_V3
    )


def completion_token_ids(tokenizer: Any, prompt: str, completion: str) -> tuple[list[int], int]:
    full = expected_input_ids(tokenizer, prompt, completion)
    prompt_ids = []
    if getattr(tokenizer, "bos_token_id", None) is not None:
        prompt_ids.append(int(tokenizer.bos_token_id))
    prompt_ids.extend(tokenizer(prompt.rstrip() + "\n", add_special_tokens=False)["input_ids"])
    start = max(0, len(prompt_ids) - 1)
    return full, start


def completion_log_probability_v2(model: Any, tokenizer: Any, prompt: str, completion: str) -> dict[str, float | int]:
    """Sum completion and EOS causal log-probabilities; prompt and padding are excluded."""

    import torch
    from trl.trainer.utils import selective_log_softmax

    full_ids, start = completion_token_ids(tokenizer, prompt, completion)
    device = next(model.parameters()).device
    tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=False).logits[:, :-1, :]
        labels = tensor[:, 1:]
        # Use the exact helper called by TRL 1.0.0 DPOTrainer._compute_loss so
        # held-out sequence margins and training use the same token-logp kernel.
        token_logps = selective_log_softmax(logits, labels)[0, start:]
    total = float(token_logps.sum().item())
    count = int(token_logps.numel())
    return {
        "sequence_log_probability_sum": total,
        "completion_token_count_including_eos": count,
        "per_token_mean_log_probability": total / count if count else float("nan"),
    }


def heldout_pair_margin_v2(model: Any, tokenizer: Any, row: Mapping[str, str]) -> dict[str, float]:
    chosen = completion_log_probability_v2(model, tokenizer, row["prompt"], row["chosen"])
    rejected = completion_log_probability_v2(model, tokenizer, row["prompt"], row["rejected"])
    return {
        "chosen_sequence_logp_sum": float(chosen["sequence_log_probability_sum"]),
        "rejected_sequence_logp_sum": float(rejected["sequence_log_probability_sum"]),
        "sequence_logp_margin": float(chosen["sequence_log_probability_sum"]) - float(rejected["sequence_log_probability_sum"]),
        "chosen_per_token_mean_logp": float(chosen["per_token_mean_log_probability"]),
        "rejected_per_token_mean_logp": float(rejected["per_token_mean_log_probability"]),
    }


def trl_loss_source_contract() -> dict[str, Any]:
    """Freeze the installed TRL loss implementation before server training starts."""

    import trl
    from trl import DPOTrainer
    from trl.trainer.dpo_trainer import DataCollatorForPreference
    from trl.trainer.utils import selective_log_softmax

    return build_trl_loss_source_contract_v2(
        trl_version=str(trl.__version__),
        trainer_cls=DPOTrainer,
        collator_cls=DataCollatorForPreference,
        selective_log_softmax_fn=selective_log_softmax,
    )


def allowed_set_sha256(token_ids: Sequence[int]) -> str:
    payload = {"schema": "allowed_token_set_v2", "token_ids": sorted(int(value) for value in token_ids)}
    return hashlib.sha256(stable_json_dumps(payload).encode("utf-8")).hexdigest()


def step_state_sha256(*, sample_id: str, step_index: int, prefix_hash: str, grammar_state_sha256: str) -> str:
    return stable_json_sha256({
        "schema": "scafvpa_decoding_step_state_v2",
        "sample_id": sample_id,
        "step_index": int(step_index),
        "prefix_sha256": prefix_hash,
        "grammar_state_sha256": grammar_state_sha256,
    })


def step_provenance_sha256(*, allowed_hash: str, state_hash: str, processor_config_sha256: str) -> str:
    return stable_json_sha256({
        "schema": "scafvpa_decoding_step_provenance_v2",
        "allowed_set_sha256": allowed_hash,
        "step_state_sha256": state_hash,
        "processor_config_sha256": processor_config_sha256,
    })


def fp32_tensor_checksum(tensor: Any) -> dict[str, Any]:
    array = tensor.detach().float().contiguous().cpu().numpy()
    return {
        "dtype": "float32",
        "original_dtype": str(tensor.dtype),
        "shape": list(array.shape),
        "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def paired_processor_replay_step(
    *,
    tokenizer: Any,
    input_length: int,
    input_ids: Any,
    raw_logits: Any,
) -> dict[str, Any]:
    """Replay K64/K512 from the same prefix and raw logits without sampling."""

    import torch
    from shared.llm_sampling.scaffold_constrained_decoding import build_constraint_logits_processor

    processors = {
        64: build_constraint_logits_processor(tokenizer, input_length=input_length, candidate_top_k=64),
        512: build_constraint_logits_processor(tokenizer, input_length=input_length, candidate_top_k=512),
    }
    outputs = {}
    for search_k, processor in processors.items():
        masked = processor(input_ids.clone(), raw_logits.clone())
        audit = processor.audit_records[-1]
        allowed_ids = audit["allowed_token_ids"]
        boolean_mask = torch.zeros(masked.shape[-1], dtype=torch.bool)
        boolean_mask[torch.tensor(allowed_ids, dtype=torch.long)] = True
        outputs[search_k] = {"masked": masked.detach().float().cpu(), "mask": boolean_mask, "audit": audit}
    same_mask = bool(torch.equal(outputs[64]["mask"], outputs[512]["mask"]))
    common = outputs[64]["mask"] & outputs[512]["mask"]
    common_logits_close = bool(torch.allclose(outputs[64]["masked"][0, common], outputs[512]["masked"][0, common], atol=1e-6, rtol=1e-5))
    difference = torch.nonzero(outputs[64]["mask"] != outputs[512]["mask"]).flatten().tolist()
    return {
        "comparison_dtype": "float32",
        "atol": 1e-6,
        "rtol": 1e-5,
        "raw_logits": fp32_tensor_checksum(raw_logits),
        "same_boolean_allowed_mask": same_mask,
        "common_allowed_logits_close": common_logits_close,
        "first_different_token_id": int(difference[0]) if difference else None,
        "k64_allowed_set_sha256": outputs[64]["audit"]["allowed_set_sha256"],
        "k512_allowed_set_sha256": outputs[512]["audit"]["allowed_set_sha256"],
        "k64_allowed_count": int(outputs[64]["audit"]["effective_allowed_candidate_count"]),
        "k512_allowed_count": int(outputs[512]["audit"]["effective_allowed_candidate_count"]),
    }
