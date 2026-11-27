"""Shared contracts for the clean 64-bin FlowMatching-feedback DPO experiment.

This module intentionally imports the audited server-side ScafVPA V3 source
instead of copying parser/model-loading logic into FlowLLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable


ROOT = Path("/yourpath")
DEFAULT_RUN_ROOT = Path(
    os.environ.get(
        "SCAFDPO64_RUN_ROOT",
        "/yourpath",
    )
)

SCAF_ROOT = Path('/yourpath')
BASE_MODEL = Path("/yourpath")
TOKENIZER = Path("/yourpath")
SFT_META = Path("/yourpath")
SFT_VALIDATION = Path("/yourpath")
SFT_ADAPTER = Path(
    "/yourpath"
)
# Kept only so the already-running transfer experiment remains reproducible.
# The clean experiment never resolves this path for either Round0 or Fresh.
LEGACY_DPO_ADAPTER = Path("/yourpath")
DPO_REFERENCE = Path(
    "/yourpath"
)
FLOW_DPO_ADAPTER = Path("/yourpath")
POLICY_ROLES = ("sft_round0", "flow_dpo_fresh")
BIN_CONFIG = Path(
    "/yourpath"
)
PARSER_CONTRACT = Path(
    "/yourpath"
)
PROMPT_CONTRACT = Path(
    "/yourpath"
)
SCALER_CONTRACT = Path(
    "/yourpath"
)
PREFERENCE_CONTRACT = Path(
    "/yourpath"
)

EXPECTED_BINS = {"coord_bins": 64, "ratio_bins": 16, "volume_bins": 32}
EXPECTED_TOKENIZER = {
    "length": 32_003,
    "pad_token_id": 32_000,
    "eos_token_id": 2,
    "boundary_token_ids": [32_001, 32_002],
}
ASSET_LOCK = DEFAULT_RUN_ROOT / "contracts" / "scafvpa64_asset_lock.json"
MP20_STANDARDIZED_TRAIN = Path(
    "/yourpath"
)
MP20_COV_TEST_FLOWLLM = ROOT / "test.csv"
MP_HULL = Path("/yourpath")


@lru_cache(maxsize=1)
def _scaf_modules() -> tuple[Any, Any, Any]:
    if not SCAF_ROOT.is_dir():
        raise FileNotFoundError(f"64-bin ScafVPA source not found: {SCAF_ROOT}")
    source = str(SCAF_ROOT)
    if source not in sys.path:
        sys.path.insert(0, source)
    import shared.llm_sampling.ScafVPA_Sample as sample
    import shared.scaffold_decompiler.Decompiler as decompiler
    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    return sample, decompiler, stage2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    """Hash relative paths and bytes for every regular file in a frozen asset directory."""

    root = Path(path)
    digest = hashlib.sha256()
    files = sorted(
        item
        for item in root.rglob("*")
        if item.is_file()
        and "__pycache__" not in item.parts
        and not item.name.endswith((".sha256", ".tmp"))
    )
    if not files:
        raise ValueError(f"asset directory contains no files: {root}")
    for file_path in files:
        digest.update(file_path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def file_fingerprint(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path.resolve()),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def tree_fingerprint(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = [
        item
        for item in path.rglob("*")
        if item.is_file()
        and "__pycache__" not in item.parts
        and not item.name.endswith((".sha256", ".tmp"))
    ]
    if not files:
        raise RuntimeError(f"asset directory contains no regular files: {path}")
    return {
        "path": str(path.resolve()),
        "files": len(files),
        "bytes": sum(int(item.stat().st_size) for item in files),
        "sha256": sha256_tree(path),
    }


def validate_prompt_ranges(prompt: str) -> dict[str, str]:
    """Field-aware audit of the 64/16/32 numeric grammar in the frozen prompt."""

    patterns = {
        "coord": r"coord(?:inate)?s?.{0,200}?\[\s*0\s*,\s*63\s*\]",
        "ratio": r"ratio.{0,200}?\[\s*0\s*,\s*15\s*\]",
        # The frozen SFT template calls this field ``vol_bin``.  Accept the
        # descriptive ``volume`` spelling as well, but keep the numeric range
        # exact so a 32-bin/64-bin contract mix-up still fails closed.
        "volume": r"(?:vol_bin|volume).{0,200}?\[\s*0\s*,\s*31\s*\]",
    }
    matched: dict[str, str] = {}
    for field, pattern in patterns.items():
        result = re.search(pattern, prompt, flags=re.IGNORECASE | re.DOTALL)
        if result is None:
            raise RuntimeError(
                f"64-bin prompt does not declare the required {field} range; "
                f"expected pattern={pattern!r}"
            )
        matched[field] = result.group(0)
    return matched


def freeze_asset_lock() -> dict[str, Any]:
    """Create the first-run server lock, then fail closed on every later resume."""

    file_assets = {
        "sft_meta": SFT_META,
        "sft_validation": SFT_VALIDATION,
        "bin_config": BIN_CONFIG,
        "parser_contract": PARSER_CONTRACT,
        "prompt_contract": PROMPT_CONTRACT,
        "reporting_scaler_contract": SCALER_CONTRACT,
        "reporting_threshold_contract": PREFERENCE_CONTRACT,
        "mp20_standardized_train_64bin": MP20_STANDARDIZED_TRAIN,
        "mp20_cov_test_flowllm": MP20_COV_TEST_FLOWLLM,
        "materials_project_hull": MP_HULL,
        "sample_source": Path("/yourpath") / 'shared/llm_sampling/ScafVPA_Sample.py',
        "decompiler_source": Path("/yourpath") / 'shared/scaffold_decompiler/Decompiler.py',
        "stage2_interface_source": Path("/yourpath") / 'diffusion/structure_refinement/scafvpa_stage2_interface.py',
        "dpo_v2_metrics_source": Path("/yourpath") / 'shared/repair_metrics/dpo_v2_metrics.py',
        "dpo_v2_contracts_source": Path("/yourpath") / 'shared/repair_metrics/dpo_v2_contracts.py',
        "dpo_v2_evaluation_source": Path("/yourpath") / 'shared/rtmp_preference_mining/dpo_v2_evaluation.py',
        "dpo_v3_benchmark_metrics_source": Path("/yourpath") / 'shared/generation_evaluation/dpo_v3_benchmark_metrics.py',
        "dpo_v3_evaluation_source": Path("/yourpath") / 'shared/rtmp_preference_mining/dpo_v3_evaluation.py',
        "dpo_v3_preferences_source": Path("/yourpath") / 'shared/rtmp_preference_mining/dpo_v3_preferences.py',
        "dpo_chgnet_relax_source": Path("/yourpath") / 'shared/physical_relaxation/dpo_chgnet_relax.py',
        "dpo_train_source": Path("/yourpath") / 'shared/dpo_policy_optimization/train_dpo.py',
        "dpo_evaluate_source": Path("/yourpath") / 'shared/generation_evaluation/evaluate_dpo_v3.py',
        "dpo_loader_source": Path("/yourpath") / 'shared/dpo_policy_optimization/load_dpo_model.py',
    }
    tree_assets = {
        "base_model": BASE_MODEL,
        "tokenizer": TOKENIZER,
        "sft_adapter": SFT_ADAPTER,
        "dpo_reference": DPO_REFERENCE,
    }
    missing_files = {
        name: str(path) for name, path in file_assets.items() if not path.is_file()
    }
    missing_directories = {
        name: str(path) for name, path in tree_assets.items() if not path.is_dir()
    }
    if missing_files or missing_directories:
        raise FileNotFoundError(
            "MISSING_ASSETS="
            + json.dumps(
                {
                    "files": missing_files,
                    "directories": missing_directories,
                },
                sort_keys=True,
            )
        )
    lock = {
        "schema": "scafdpo64_asset_lock_v1",
        "representation": dict(EXPECTED_BINS),
        "files": {
            name: file_fingerprint(path) for name, path in file_assets.items()
        },
        "trees": {
            name: tree_fingerprint(path) for name, path in tree_assets.items()
        },
    }
    if ASSET_LOCK.is_file():
        frozen = json.loads(ASSET_LOCK.read_text(encoding="utf-8"))
        if frozen != lock:
            raise RuntimeError(
                "64-bin asset lock differs from the live approved assets; "
                f"do not resume this run root: {ASSET_LOCK}"
            )
    else:
        json_dump_atomic(ASSET_LOCK, lock)
    return lock


def json_dump_atomic(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=str,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def bind_rfm0_checkpoint(checkpoint: Path, round_name: str) -> dict[str, Any]:
    """Freeze RFM0 at Round0 and reject a different checkpoint in Fresh."""

    if round_name not in {"round0", "fresh"}:
        raise ValueError("round_name must be round0 or fresh")
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    observed = {
        "schema": "flowdpo64_rfm0_checkpoint_v1",
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
    }
    contract_path = DEFAULT_RUN_ROOT / "contracts" / "rfm0_checkpoint.json"
    if round_name == "round0":
        if contract_path.is_file():
            frozen = json.loads(contract_path.read_text(encoding="utf-8"))
            if frozen != observed:
                raise RuntimeError(
                    f"Round0 RFM0 differs from the frozen contract: {contract_path}"
                )
        else:
            json_dump_atomic(contract_path, observed)
        return observed
    if not contract_path.is_file():
        raise RuntimeError(
            f"Fresh requires the Round0 RFM0 contract before refinement: {contract_path}"
        )
    frozen = json.loads(contract_path.read_text(encoding="utf-8"))
    if frozen != observed:
        raise RuntimeError(
            "Fresh must use the exact Round0 RFM0 path and SHA256: "
            f"observed={observed}, frozen={frozen}"
        )
    return frozen


def resolve_eval_root(eval_root: Path | str, round_name: str) -> Path:
    """Bind each evaluation arm to its dedicated directory under this run."""

    if round_name not in {"round0", "fresh"}:
        raise ValueError("round_name must be round0 or fresh")
    observed = Path(eval_root).resolve()
    expected = (DEFAULT_RUN_ROOT / round_name / "eval").resolve()
    if observed != expected:
        raise ValueError(
            f"{round_name} eval root must be {expected}, got {observed}"
        )
    return observed


def resolve_policy_adapter(
    policy_role: str,
    explicit_adapter_path: Path | str | None = None,
) -> Path:
    """Resolve one of the two causally valid policies for the clean experiment."""

    role = str(policy_role)
    if role not in POLICY_ROLES:
        raise ValueError(f"unsupported policy_role={role!r}; expected one of {POLICY_ROLES}")
    expected = SFT_ADAPTER if role == "sft_round0" else FLOW_DPO_ADAPTER
    resolved = Path(explicit_adapter_path).resolve() if explicit_adapter_path else expected.resolve()
    if role == "sft_round0" and resolved != SFT_ADAPTER.resolve():
        raise ValueError(
            "sft_round0 must use the frozen checkpoint-40704 SFT adapter: "
            f"{resolved} != {SFT_ADAPTER.resolve()}"
        )
    if role == "flow_dpo_fresh" and resolved == LEGACY_DPO_ADAPTER.resolve():
        raise ValueError("flow_dpo_fresh cannot use the legacy ScafVPA DPO adapter")
    if role == "flow_dpo_fresh" and resolved != FLOW_DPO_ADAPTER.resolve():
        raise ValueError(
            "flow_dpo_fresh must use this run's FlowMatching-feedback DPO adapter: "
            f"{resolved} != {FLOW_DPO_ADAPTER.resolve()}"
        )
    return resolved


@lru_cache(maxsize=8)
def validate_assets(
    policy_role: str = "sft_round0",
    explicit_adapter_path: str | None = None,
    require_benchmark_contracts: bool = False,
) -> dict[str, Any]:
    policy_adapter = resolve_policy_adapter(policy_role, explicit_adapter_path)
    required = {
        "scaf_root": SCAF_ROOT,
        "sample_source": Path("/yourpath") / 'shared/llm_sampling/ScafVPA_Sample.py',
        "decompiler_source": Path("/yourpath") / 'shared/scaffold_decompiler/Decompiler.py',
        "stage2_interface_source": Path("/yourpath") / 'diffusion/structure_refinement/scafvpa_stage2_interface.py',
        "dpo_loader_source": Path("/yourpath") / 'shared/dpo_policy_optimization/load_dpo_model.py',
        "base_model": BASE_MODEL,
        "tokenizer": TOKENIZER,
        "sft_meta": SFT_META,
        "sft_validation": SFT_VALIDATION,
        "sft_adapter": SFT_ADAPTER,
        "policy_adapter": policy_adapter,
        "dpo_reference": DPO_REFERENCE,
        "bin_config": BIN_CONFIG,
        "parser_contract": PARSER_CONTRACT,
        "prompt_contract": PROMPT_CONTRACT,
    }
    if require_benchmark_contracts:
        required.update(
            benchmark_scaler_contract=SCALER_CONTRACT,
            benchmark_preference_contract=PREFERENCE_CONTRACT,
        )
    missing = [f"{name}={path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing frozen 64-bin assets: " + "; ".join(missing))

    sample, _, _ = _scaf_modules()
    from shared.runtime_support.scafvpa_64bin_contract import validate_64bin_sft_assets
    from shared.dpo_policy_optimization.prepare_adapter_native_reference import BASE_MODEL as DPO_BOUND_BASE_MODEL, DEFAULT_OUTPUT as DPO_BOUND_REFERENCE, SFT_ADAPTER as DPO_BOUND_SFT_ADAPTER, SFT_META as DPO_BOUND_SFT_META, TOKENIZER_PATH as DPO_BOUND_TOKENIZER
    from shared.runtime_support.dpo_candidate_io import stable_json_sha256
    from shared.llm_sampling.dpo_tokenizer_contract import load_scafvpa_tokenizer
    from shared.dpo_policy_optimization.load_dpo_model import validate_reference

    sft_asset_contract = validate_64bin_sft_assets()

    bound_paths = {
        "base_model": (DPO_BOUND_BASE_MODEL, BASE_MODEL),
        "sft_adapter": (DPO_BOUND_SFT_ADAPTER, SFT_ADAPTER),
        "tokenizer": (DPO_BOUND_TOKENIZER, TOKENIZER),
        "sft_meta": (DPO_BOUND_SFT_META, SFT_META),
        "dpo_reference": (DPO_BOUND_REFERENCE, DPO_REFERENCE),
    }
    for label, (observed, expected) in bound_paths.items():
        if Path(observed).resolve() != expected.resolve():
            raise ValueError(
                f"DPO reference binds a different {label}: {observed} != {expected}"
            )
    meta = sample.json_load(SFT_META)
    contract = sample.validate_bin_and_parser_contract(meta, BIN_CONFIG, PARSER_CONTRACT)
    bins = {
        key: int(contract["bin_config"].get(key, -1)) for key in EXPECTED_BINS
    }
    if bins != EXPECTED_BINS:
        raise RuntimeError(
            f"64-bin representation mismatch: observed={bins}, expected={EXPECTED_BINS}"
        )
    prompt = sample.load_prompt_from_meta(meta)
    prompt_ranges = validate_prompt_ranges(prompt)
    prompt_contract = sample.json_load(PROMPT_CONTRACT)
    observed_prompt_contract_sha = prompt_contract.get("prompt_contract_sha256")
    prompt_contract_payload = {
        key: value for key, value in prompt_contract.items() if key != "prompt_contract_sha256"
    }
    if stable_json_sha256(prompt_contract_payload) != observed_prompt_contract_sha:
        raise ValueError("prompt_contract_v3 SHA mismatch")
    expected_prompt_contract = {
        "schema": "scafvpa_prompt_contract_v3",
        "trl_version": "1.0.0",
        "prompt_transform": "prompt.rstrip() + '\\n'",
        "max_length": 1024,
        "scientific_truncation_policy": "forbidden_by_preflight",
        "add_special_tokens": False,
        "padding_side": "right",
        "completion_includes_eos": True,
    }
    for key, expected_value in expected_prompt_contract.items():
        if prompt_contract.get(key) != expected_value:
            raise ValueError(
                f"unexpected prompt_contract_v3 field {key}: "
                f"{prompt_contract.get(key)!r} != {expected_value!r}"
            )
    tokenizer, tokenizer_audit = load_scafvpa_tokenizer(
        TOKENIZER,
        padding_side="right",
        meta=meta,
    )
    observed_tokenizer = {
        "length": len(tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "boundary_token_ids": list(tokenizer_audit.get("boundary_token_ids", [])),
    }
    if observed_tokenizer != EXPECTED_TOKENIZER:
        raise RuntimeError(
            "64-bin tokenizer contract mismatch: "
            f"observed={observed_tokenizer}, expected={EXPECTED_TOKENIZER}"
        )
    try:
        reference_audit = validate_reference(DPO_REFERENCE)
    except RuntimeError as exc:
        if "adapter-native reference is not the fixed 64-bin SFT policy" in str(exc):
            raise RuntimeError(
                "REFERENCE_REBUILD_REQUIRED: the saved adapter-native reference audit "
                "was created from a different absolute base-model path. Run Step 0R "
                "from 修改记录/921主实验_改3.md, then rerun Step 0. "
                f"reference={DPO_REFERENCE}; approved_base={BASE_MODEL}"
            ) from exc
        raise
    return {
        "paths": {key: str(value) for key, value in required.items()},
        "hashes": {
            "sft_meta": sha256_file(SFT_META),
            "base_model_tree": sha256_tree(BASE_MODEL),
            "tokenizer_tree": sha256_tree(TOKENIZER),
            "sft_adapter_tree": sha256_tree(SFT_ADAPTER),
            "policy_adapter_tree": sha256_tree(policy_adapter),
            "dpo_reference_tree": sha256_tree(DPO_REFERENCE),
            "bin_config": contract["bin_config_sha256"],
            "parser_contract": contract["parser_contract_sha256"],
            "prompt_contract": sha256_file(PROMPT_CONTRACT),
            "prompt": sample.sha256_text(prompt),
            "sample_source": sha256_file(Path("/yourpath") / 'shared/llm_sampling/ScafVPA_Sample.py'),
            "decompiler_source": sha256_file(Path("/yourpath") / 'shared/scaffold_decompiler/Decompiler.py'),
            "stage2_interface_source": sha256_file(
                Path("/yourpath") / 'diffusion/structure_refinement/scafvpa_stage2_interface.py'
            ),
            "dpo_loader_source": sha256_file(Path("/yourpath") / 'shared/dpo_policy_optimization/load_dpo_model.py'),
        },
        "prompt": prompt,
        "prompt_ranges": prompt_ranges,
        "meta": meta,
        "bin_config": contract["bin_config"],
        "sft_asset_contract": sft_asset_contract,
        "tokenizer_contract": tokenizer_audit,
        "reference_audit": reference_audit,
        "policy": {
            "role": str(policy_role),
            "adapter_path": str(policy_adapter),
            "adapter_tree_sha256": sha256_tree(policy_adapter),
            "legacy_dpo_adapter_used": policy_adapter.resolve()
            == LEGACY_DPO_ADAPTER.resolve(),
        },
    }


def seed_everything(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    import numpy as np
    import torch

    # ScafVPA indexed seeds are unsigned 63-bit values, while NumPy's legacy
    # RandomState seed API accepts only uint32.  Torch retains the full seed.
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(
    policy_role: str = "sft_round0",
    explicit_adapter_path: Path | str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be set before model loading")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("64-bin DPO sampling requires a visible CUDA GPU")
    sample, _, _ = _scaf_modules()
    policy_adapter = resolve_policy_adapter(policy_role, explicit_adapter_path)
    audit = validate_assets(
        policy_role,
        str(policy_adapter),
        False,
    )
    args = argparse.Namespace(
        tokenizer_path=TOKENIZER,
        adapter_path=policy_adapter,
        base_model_path=BASE_MODEL,
        bf16=True,
        attn_implementation="auto",
    )
    tokenizer, model, model_info = sample.load_generation_model(args, audit["meta"])
    adapter_info = model_info.get("adapter", {})
    if not adapter_info.get("adapter_loaded"):
        raise RuntimeError(f"{policy_role} adapter was not loaded")
    if (
        policy_role == "flow_dpo_fresh"
        and adapter_info.get("artifact_mode") != "exact_named_policy_state"
    ):
        raise RuntimeError(
            "flow_dpo_fresh did not load through the exact named policy-state path"
        )
    prompt_contract = sample.json_load(PROMPT_CONTRACT)
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if prompt_contract.get(name) != getattr(tokenizer, name, None):
            raise RuntimeError(
                f"generation tokenizer {name} differs from frozen prompt contract: "
                f"{getattr(tokenizer, name, None)!r} != {prompt_contract.get(name)!r}"
            )
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    return model, tokenizer, {
        "policy_role": policy_role,
        "policy_adapter_path": str(policy_adapter),
        "policy_adapter_sha256": audit["hashes"]["policy_adapter_tree"],
        "assets": audit,
        "model_info": model_info,
    }


def reduced_formula(value: str) -> str:
    from pymatgen.core import Composition

    return str(Composition(str(value)).reduced_formula)


def formula_prefix_prompt(frozen_prompt: str, formula: str) -> str:
    """Return the only allowed conditional prefix; generation starts at natoms."""

    formula = reduced_formula(formula)
    return frozen_prompt.rstrip() + f"\n<crystal>\nformula {formula}\n"


def scaffold_prefix_from_prompt(prompt: str) -> str:
    position = str(prompt).rfind("<crystal>")
    if position < 0:
        raise ValueError("generation prompt does not contain <crystal>")
    return str(prompt)[position:]


def formula_conditioning_prefix(prompt: str) -> str | None:
    """Return an open formula prefix, never an instructional tag in the frozen prompt."""

    if not str(prompt).endswith("\n"):
        return None
    tail = scaffold_prefix_from_prompt(prompt) if "<crystal>" in str(prompt) else ""
    lines = tail.splitlines()
    if (
        len(lines) == 2
        and lines[0] == "<crystal>"
        and lines[1].startswith("formula ")
        and lines[1][len("formula ") :].strip()
    ):
        return tail
    return None


def generate_scaffolds(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> list[str]:
    import torch

    if not prompts:
        return []

    def run(batch_prompts: list[str]) -> list[str]:
        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=True,
        )
        device = next(model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        input_width = int(encoded["input_ids"].shape[1])
        kwargs = {
            **encoded,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": True,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
            "remove_invalid_values": True,
            "renormalize_logits": True,
            "stop_strings": ["</crystal>"],
            "tokenizer": tokenizer,
        }
        with torch.inference_mode():
            outputs = model.generate(**kwargs)
        suffixes = tokenizer.batch_decode(
            outputs[:, input_width:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if len(suffixes) != len(batch_prompts):
            raise RuntimeError(
                f"generation batch cardinality mismatch: {len(suffixes)} != {len(batch_prompts)}"
            )
        rebuilt: list[str] = []
        for prompt, suffix in zip(batch_prompts, suffixes):
            prefix = formula_conditioning_prefix(prompt)
            rebuilt.append(prefix + suffix if prefix is not None else suffix)
        return rebuilt

    try:
        return run(prompts)
    except RuntimeError as exc:
        message = str(exc).lower()
        if not any(token in message for token in ("probability tensor contains", "nan", "inf")):
            raise
        torch.cuda.empty_cache()
        results: list[str] = []
        for prompt in prompts:
            try:
                results.extend(run([prompt]))
            except RuntimeError as one_exc:
                one_message = str(one_exc).lower()
                if not any(token in one_message for token in ("probability tensor contains", "nan", "inf")):
                    raise
                results.append(formula_conditioning_prefix(prompt) or "")
                torch.cuda.empty_cache()
        return results


def decode_scaffold(scaffold_text: str) -> tuple[Any, str, dict[str, Any]]:
    sample, decompiler, _ = _scaf_modules()
    audit = validate_assets()
    scaffold, trailing = sample.extract_scaffold_strict({"raw_generation": scaffold_text})
    if trailing:
        raise ValueError("trailing_text_after_end")
    canonical = sample.canonicalize_scaffold_text(scaffold)
    parsed = decompiler.parse_compact_scaffold_row({"token_text": canonical})
    decompiler.validate_compact_elements(parsed)
    decompiler.validate_compact_bins(parsed, audit["bin_config"])
    result = decompiler.decompile_scaffold_text_to_structure(canonical, audit["bin_config"])
    return result["structure"], canonical, parsed


def ensure_flowmm_niggli_domain(structure: Any) -> Any:
    """Mirror the lattice-angle support asserted by FlowMM LatticeParams."""

    import numpy as np

    reduced = structure.get_reduced_structure(reduction_algo="niggli")
    lengths = np.asarray(reduced.lattice.abc, dtype=float)
    angles = np.asarray(reduced.lattice.angles, dtype=float)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("FlowMM Niggli lattice lengths are non-finite or non-positive")
    if not np.isfinite(angles).all() or np.any(angles <= 59.9) or np.any(angles >= 120.1):
        raise ValueError(f"FlowMM lattice angle support failure after Niggli: {angles.tolist()}")
    return reduced


def evaluate_stage2_eligible(
    scaffold_text: str,
    sample_index: int,
    *,
    policy_role: str = "sft_round0",
) -> dict[str, Any]:
    sample, _, _ = _scaf_modules()
    audit = validate_assets()
    record = sample.evaluate_one_generation(
        {
            "sample_id": str(sample_index),
            "raw_generation": scaffold_text,
            "run_tag": "scafdpo64_flowllm_eval",
            "model_name": f"flowdpo64_{policy_role}",
            "temperature": 0.7,
            "top_p": 0.9,
            "seed": 42,
        },
        sample_index=int(sample_index),
        bin_config=audit["bin_config"],
        min_atomic_number=1,
        max_atomic_number_exclusive=100,
        min_natoms=1,
        max_natoms=int(audit["meta"].get("max_natoms_train") or 20),
        require_diffusion_dataset_ready=True,
    )
    if record.get("stage2_interface_success"):
        try:
            structure, _, _ = decode_scaffold(scaffold_text)
            ensure_flowmm_niggli_domain(structure)
            record["flowmm_niggli_domain_success"] = True
        except Exception as exc:
            record["stage2_interface_success"] = False
            record["flowmm_niggli_domain_success"] = False
            record["failed_stage"] = "flowmm_interface"
            record["failure_type"] = "flowmm_niggli_lattice_support"
            record["error"] = str(exc)
    return record


def failure_key(exc: BaseException) -> str:
    sample, _, _ = _scaf_modules()
    _, key = sample.classify_exception(exc)
    return str(key)


def composition_signature(structure: Any) -> Counter[str]:
    return Counter(site.specie.symbol for site in structure)


def audit_paths(paths: Iterable[Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        result[str(path)] = sha256_file(path) if path.is_file() else "directory"
    return result
