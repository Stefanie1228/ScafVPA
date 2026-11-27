"""Single fail-closed asset contract for every future 64-bin ScafVPA run."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from shared.runtime_support.dpo_candidate_io import file_fingerprint, read_json


CODE_ROOT = Path('/yourpath')
SFT_ROOT = Path("/yourpath")
SCAFFOLD_ROOT = Path("/yourpath")
BASE_MODEL = Path("/yourpath")
SFT_ADAPTER = Path("/yourpath")
TOKENIZER_PATH = Path("/yourpath")
SFT_META = Path("/yourpath") / "scafvpa_sft_meta.json"
SFT_TRAIN = Path("/yourpath") / "scafvpa_sft_train.jsonl"
SFT_VALIDATION = Path("/yourpath") / "scafvpa_sft_val.jsonl"
BIN_CONFIG = SCAFFOLD_ROOT / "mp20_preprocessing_bin_config.json"
PARSER_CONTRACT = SCAFFOLD_ROOT / "parser_contract.json"
REFERENCE_TRAIN = SCAFFOLD_ROOT / "mp20_scaffold_train.jsonl"
REFERENCE_VALIDATION = SCAFFOLD_ROOT / "mp20_scaffold_val.jsonl"
ADAPTER_NATIVE_REFERENCE = Path("/yourpath")

def _positive_int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        resolved = int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer, observed={value!r}") from exc
    if resolved <= 0:
        raise RuntimeError(f"{name} must be a positive integer, observed={resolved}")
    return resolved


# These three values define an isolated 64-bin experimental lineage.  Defaults
# preserve the already-completed 800-step experiment byte-for-byte; a new
# experiment must opt in before importing any 64-bin V3 module.
EXPERIMENT_ROOT = Path(os.environ.get("SCAFVPA_64BIN_EXPERIMENT_ROOT", str(SFT_ROOT)))
MATERIALIZATION_ROOT = Path(
    os.environ.get(
        "SCAFVPA_64BIN_MATERIALIZATION_ROOT",
        str(EXPERIMENT_ROOT),
    )
)
DIFFUSION_STEPS = _positive_int_env("SCAFVPA_64BIN_DIFFUSION_STEPS", 800)

_EXPECTED_BINS = {"coord_bins": 64, "ratio_bins": 16, "volume_bins": 32}


def _lexical(path: Path | str) -> str:
    return str(Path(path)).replace("\\", "/").rstrip("/")


def assert_64bin_sft_paths(
    *, adapter: Path | str, tokenizer: Path | str, meta: Path | str, validation: Path | str
) -> None:
    """Reject substitutions before any tokenizer/model/DPO input is loaded."""

    observed = {
        "adapter": _lexical(adapter),
        "tokenizer": _lexical(tokenizer),
        "meta": _lexical(meta),
        "validation": _lexical(validation),
    }
    expected = {
        "adapter": _lexical(SFT_ADAPTER),
        "tokenizer": _lexical(TOKENIZER_PATH),
        "meta": _lexical(SFT_META),
        "validation": _lexical(SFT_VALIDATION),
    }
    mismatch = {key: {"expected": expected[key], "observed": value} for key, value in observed.items() if value != expected[key]}
    if mismatch:
        raise RuntimeError(f"64-bin SFT asset path mismatch: {mismatch}")


def validate_64bin_sft_assets() -> dict[str, Any]:
    """Verify the four mutually bound SFT assets and the 64/16/32 bin file."""

    assert_64bin_sft_paths(
        adapter=SFT_ADAPTER, tokenizer=TOKENIZER_PATH, meta=SFT_META, validation=SFT_VALIDATION
    )
    required = {
        "base_model_config": BASE_MODEL / "config.json",
        "adapter_config": SFT_ADAPTER / "adapter_config.json",
        "adapter_tensor": SFT_ADAPTER / "adapter_model.safetensors",
        "tokenizer_json": TOKENIZER_PATH / "tokenizer.json",
        "tokenizer_config": TOKENIZER_PATH / "tokenizer_config.json",
        "sft_meta": SFT_META,
        "sft_validation": SFT_VALIDATION,
        "bin_config": BIN_CONFIG,
        "parser_contract": PARSER_CONTRACT,
    }
    missing = {name: str(path) for name, path in required.items() if not path.is_file()}
    if missing:
        raise FileNotFoundError(f"64-bin SFT contract is missing required assets: {missing}")
    meta = read_json(SFT_META)
    bin_config = read_json(BIN_CONFIG)
    observed_bins = {name: int(bin_config.get(name, -1)) for name in _EXPECTED_BINS}
    if observed_bins != _EXPECTED_BINS:
        raise RuntimeError(f"64-bin bin configuration mismatch: expected={_EXPECTED_BINS}, observed={observed_bins}")
    if _lexical(meta.get("bin_config_path", "")) != _lexical(BIN_CONFIG):
        raise RuntimeError("64-bin SFT meta points to a different bin_config_path")
    if str(meta.get("bin_config_sha256", "")) != file_fingerprint(BIN_CONFIG)["sha256"]:
        raise RuntimeError("64-bin SFT meta bin_config_sha256 does not match the live 64-bin file")
    return {
        "schema": "scafvpa_64bin_sft_asset_contract_v1",
        "bin_counts": observed_bins,
        "paths": {name: str(path) for name, path in required.items()},
        "fingerprints": {name: file_fingerprint(path) for name, path in required.items()},
        "sft_meta_prompt_sha256": meta.get("prompt_sha256"),
    }


def assert_reference_audit_is_64bin(audit: Mapping[str, Any]) -> None:
    """Ensure an adapter-native audit is bound to this exact 64-bin SFT set."""

    expected = {
        # prepare_adapter_native_reference.py stores Path.resolve() values.
        # Canonicalize this side too, so a sanctioned base-model symlink and
        # its real filesystem target are treated as the same immutable asset.
        "base_model_path": _lexical(BASE_MODEL.resolve()),
        "sft_adapter_path": _lexical(SFT_ADAPTER.resolve()),
        "tokenizer_source_path": _lexical(TOKENIZER_PATH.resolve()),
    }
    actual = {key: _lexical(Path(str(audit.get(key, ""))).resolve()) for key in expected}
    if actual != expected:
        raise RuntimeError(f"adapter-native reference is not the fixed 64-bin SFT policy: {actual}")
    validation = audit.get("validation_source")
    if not isinstance(validation, Mapping):
        raise RuntimeError("adapter-native reference lacks a validation-source fingerprint")
    if validation.get("sha256") != file_fingerprint(SFT_VALIDATION)["sha256"]:
        raise RuntimeError("adapter-native reference validation source is not the fixed 64-bin validation JSONL")
