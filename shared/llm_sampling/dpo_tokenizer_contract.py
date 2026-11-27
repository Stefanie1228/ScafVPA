"""统一加载并审计 ScafVPA 使用的 Transformers 5 tokenizer。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from shared.runtime_support.dpo_candidate_io import file_fingerprint


TOKENIZER_REQUIRED_FILES = ("tokenizer.json", "tokenizer_config.json")
BOUNDARY_TOKENS = ("<crystal>", "</crystal>")


def _runtime_type_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _require_tokenizer_files(
    tokenizer_path: Path,
) -> dict[str, dict[str, Any]]:
    if not tokenizer_path.is_dir():
        raise FileNotFoundError(f"tokenizer 目录不存在：{tokenizer_path}")
    result = {}
    for name in TOKENIZER_REQUIRED_FILES:
        path = tokenizer_path / name
        if not path.is_file():
            raise FileNotFoundError(f"tokenizer 契约文件不存在：{path}")
        result[name] = file_fingerprint(path)
    return result


def validate_tokenizer_instance(
    tokenizer: Any,
    *,
    padding_side: str,
    meta: Mapping[str, Any] | None = None,
    require_persisted_special_tokens: bool = True,
) -> dict[str, Any]:
    """验证真实 backend、特殊 token 和可选的 SFT 静态契约。"""

    if padding_side not in {"left", "right"}:
        raise ValueError(
            "padding_side 只能为 left 或 right："
            f"实际为 {padding_side!r}"
        )

    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    if not isinstance(tokenizer, TokenizersBackend):
        raise RuntimeError(
            "tokenizer 运行时类型不是 Transformers TokenizersBackend："
            f"实际为 {_runtime_type_name(tokenizer)}"
        )
    if getattr(tokenizer, "is_fast", None) is not True:
        raise RuntimeError(
            "tokenizer.is_fast 契约不成立："
            f"实际为 {getattr(tokenizer, 'is_fast', None)!r}，期望为 True"
        )
    if getattr(tokenizer, "backend", None) != "tokenizers":
        raise RuntimeError(
            "tokenizer.backend 契约不成立："
            f"实际为 {getattr(tokenizer, 'backend', None)!r}，"
            "期望为 'tokenizers'"
        )

    tokenizer.padding_side = padding_side
    if getattr(tokenizer, "padding_side", None) != padding_side:
        raise RuntimeError(
            "tokenizer padding_side 设置失败："
            f"实际为 {getattr(tokenizer, 'padding_side', None)!r}，"
            f"期望为 {padding_side!r}"
        )

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token = getattr(tokenizer, "pad_token", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    validate_special_tokens = (
        require_persisted_special_tokens or meta is not None
    )
    if validate_special_tokens:
        if eos_token_id is None:
            raise RuntimeError("tokenizer 缺少 EOS ID")
        if pad_token is None or pad_token_id is None:
            raise RuntimeError(
                "tokenizer 缺少已持久化的 PAD token 或 PAD ID"
            )
        if int(pad_token_id) == int(eos_token_id):
            raise RuntimeError(
                "tokenizer PAD ID 不能等于 EOS ID："
                f"实际均为 {pad_token_id}"
            )

    boundary_tokens: list[str] = []
    boundary_token_ids: list[int] = []
    if meta is not None:
        if "tokenizer_len" not in meta:
            raise RuntimeError("SFT meta 缺少 tokenizer_len")
        expected_length = int(meta["tokenizer_len"])
        actual_length = len(tokenizer)
        if actual_length != expected_length:
            raise RuntimeError(
                "tokenizer 长度与 SFT meta 不一致："
                f"实际为 {actual_length}，期望为 {expected_length}"
            )

        if "pad_token_id" not in meta:
            raise RuntimeError("SFT meta 缺少 pad_token_id")
        expected_pad_id = int(meta["pad_token_id"])
        if int(pad_token_id) != expected_pad_id:
            raise RuntimeError(
                "tokenizer PAD ID 与 SFT meta 不一致："
                f"实际为 {pad_token_id}，期望为 {expected_pad_id}"
            )
        expected_pad_token = meta.get("pad_token")
        if expected_pad_token is not None and pad_token != expected_pad_token:
            raise RuntimeError(
                "tokenizer PAD token 与 SFT meta 不一致："
                f"实际为 {pad_token!r}，期望为 {expected_pad_token!r}"
            )

        boundary = meta.get("boundary_token_info")
        if not isinstance(boundary, Mapping):
            raise RuntimeError("SFT meta 缺少有效的 boundary_token_info")
        tokens = boundary.get("tokens")
        token_ids = boundary.get("token_ids")
        if list(tokens or []) != list(BOUNDARY_TOKENS):
            raise RuntimeError(
                "SFT meta boundary tokens 不一致："
                f"实际为 {tokens!r}，期望为 {list(BOUNDARY_TOKENS)!r}"
            )
        if not isinstance(token_ids, list) or len(token_ids) != len(tokens):
            raise RuntimeError(
                "SFT meta boundary token_ids 无效："
                f"实际为 {token_ids!r}"
            )

        boundary_tokens = list(tokens)
        expected_boundary_ids = [int(value) for value in token_ids]
        for token, expected_id in zip(
            boundary_tokens,
            expected_boundary_ids,
        ):
            actual_id = int(tokenizer.convert_tokens_to_ids(token))
            if actual_id != expected_id:
                raise RuntimeError(
                    f"boundary token ID 不一致：token={token!r}，"
                    f"实际为 {actual_id}，期望为 {expected_id}"
                )
            encoded = [
                int(value)
                for value in tokenizer.encode(
                    token,
                    add_special_tokens=False,
                )
            ]
            if encoded != [actual_id]:
                raise RuntimeError(
                    f"boundary token 不是原子 token：token={token!r}，"
                    f"实际编码为 {encoded}，期望为 {[actual_id]}"
                )
            decoded = tokenizer.decode(
                [actual_id],
                skip_special_tokens=True,
            )
            if decoded != token:
                raise RuntimeError(
                    f"boundary token 解码不可见：token={token!r}，"
                    f"实际解码为 {decoded!r}"
                )
            boundary_token_ids.append(actual_id)

    def optional_int(value: Any) -> int | None:
        return None if value is None else int(value)

    return {
        "class": type(tokenizer).__qualname__,
        "module": type(tokenizer).__module__,
        "runtime_type": _runtime_type_name(tokenizer),
        "mro": [
            f"{cls.__module__}.{cls.__qualname__}"
            for cls in type(tokenizer).__mro__
        ],
        "is_fast": tokenizer.is_fast,
        "backend": tokenizer.backend,
        "padding_side": tokenizer.padding_side,
        "tokenizer_length": len(tokenizer),
        "vocab_size": optional_int(
            getattr(tokenizer, "vocab_size", None)
        ),
        "bos_token": getattr(tokenizer, "bos_token", None),
        "bos_token_id": optional_int(
            getattr(tokenizer, "bos_token_id", None)
        ),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "eos_token_id": optional_int(eos_token_id),
        "pad_token": pad_token,
        "pad_token_id": optional_int(pad_token_id),
        "boundary_tokens": boundary_tokens,
        "boundary_token_ids": boundary_token_ids,
    }


def load_scafvpa_tokenizer(
    tokenizer_path: Path | str,
    *,
    padding_side: str,
    meta: Mapping[str, Any] | None = None,
    require_persisted_special_tokens: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """从本地目录显式加载 TokenizersBackend，并返回审计信息。"""

    path = Path(tokenizer_path).expanduser().resolve()
    fingerprints = _require_tokenizer_files(path)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(path),
        backend="tokenizers",
    )
    provenance = validate_tokenizer_instance(
        tokenizer,
        padding_side=padding_side,
        meta=meta,
        require_persisted_special_tokens=require_persisted_special_tokens,
    )
    provenance["tokenizer_path"] = str(path)
    provenance["tokenizer_files"] = fingerprints
    return tokenizer, provenance
