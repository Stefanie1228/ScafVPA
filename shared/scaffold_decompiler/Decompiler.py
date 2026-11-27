# -*- coding: utf-8 -*-
"""Decode ScafVPA scaffold tokens into coarse CIF structures.

代码：Decompiler.py，功能：把 Data_Preprocessing.py 生成的 scaffold token 解码为 pymatgen Structure 和 CIF 文件。
代码：Decompiler.py，功能：不把 standardized row 当作必需输入，避免用原始结构辅助恢复而破坏闭环证明。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SCHEMA_VERSION = "scaffold_decompile_v1"
EXPECTED_GRAMMAR_VERSION = "scaffold_grammar_v2_compact_text"
LEGACY_GRAMMAR_VERSION = "scaffold_grammar_v1_angle"
CHEMICAL_SYMBOLS = set(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl "
    "Mc Lv Ts Og".split()
)


class DecompileError(ValueError):
    """代码：DecompileError，功能：表示 scaffold token 无法被严格解析或解码。"""


def json_load(path: Path) -> Dict[str, Any]:
    """代码：json_load，功能：用 UTF-8 读取 JSON 配置文件。"""

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def json_dump(path: Path, data: Dict[str, Any]) -> None:
    """代码：json_dump，功能：用 UTF-8 和中文友好格式写 JSON 文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)


def read_jsonl(path: Path, max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
    """代码：read_jsonl，功能：读取 JSONL，max_rows 用于最小闭环 smoke test。"""

    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if max_rows is not None and line_index >= max_rows:
                break
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """代码：write_jsonl，功能：逐行写 JSONL，避免把大文件拼成一个巨大 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_token(token: str) -> Tuple[str, Optional[str]]:
    """代码：parse_token，功能：把 [KEY=VALUE] 或 [SITE] 解析成 key/value。"""

    if not token.startswith("[") or not token.endswith("]"):
        raise DecompileError(f"Malformed token: {token}")
    body = token[1:-1]
    if "=" not in body:
        return body, None
    key, value = body.split("=", 1)
    return key, value


def token_int(value: Optional[str], token_name: str) -> int:
    """代码：token_int，功能：把 token 字符串值转成整数，失败时给出字段名。"""

    if value is None:
        raise DecompileError(f"{token_name} has no value")
    try:
        return int(value)
    except ValueError as exc:
        raise DecompileError(f"{token_name} must be an integer, got {value!r}") from exc


def split_tokens(row: Dict[str, Any]) -> List[str]:
    """代码：split_tokens，功能：优先读取 tokens 列表，没有时从 token_text 拆分。"""

    tokens = row.get("tokens")
    if isinstance(tokens, list):
        return [str(token) for token in tokens]
    token_text = row.get("token_text")
    if isinstance(token_text, str) and token_text.strip():
        return token_text.split()
    raise DecompileError("row has neither tokens list nor token_text")


def parse_global_tokens(tokens: List[str], fallback_angles: Optional[List[float]] = None) -> Tuple[Dict[str, Any], int]:
    """代码：parse_global_tokens，功能：读取第一个 site token 之前的全局字段。"""

    global_data: Dict[str, Any] = {"counts": {}}
    first_site = len(tokens)
    for idx, token in enumerate(tokens):
        key, value = parse_token(token)
        if key in {"SITE", "SITE_START"}:
            first_site = idx
            break
        if key == "COUNT_*":
            raise DecompileError("COUNT_* literal is not allowed in concrete scaffold tokens")
        if key.startswith("COUNT_"):
            element = key[len("COUNT_") :]
            global_data["counts"][element] = token_int(value, key)
        else:
            global_data[key] = value

    required = [
        "NATOM",
        "RATIO_BA_BIN",
        "RATIO_CA_BIN",
        "VOL_BIN",
        "VOL_PER_ATOM_BIN",
        "ALPHA_DEG",
        "BETA_DEG",
        "GAMMA_DEG",
    ]
    missing = [key for key in required if key not in global_data]
    angle_missing = [key for key in ["ALPHA_DEG", "BETA_DEG", "GAMMA_DEG"] if key in missing]
    if angle_missing and fallback_angles is not None:
        if len(fallback_angles) != 3:
            raise DecompileError("angle fallback must contain alpha/beta/gamma")
        for key, value in zip(["ALPHA_DEG", "BETA_DEG", "GAMMA_DEG"], fallback_angles):
            if key in angle_missing:
                global_data[key] = int(round(float(value)))
        missing = [key for key in required if key not in global_data]
    if missing:
        raise DecompileError("Missing " + "/".join(missing))

    int_fields = [
        "NATOM",
        "RATIO_BA_BIN",
        "RATIO_CA_BIN",
        "VOL_BIN",
        "VOL_PER_ATOM_BIN",
        "ALPHA_DEG",
        "BETA_DEG",
        "GAMMA_DEG",
    ]
    for key in int_fields:
        global_data[key] = token_int(global_data[key], key)
    if not global_data["counts"]:
        raise DecompileError("Missing COUNT_* tokens")
    return global_data, first_site


def parse_new_site_blocks(tokens: List[str], start: int) -> List[Dict[str, Any]]:
    """代码：parse_new_site_blocks，功能：严格解析新版 [SITE] [ELEM] [XBIN] [YBIN] [ZBIN]。"""

    blocks = []
    idx = start
    while idx < len(tokens):
        key, _ = parse_token(tokens[idx])
        if key != "SITE":
            raise DecompileError(f"Expected [SITE] at token index {idx}, got {tokens[idx]}")
        if idx + 4 >= len(tokens):
            raise DecompileError("[SITE] block is incomplete")
        expected = ["ELEM", "XBIN", "YBIN", "ZBIN"]
        values: Dict[str, str] = {}
        for offset, expected_key in enumerate(expected, start=1):
            key, value = parse_token(tokens[idx + offset])
            if key != expected_key:
                raise DecompileError(
                    f"[SITE] block fields must be ELEM/XBIN/YBIN/ZBIN, got {key} at token index {idx + offset}"
                )
            if expected_key in values:
                raise DecompileError(f"Duplicate {expected_key} in [SITE] block")
            if value is None:
                raise DecompileError(f"{expected_key} has no value")
            values[expected_key] = value
        blocks.append(
            {
                "element": values["ELEM"],
                "mult": 1,
                "xbin": token_int(values["XBIN"], "XBIN"),
                "ybin": token_int(values["YBIN"], "YBIN"),
                "zbin": token_int(values["ZBIN"], "ZBIN"),
            }
        )
        idx += 5
    return blocks


def parse_legacy_site_blocks(tokens: List[str], start: int) -> List[Dict[str, Any]]:
    """代码：parse_legacy_site_blocks，功能：兼容旧版 [SITE_START]...[SITE_END] scaffold 文件。"""

    blocks = []
    idx = start
    while idx < len(tokens):
        key, _ = parse_token(tokens[idx])
        if key != "SITE_START":
            raise DecompileError(f"Expected [SITE_START] at token index {idx}, got {tokens[idx]}")
        idx += 1
        fields: Dict[str, str] = {}
        while idx < len(tokens):
            key, value = parse_token(tokens[idx])
            idx += 1
            if key == "SITE_END":
                break
            if value is None:
                raise DecompileError(f"{key} has no value in legacy site block")
            fields[key] = value
        else:
            raise DecompileError("Legacy site block missing [SITE_END]")
        for required in ["ELEM", "XBIN", "YBIN", "ZBIN"]:
            if required not in fields:
                raise DecompileError(f"Legacy site block missing {required}")
        blocks.append(
            {
                "element": fields["ELEM"],
                "mult": token_int(fields.get("MULT", "1"), "MULT"),
                "xbin": token_int(fields["XBIN"], "XBIN"),
                "ybin": token_int(fields["YBIN"], "YBIN"),
                "zbin": token_int(fields["ZBIN"], "ZBIN"),
                "wyckoff": fields.get("WYCKOFF", "UNK"),
                "orbit_id": fields.get("ORBIT", "UNK"),
            }
        )
    return blocks


def parse_site_blocks(tokens: List[str], start: int) -> Tuple[List[Dict[str, Any]], str]:
    """代码：parse_site_blocks，功能：选择新版或旧版 site grammar，混用时直接报错。"""

    tail_keys = [parse_token(token)[0] for token in tokens[start:]]
    has_new = "SITE" in tail_keys
    has_legacy = "SITE_START" in tail_keys or "SITE_END" in tail_keys
    if has_new and has_legacy:
        raise DecompileError("mixed_site_grammar_error")
    if has_new:
        return parse_new_site_blocks(tokens, start), "new_site_v2"
    if has_legacy:
        return parse_legacy_site_blocks(tokens, start), "legacy_site_start_end"
    raise DecompileError("No site blocks found")


def is_compact_scaffold_row(row: Dict[str, Any]) -> bool:
    """代码：is_compact_scaffold_row，功能：判断一条 scaffold row 是否使用 <crystal> compact 文本语法。"""

    token_text = row.get("token_text")
    return isinstance(token_text, str) and token_text.strip().startswith("<crystal>")


def parse_compact_int_line(line: str, keyword: str) -> int:
    """代码：parse_compact_int_line，功能：解析 keyword value 形式的整数行。"""

    parts = line.split()
    if len(parts) != 2 or parts[0] != keyword:
        raise DecompileError(f"Expected '{keyword} <int>', got {line!r}")
    try:
        return int(parts[1])
    except ValueError as exc:
        raise DecompileError(f"{keyword} must be an integer, got {parts[1]!r}") from exc


def parse_compact_scaffold_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """代码：parse_compact_scaffold_row，功能：严格解析 compact v2 的行级 scaffold 文本。"""

    token_text = row.get("token_text")
    if not isinstance(token_text, str) or not token_text.strip():
        raise DecompileError("compact scaffold row requires non-empty token_text")
    lines = [line.strip() for line in token_text.splitlines() if line.strip()]
    if len(lines) < 12:
        raise DecompileError("compact scaffold text is too short")
    if lines[0] != "<crystal>":
        raise DecompileError("compact scaffold must start with <crystal>")
    if lines[-1] != "</crystal>":
        raise DecompileError("compact scaffold must end with </crystal>")

    idx = 1
    if not lines[idx].startswith("formula "):
        raise DecompileError(f"Expected formula line, got {lines[idx]!r}")
    formula = lines[idx][len("formula ") :].strip()
    if not formula:
        raise DecompileError("formula line must contain a non-empty formula string")
    idx += 1

    natom = parse_compact_int_line(lines[idx], "natoms")
    if natom <= 0:
        raise DecompileError("natoms must be positive")
    idx += 1

    if lines[idx] != "counts":
        raise DecompileError(f"Expected counts line, got {lines[idx]!r}")
    idx += 1
    counts: Dict[str, int] = {}
    while idx < len(lines) and not lines[idx].startswith("sg_audit "):
        parts = lines[idx].split()
        if len(parts) != 2:
            raise DecompileError(f"count row must be 'Element count', got {lines[idx]!r}")
        element, count_text = parts
        try:
            count = int(count_text)
        except ValueError as exc:
            raise DecompileError(f"count for {element} must be an integer, got {count_text!r}") from exc
        if count <= 0:
            raise DecompileError(f"count for {element} must be positive")
        if element in counts:
            raise DecompileError(f"duplicate count row for element {element}")
        counts[element] = count
        idx += 1
    if not counts:
        raise DecompileError("counts block must contain at least one element row")
    if sum(counts.values()) != natom:
        raise DecompileError(f"counts sum {sum(counts.values())} does not equal natoms {natom}")

    if idx >= len(lines) or not lines[idx].startswith("sg_audit "):
        raise DecompileError("Missing sg_audit line")
    sg_audit = lines[idx][len("sg_audit ") :].strip()
    if not sg_audit:
        raise DecompileError("sg_audit must be an integer string or UNK")
    if sg_audit != "UNK":
        try:
            int(sg_audit)
        except ValueError as exc:
            raise DecompileError(f"sg_audit must be integer-like or UNK, got {sg_audit!r}") from exc
    idx += 1

    volume_bin = parse_compact_int_line(lines[idx], "vol_bin")
    idx += 1
    ratio_ba_bin = parse_compact_int_line(lines[idx], "ratio_ba_bin")
    idx += 1
    ratio_ca_bin = parse_compact_int_line(lines[idx], "ratio_ca_bin")
    idx += 1

    angle_parts = lines[idx].split()
    if len(angle_parts) != 4 or angle_parts[0] != "angles":
        raise DecompileError(f"Expected angles alpha beta gamma line, got {lines[idx]!r}")
    try:
        angles = [int(value) for value in angle_parts[1:]]
    except ValueError as exc:
        raise DecompileError(f"angles must be integer degrees, got {lines[idx]!r}") from exc
    if not all(math.isfinite(angle) and 0.0 < angle < 180.0 for angle in angles):
        raise DecompileError(f"angles must be finite and in open range (0, 180), got {angles!r}")
    idx += 1

    if lines[idx] != "sites":
        raise DecompileError(f"Expected sites line, got {lines[idx]!r}")
    idx += 1

    site_lines = lines[idx:-1]
    if len(site_lines) != natom:
        raise DecompileError(f"sites block has {len(site_lines)} rows but natoms is {natom}")
    blocks = []
    site_counts = Counter()
    for line_index, line in enumerate(site_lines):
        parts = line.split()
        if len(parts) != 4:
            raise DecompileError(f"site row must be 'Element xbin ybin zbin', got {line!r}")
        element, x_text, y_text, z_text = parts
        try:
            xbin, ybin, zbin = int(x_text), int(y_text), int(z_text)
        except ValueError as exc:
            raise DecompileError(f"site bins must be integers, got {line!r}") from exc
        blocks.append({"element": element, "mult": 1, "xbin": xbin, "ybin": ybin, "zbin": zbin, "site_row_index": line_index})
        site_counts[element] += 1
    if dict(site_counts) != counts:
        raise DecompileError(f"site element counts {dict(site_counts)} do not match counts block {counts}")

    global_data = {
        "FORMULA": formula,
        "NATOM": natom,
        "counts": counts,
        "SG_AUDIT": sg_audit,
        "VOL_BIN": volume_bin,
        "RATIO_BA_BIN": ratio_ba_bin,
        "RATIO_CA_BIN": ratio_ca_bin,
        "ANGLES": angles,
    }
    return {
        "tokens": token_text.split(),
        "scaffold_lines": lines,
        "global": global_data,
        "site_blocks": blocks,
        "site_grammar": "compact_text_v2",
    }


def parse_scaffold_row(row: Dict[str, Any], fallback_angles: Optional[List[float]] = None) -> Dict[str, Any]:
    """代码：parse_scaffold_row，功能：先识别 compact 文本，再按需兼容旧方括号 scaffold。"""

    token_text = row.get("token_text")
    if isinstance(token_text, str) and token_text.strip().startswith("<crystal>"):
        return parse_compact_scaffold_row(row)
    tokens = split_tokens(row)
    global_data, first_site = parse_global_tokens(tokens, fallback_angles=fallback_angles)
    blocks, grammar = parse_site_blocks(tokens, first_site)
    return {"tokens": tokens, "global": global_data, "site_blocks": blocks, "site_grammar": grammar}


def validate_compact_elements(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """代码：validate_compact_elements，功能：在 parser 阶段把非法元素符号单独拦截出来。"""

    elements = set(parsed["global"].get("counts", {}).keys())
    elements.update(str(block["element"]) for block in parsed.get("site_blocks", []))
    invalid = sorted(element for element in elements if element not in CHEMICAL_SYMBOLS)
    if invalid:
        raise DecompileError(f"invalid_element_symbol: {invalid}")
    return {"element_symbols_ok": True, "num_unique_elements": len(elements)}


def validate_compact_bins(parsed: Dict[str, Any], bin_config: Dict[str, Any]) -> Dict[str, Any]:
    """代码：validate_compact_bins，功能：在 Decompiler 反分箱之前检查所有离散 bin 是否落在配置范围内。"""

    coord_bins = int(bin_config["coord_bins"])
    ratio_bins = int(bin_config["ratio_bins"])
    volume_bins = int(bin_config["volume_bins"])
    global_data = parsed["global"]
    errors: List[str] = []
    if not (0 <= int(global_data["VOL_BIN"]) < volume_bins):
        errors.append(f"vol_bin={global_data['VOL_BIN']} not in [0,{volume_bins - 1}]")
    for key in ["RATIO_BA_BIN", "RATIO_CA_BIN"]:
        if not (0 <= int(global_data[key]) < ratio_bins):
            errors.append(f"{key.lower()}={global_data[key]} not in [0,{ratio_bins - 1}]")
    for row_index, block in enumerate(parsed.get("site_blocks", [])):
        for key in ["xbin", "ybin", "zbin"]:
            value = int(block[key])
            if not (0 <= value < coord_bins):
                errors.append(f"site[{row_index}].{key}={value} not in [0,{coord_bins - 1}]")
    if errors:
        raise DecompileError("bin_out_of_range: " + "; ".join(errors))
    return {
        "bin_ranges_ok": True,
        "coord_bins": coord_bins,
        "ratio_bins": ratio_bins,
        "volume_bins": volume_bins,
    }


def row_missing_angle_tokens(row: Dict[str, Any]) -> bool:
    """代码：row_missing_angle_tokens，功能：只为 legacy 方括号 grammar 判断是否缺少整数角度 token。"""

    if is_compact_scaffold_row(row):
        token_text = row.get("token_text", "")
        lines = [line.strip() for line in token_text.splitlines() if line.strip()]
        return not any(line.startswith("angles ") for line in lines)
    tokens = split_tokens(row)
    keys = {parse_token(token)[0] for token in tokens}
    return any(key not in keys for key in ["ALPHA_DEG", "BETA_DEG", "GAMMA_DEG"])


def inv_coord_bin(bin_id: int, coord_bins: int) -> float:
    """代码：inv_coord_bin，功能：按 parser_contract 中的公式把坐标 bin 反解到 bin 中点。"""

    if bin_id < 0 or bin_id >= coord_bins:
        raise DecompileError(f"coordinate bin {bin_id} out of range 0..{coord_bins - 1}")
    return (bin_id + 0.5) / coord_bins


def inv_log_bin(bin_id: int, log_min: float, log_max: float, bins: int) -> float:
    """代码：inv_log_bin，功能：按 log-space bin 中心反解 ratio 或 volume。"""

    if bin_id < 0 or bin_id >= bins:
        raise DecompileError(f"log bin {bin_id} out of range 0..{bins - 1}")
    return math.exp(log_min + (bin_id + 0.5) * (log_max - log_min) / bins)


def lengths_from_volume_ratio_angles(
    volume: float,
    ratio_ba: float,
    ratio_ca: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> Tuple[float, float, float]:
    """代码：lengths_from_volume_ratio_angles，功能：由体积、b/a、c/a 和角度恢复 a,b,c。"""

    ca = math.cos(math.radians(alpha))
    cb = math.cos(math.radians(beta))
    cg = math.cos(math.radians(gamma))
    geom = 1.0 + 2.0 * ca * cb * cg - ca * ca - cb * cb - cg * cg
    if not math.isfinite(geom) or geom <= 1e-8:
        raise DecompileError(f"Invalid lattice angle geometry factor: {geom}")
    g = math.sqrt(geom)
    a = (volume / (ratio_ba * ratio_ca * g)) ** (1.0 / 3.0)
    b = ratio_ba * a
    c = ratio_ca * a
    if not all(math.isfinite(x) and x > 0 for x in [a, b, c]):
        raise DecompileError(f"Invalid decoded lattice lengths: {(a, b, c)}")
    return a, b, c


def _decoded_sites(parsed: Dict[str, Any], coord_bins: int) -> Tuple[List[str], List[List[float]]]:
    """代码：_decoded_sites，功能：把 site block 的 x/y/z bin 反解为分数坐标中心点。"""

    species = []
    frac_coords = []
    for block in parsed["site_blocks"]:
        mult = int(block.get("mult", 1))
        coord = [
            inv_coord_bin(int(block["xbin"]), coord_bins),
            inv_coord_bin(int(block["ybin"]), coord_bins),
            inv_coord_bin(int(block["zbin"]), coord_bins),
        ]
        for _ in range(mult):
            species.append(block["element"])
            frac_coords.append(coord)
    return species, frac_coords


def decoded_values_compact(parsed: Dict[str, Any], bin_config: Dict[str, Any]) -> Dict[str, Any]:
    """代码：decoded_values_compact，功能：按 compact v2 字段反解晶格、角度和分数坐标，不读取 VOL_PER_ATOM_BIN。"""

    global_data = parsed["global"]
    ratio_ba = inv_log_bin(global_data["RATIO_BA_BIN"], bin_config["log_ba_min"], bin_config["log_ba_max"], bin_config["ratio_bins"])
    ratio_ca = inv_log_bin(global_data["RATIO_CA_BIN"], bin_config["log_ca_min"], bin_config["log_ca_max"], bin_config["ratio_bins"])
    volume = inv_log_bin(global_data["VOL_BIN"], bin_config["log_volume_min"], bin_config["log_volume_max"], bin_config["volume_bins"])
    alpha, beta, gamma = global_data["ANGLES"]
    if not all(math.isfinite(angle) and 0.0 < angle < 180.0 for angle in [alpha, beta, gamma]):
        raise DecompileError(f"Invalid compact angles: {[alpha, beta, gamma]}")
    a, b, c = lengths_from_volume_ratio_angles(volume, ratio_ba, ratio_ca, alpha, beta, gamma)
    species, frac_coords = _decoded_sites(parsed, bin_config["coord_bins"])
    return {
        "ratio_ba": ratio_ba,
        "ratio_ca": ratio_ca,
        "volume": volume,
        "lengths": [a, b, c],
        "angles": [alpha, beta, gamma],
        "species": species,
        "frac_coords": frac_coords,
    }


def decoded_values_legacy(parsed: Dict[str, Any], bin_config: Dict[str, Any]) -> Dict[str, Any]:
    """代码：decoded_values_legacy，功能：兼容旧方括号 grammar，仍读取 VOL_PER_ATOM_BIN。"""

    global_data = parsed["global"]
    ratio_ba = inv_log_bin(
        global_data["RATIO_BA_BIN"], bin_config["log_ba_min"], bin_config["log_ba_max"], bin_config["ratio_bins"]
    )
    ratio_ca = inv_log_bin(
        global_data["RATIO_CA_BIN"], bin_config["log_ca_min"], bin_config["log_ca_max"], bin_config["ratio_bins"]
    )
    volume = inv_log_bin(
        global_data["VOL_BIN"], bin_config["log_volume_min"], bin_config["log_volume_max"], bin_config["volume_bins"]
    )
    volume_per_atom = inv_log_bin(
        global_data["VOL_PER_ATOM_BIN"],
        bin_config["log_volume_per_atom_min"],
        bin_config["log_volume_per_atom_max"],
        bin_config["volume_bins"],
    )
    alpha = float(global_data["ALPHA_DEG"])
    beta = float(global_data["BETA_DEG"])
    gamma = float(global_data["GAMMA_DEG"])
    a, b, c = lengths_from_volume_ratio_angles(volume, ratio_ba, ratio_ca, alpha, beta, gamma)
    species, frac_coords = _decoded_sites(parsed, bin_config["coord_bins"])
    return {
        "ratio_ba": ratio_ba,
        "ratio_ca": ratio_ca,
        "volume": volume,
        "volume_per_atom": volume_per_atom,
        "lengths": [a, b, c],
        "angles": [alpha, beta, gamma],
        "species": species,
        "frac_coords": frac_coords,
    }


def decoded_values(parsed: Dict[str, Any], bin_config: Dict[str, Any]) -> Dict[str, Any]:
    """代码：decoded_values，功能：根据 site_grammar 分流到 compact 或 legacy 反解逻辑。"""

    if parsed.get("site_grammar") == "compact_text_v2":
        return decoded_values_compact(parsed, bin_config)
    return decoded_values_legacy(parsed, bin_config)


def build_structure(values: Dict[str, Any]) -> Any:
    """代码：build_structure，功能：延迟导入 pymatgen 并构造 Structure，便于本地语法检查。"""

    from pymatgen.core import Lattice, Structure

    a, b, c = values["lengths"]
    alpha, beta, gamma = values["angles"]
    lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    return Structure(
        lattice=lattice,
        species=values["species"],
        coords=values["frac_coords"],
        coords_are_cartesian=False,
        to_unit_cell=True,
    )


def decompile_scaffold_text_to_structure(scaffold_text: str, bin_config: Dict[str, Any]) -> Dict[str, Any]:
    """代码：decompile_scaffold_text_to_structure，功能：无文件副作用地把 compact scaffold 文本解码为 Structure。

    代码：decompile_scaffold_text_to_structure，功能：执行顺序固定为 parse_compact_scaffold_row ->
    元素白名单检查 -> validate_compact_bins -> decoded_values_compact -> build_structure；这样调用方可以把
    parser_failed、bin_out_of_range、invalid_lattice_geometry 和普通 decompiler_failed 分开统计。
    """

    parsed = parse_compact_scaffold_row({"token_text": scaffold_text, "grammar_version": EXPECTED_GRAMMAR_VERSION})
    element_checks = validate_compact_elements(parsed)
    bin_checks = validate_compact_bins(parsed, bin_config)
    try:
        values = decoded_values_compact(parsed, bin_config)
    except DecompileError as exc:
        if "Invalid lattice angle geometry factor" in str(exc):
            raise DecompileError("invalid_lattice_geometry: " + str(exc)) from exc
        raise
    structure = build_structure(values)
    token_counts = dict(parsed["global"]["counts"])
    output_counts = structure_composition_counts(structure)
    checks = {
        **element_checks,
        **bin_checks,
        "natom_match": int(len(structure)) == int(parsed["global"]["NATOM"]),
        "composition_match": output_counts == token_counts,
        "token_natom": int(parsed["global"]["NATOM"]),
        "structure_natom": int(len(structure)),
        "token_composition": token_counts,
        "structure_composition": output_counts,
        "decoded_lengths": list(values["lengths"]),
        "decoded_angles": list(values["angles"]),
        "decoded_species": list(values["species"]),
        "decoded_frac_coords": [list(coord) for coord in values["frac_coords"]],
    }
    return {"structure": structure, "parsed": parsed, "decoded_values": values, "checks": checks}


def structure_composition_counts(structure: Any) -> Dict[str, int]:
    """代码：structure_composition_counts，功能：从 pymatgen Structure 中提取整数元素计数。"""

    counts = Counter(str(site.specie.symbol) for site in structure)
    return dict(counts)


def write_cif(structure: Any, path: Path) -> str:
    """代码：write_cif，功能：用 CifWriter 写 CIF，不做 symmetry refinement。"""

    from pymatgen.io.cif import CifWriter

    writer = CifWriter(structure, symprec=None, significant_figures=8, refine_struct=False)
    text = str(writer)
    writer.write_file(path)
    return text


def safe_cif_filename(row: Dict[str, Any], used: set[str]) -> Tuple[str, int]:
    """代码：safe_cif_filename，功能：由 split/material_id/row_index 生成安全且不冲突的 CIF 文件名。"""

    split = str(row.get("split") or "unknown")
    row_index = row.get("row_index", "unknown")
    material_id = row.get("material_id")
    source_id = str(material_id) if material_id else f"{split}_row{row_index}"
    safe_source_id = re.sub(r"[^A-Za-z0-9_.-]", "_", source_id)
    filename = f"{split}__{safe_source_id}.cif"
    if filename not in used:
        used.add(filename)
        return filename, 0
    digest = hashlib.sha1(f"{split}:{row_index}:{source_id}".encode("utf-8")).hexdigest()[:8]
    filename = f"{split}__{safe_source_id}__row{row_index}__{digest}.cif"
    used.add(filename)
    return filename, 1


def row_join_key(row: Dict[str, Any]) -> Tuple[str, Any]:
    """代码：row_join_key，功能：优先用 split/material_id 对齐，缺 material_id 时使用 split/row_index。"""

    split = row.get("split")
    material_id = row.get("material_id")
    if material_id:
        return ("split_material_id", split, material_id)
    return ("split_row_index", split, row.get("row_index"))


def load_standardized_index(path: Optional[Path], max_rows: Optional[int] = None) -> Dict[Tuple[str, Any], Dict[str, Any]]:
    """代码：load_standardized_index，功能：把 standardized JSONL 建成显式 join 索引，仅用于评估或 angle fallback。"""

    if path is None:
        return {}
    return {row_join_key(row): row for row in read_jsonl(path, max_rows)}


def fallback_angles_from_standardized(row: Optional[Dict[str, Any]], token_cell_source: str = "model") -> Optional[List[float]]:
    """代码：fallback_angles_from_standardized，功能：从 standardized row 取角度，只允许 smoke test 使用。"""

    if not row:
        return None
    cell_key = "model_cell" if token_cell_source != "symmetry" else "symmetry_cell"
    cell = row.get(cell_key) or row.get("model_cell") or {}
    angles = cell.get("angles")
    if isinstance(angles, list) and len(angles) == 3:
        return [float(x) for x in angles]
    return None


def min_pair_distance(structure: Any) -> Optional[float]:
    """代码：min_pair_distance，功能：只统计 i<j 的周期距离，排除 distance_matrix 对角线 0。"""

    nsites = len(structure)
    if nsites < 2:
        return None
    matrix = structure.distance_matrix
    distances = [float(matrix[i, j]) for i in range(nsites) for j in range(i + 1, nsites)]
    return min(distances) if distances else None


def rate(count: int, denom: int) -> float:
    """代码：rate，功能：安全计算比例，分母为 0 时返回 0。"""

    return float(count) / float(denom) if denom else 0.0


def percentile(values: List[float], q: float) -> Optional[float]:
    """代码：percentile，功能：不依赖 numpy 计算简单分位数，减少 Decompiler 的硬依赖。"""

    if not values:
        return None
    ordered = sorted(values)
    index = int(math.floor((len(ordered) - 1) * q))
    return ordered[index]


def decompile_rows(
    rows: List[Dict[str, Any]],
    bin_config: Dict[str, Any],
    output_dir: Path,
    *,
    save_cif_text: bool = False,
    min_distance_hard_threshold: float = 0.5,
    standardized_index: Optional[Dict[Tuple[str, Any], Dict[str, Any]]] = None,
    allow_angle_fallback_from_standardized: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """代码：decompile_rows，功能：批量解码 scaffold rows，写 CIF，并累计 recoverability 指标。"""

    cif_dir = output_dir / "cif"
    cif_dir.mkdir(parents=True, exist_ok=True)
    output_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    used_filenames: set[str] = set()
    filename_collisions = 0
    counters = Counter()
    min_distances: List[float] = []
    hard_distance_denominator = 0

    for row in rows:
        counters["total"] += 1
        base = {
            "schema_version": SCHEMA_VERSION,
            "source_schema_version": row.get("schema_version"),
            "grammar_version": row.get("grammar_version"),
            "split": row.get("split"),
            "row_index": row.get("row_index"),
            "material_id": row.get("material_id"),
            "not_valid_for_scaffold_recoverability_claim": False,
        }
        try:
            fallback_angles = None
            used_angle_fallback = False
            if allow_angle_fallback_from_standardized and (not is_compact_scaffold_row(row)) and row_missing_angle_tokens(row):
                std_row = (standardized_index or {}).get(row_join_key(row))
                fallback_angles = fallback_angles_from_standardized(std_row, row.get("token_cell_source", "model"))
                used_angle_fallback = fallback_angles is not None
            parsed = parse_scaffold_row(row, fallback_angles=fallback_angles)
            values = decoded_values(parsed, bin_config)
            counters["decompile_success"] += 1
            structure = build_structure(values)
            counters["structure_build_success"] += 1

            token_counts = dict(parsed["global"]["counts"])
            token_natom = int(parsed["global"]["NATOM"])
            output_counts = structure_composition_counts(structure)
            natom_match = len(structure) == token_natom
            composition_match = output_counts == token_counts
            counters["natom_match"] += int(natom_match)
            counters["composition_match"] += int(composition_match)
            counters["structure_valid"] += int(bool(structure.is_valid(tol=0.5)))

            min_dist = min_pair_distance(structure)
            if min_dist is not None:
                hard_distance_denominator += 1
                min_distances.append(min_dist)
                counters["min_distance_hard_failure"] += int(min_dist < min_distance_hard_threshold)

            filename, collided = safe_cif_filename(row, used_filenames)
            filename_collisions += collided
            cif_path = cif_dir / filename
            cif_text = write_cif(structure, cif_path)
            counters["cif_write_success"] += 1

            try:
                from pymatgen.core import Structure

                Structure.from_file(str(cif_path))
                counters["cif_reparse_success"] += 1
            except Exception:
                pass

            output = {
                **base,
                "decompile_status": "success",
                "not_valid_for_scaffold_recoverability_claim": used_angle_fallback,
                "site_grammar": parsed["site_grammar"],
                "cif_path": str(cif_path),
                "cif_filename": filename,
                "token_natom": token_natom,
                "decoded_natom": len(structure),
                "token_composition": token_counts,
                "decoded_composition": output_counts,
                "natom_match_token": natom_match,
                "composition_match_token": composition_match,
                "decoded_lengths": values["lengths"],
                "decoded_angles": values["angles"],
                "decoded_volume": values["volume"],
                "decoded_ratio_ba": values["ratio_ba"],
                "decoded_ratio_ca": values["ratio_ca"],
                "species": values["species"],
                "frac_coords": values["frac_coords"],
                "min_pair_distance": min_dist,
                "structure_is_valid_tol_0_5": bool(structure.is_valid(tol=0.5)),
            }
            if save_cif_text:
                output["cif_text"] = cif_text
            output_rows.append(output)
        except Exception as exc:
            failures.append(
                {
                    **base,
                    "decompile_status": "failed",
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback_short": "".join(traceback.format_exception_only(type(exc), exc)).strip(),
                }
            )

    total = counters["total"]
    summary = {
        "schema_version": SCHEMA_VERSION,
        "num_input_rows": total,
        "num_decompiled_rows": len(output_rows),
        "num_failures": len(failures),
        "num_cif_filename_collisions": filename_collisions,
        "recoverability_metrics": {
            "decompile_success_rate": rate(counters["decompile_success"], total),
            "structure_build_success_rate": rate(counters["structure_build_success"], total),
            "cif_write_success_rate": rate(counters["cif_write_success"], total),
            "cif_reparse_success_rate": rate(counters["cif_reparse_success"], total),
            "natom_match_rate": rate(counters["natom_match"], total),
            "composition_match_rate": rate(counters["composition_match"], total),
            "structure_is_valid_rate_tol_0_5": rate(counters["structure_valid"], total),
            "min_distance_p01": percentile(min_distances, 0.01),
            "min_distance_mean": statistics.fmean(min_distances) if min_distances else None,
            "min_distance_hard_failure_rate": rate(
                counters["min_distance_hard_failure"], hard_distance_denominator
            ),
            "min_distance_denominator": hard_distance_denominator,
        },
        "roundtrip_metrics": {},
    }
    if standardized_index:
        unmatched = sum(1 for row in output_rows if row_join_key(row) not in standardized_index)
        summary["roundtrip_metrics"] = {
            "uses_standardized_for_metrics_only": True,
            "roundtrip_join_key": "split,material_id; fallback split,row_index",
            "roundtrip_unmatched_count": unmatched,
        }
    return output_rows, failures, summary


def parse_gpu_ids(value: str) -> List[int]:
    """代码：parse_gpu_ids，功能：把 --gpu 0,1,2 解析为整数列表，并拒绝空字段。"""

    if value is None or not str(value).strip():
        raise ValueError("--gpu is required when --run-stage2-diffusion is enabled")
    parts = str(value).split(",")
    if any(part.strip() == "" for part in parts):
        raise ValueError(f"Invalid --gpu value {value!r}")
    return [int(part.strip()) for part in parts]


def apply_gpu_env(gpu_value: Optional[str]) -> None:
    """代码：apply_gpu_env，功能：在导入 torch 前限制当前进程可见 GPU。"""

    if gpu_value is None:
        return
    parse_gpu_ids(gpu_value)
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_value)


def resolve_diffusion_checkpoint(args: argparse.Namespace) -> Path:
    """代码：resolve_diffusion_checkpoint，功能：兼容 --augment 与 --chkpt-name 两种 checkpoint 参数名。"""

    augment = getattr(args, "augment", None)
    chkpt_name = getattr(args, "chkpt_name", None)
    if augment and chkpt_name and str(augment) != str(chkpt_name):
        raise ValueError("--augment and --chkpt-name point to different files; pass only one checkpoint path")
    checkpoint = augment or chkpt_name
    if not checkpoint:
        raise ValueError("--run-stage2-diffusion requires --augment or --chkpt-name")
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Stage2 diffusion checkpoint not found: {path}")
    return path


def lattices_to_params_shape(lattices: Any) -> Tuple[Any, Any]:
    """代码：lattices_to_params_shape，功能：复用 CrysLLMGen diff_refinement.py 的 lattice->length/angle 公式。"""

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


def jsonable(value: Any) -> Any:
    """代码：jsonable，功能：把 numpy/torch 对象转为 JSONL 可以保存的 Python 类型。"""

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
        return {str(key): jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def structure_from_decompiled_row(row: Dict[str, Any]) -> Any:
    """代码：structure_from_decompiled_row，功能：不重读 CIF，直接用 Decompiler 解码值在内存中重建 Structure。"""

    return build_structure(
        {
            "lengths": row["decoded_lengths"],
            "angles": row["decoded_angles"],
            "species": row["species"],
            "frac_coords": row["frac_coords"],
        }
    )


def build_stage2_inputs_from_decompiled_rows(
    decompiled_rows: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """代码：build_stage2_inputs_from_decompiled_rows，功能：Decompiler row -> canonical Structure -> Stage2 data_dict。"""

    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    stage2_rows: List[Dict[str, Any]] = []
    data_dict_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    counters = Counter()
    for index, row in enumerate(decompiled_rows):
        base = {
            "sample_index": index,
            "material_id": row.get("material_id"),
            "row_index": row.get("row_index"),
            "split": row.get("split"),
            "cif_path": row.get("cif_path"),
        }
        try:
            structure = structure_from_decompiled_row(row)
            canonical, canonical_checks = stage2.canonicalize_for_stage2(structure, niggli=True, primitive=False)
            if not canonical_checks["canonical_natom_unchanged"]:
                raise ValueError("canonical_natom_changed")
            if not canonical_checks["canonical_composition_unchanged"]:
                raise ValueError("canonical_composition_changed")
            domain_checks = stage2.check_stage2_domains(
                canonical,
                min_atomic_number=args.min_atomic_number,
                max_atomic_number_exclusive=args.max_atomic_number_exclusive,
                min_natoms=args.min_natoms,
                max_natoms=args.max_natoms,
            )
            if not domain_checks["stage2_atomic_number_ok"]:
                raise ValueError("stage2_atomic_number_out_of_range")
            if not domain_checks["stage2_natom_ok"]:
                raise ValueError("stage2_natom_out_of_range")
            data_dict = stage2.structure_to_stage2_data_dict(canonical, graph_method="crystalnn", sample_index=index)
            data_dict["sample_id"] = str(row.get("material_id") or row.get("row_index") or index)
            data_dict["material_id"] = row.get("material_id")
            data_dict["row_index"] = row.get("row_index")
            stage2_rows.append(
                {
                    **base,
                    "stage2_interface_status": "success",
                    "canonical_checks": canonical_checks,
                    "stage2_domain_checks": domain_checks,
                    "num_bonds": int(data_dict["edge_indices"].shape[0]),
                }
            )
            data_dict_rows.append(data_dict)
            counters["stage2_interface_success"] += 1
        except Exception as exc:
            failures.append(
                {
                    **base,
                    "stage2_interface_status": "failed",
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback_short": "".join(traceback.format_exception_only(type(exc), exc)).strip(),
                }
            )
    total = len(decompiled_rows)
    summary = {
        "num_decompiled_rows": total,
        "num_stage2_interface_success": len(data_dict_rows),
        "num_stage2_interface_failures": len(failures),
        "stage2_interface_success_rate": rate(counters["stage2_interface_success"], total),
        "graph_method": "crystalnn",
        "min_atomic_number": args.min_atomic_number,
        "max_atomic_number_exclusive": args.max_atomic_number_exclusive,
        "min_natoms": args.min_natoms,
        "max_natoms": args.max_natoms,
    }
    return stage2_rows, data_dict_rows, failures, summary


def run_stage2_diffusion_from_data_dicts(
    data_dict_rows: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """代码：run_stage2_diffusion_from_data_dicts，功能：把 Stage2 data_dict 送入 CSPDiffusion.sample 并保存 pt。"""

    apply_gpu_env(args.gpu)
    import torch
    from torch_geometric.data import DataLoader
    from diffusion.structure_refinement.diffusion import CSPDiffusion
    import diffusion.structure_refinement.scafvpa_stage2_interface as stage2

    checkpoint_path = resolve_diffusion_checkpoint(args)
    output_pt = args.output_dir / args.output_pt_name
    if not data_dict_rows:
        empty = {
            "frac_coords": [],
            "atom_types": [],
            "lattices": [],
            "lengths": [],
            "angles": [],
            "num_atoms": [],
            "data_dict": [],
            "input_stage2_records": [],
            "checkpoint_path": str(checkpoint_path),
            "num_diffusion_success": 0,
        }
        torch.save(empty, output_pt)
        return empty, []
    dataset = stage2.ScafVPASampleDataset(data_dict_rows)
    loader = DataLoader(dataset, batch_size=args.stage2_batch_size, shuffle=False, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CSPDiffusion(args.timesteps, args.run_type).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    if args.step_lr >= 0:
        step_lr = float(args.step_lr)
    else:
        step_lr = 1e-5

    start_time = time.time()
    frac_coords: List[Any] = []
    atom_types: List[Any] = []
    lattices: List[Any] = []
    lengths: List[Any] = []
    angles: List[Any] = []
    num_atoms: List[Any] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            batch_frac, batch_types, batch_lattices, batch_lengths, batch_angles, batch_nums = [], [], [], [], [], []
            for eval_index in range(args.num_evals):
                print(f"Stage2 diffusion batch {batch_index + 1}/{len(loader)}, eval {eval_index + 1}/{args.num_evals}")
                outputs, _traj = model.sample(batch, step_lr=step_lr, diff_steps=args.diff_steps)
                out_lattices = outputs["lattices"].detach().cpu()
                out_lengths, out_angles = lattices_to_params_shape(out_lattices)
                batch_frac.append(outputs["frac_coords"].detach().cpu())
                batch_types.append(outputs["atom_types"].detach().cpu())
                batch_nums.append(outputs["num_atoms"].detach().cpu())
                batch_lattices.append(out_lattices)
                batch_lengths.append(out_lengths)
                batch_angles.append(out_angles)
            frac_coords.append(torch.stack(batch_frac, dim=0))
            atom_types.append(torch.stack(batch_types, dim=0))
            num_atoms.append(torch.stack(batch_nums, dim=0))
            lattices.append(torch.stack(batch_lattices, dim=0))
            lengths.append(torch.stack(batch_lengths, dim=0))
            angles.append(torch.stack(batch_angles, dim=0))

    result = {
        "frac_coords": torch.cat(frac_coords, dim=1),
        "atom_types": torch.cat(atom_types, dim=1),
        "lattices": torch.cat(lattices, dim=1),
        "lengths": torch.cat(lengths, dim=1),
        "angles": torch.cat(angles, dim=1),
        "num_atoms": torch.cat(num_atoms, dim=1),
        "data_dict": data_dict_rows,
        "input_stage2_records": [jsonable(row) for row in data_dict_rows],
        "checkpoint_path": str(checkpoint_path),
        "time": time.time() - start_time,
        "num_evals": int(args.num_evals),
        "diff_steps": int(args.diff_steps),
        "step_lr": float(step_lr),
    }
    torch.save(result, output_pt)
    refined_rows: List[Dict[str, Any]] = []
    for eval_index in range(result["num_atoms"].shape[0]):
        atom_offset = 0
        for sample_index, data_dict in enumerate(data_dict_rows):
            n_atom = int(result["num_atoms"][eval_index, sample_index].item())
            next_offset = atom_offset + n_atom
            refined_rows.append(
                {
                    "eval_index": int(eval_index),
                    "sample_index": int(data_dict.get("sample_index", sample_index)),
                    "sample_id": str(data_dict.get("sample_id", sample_index)),
                    "material_id": data_dict.get("material_id"),
                    "row_index": data_dict.get("row_index"),
                    "num_atoms": n_atom,
                    "atom_types": result["atom_types"][eval_index, atom_offset:next_offset].tolist(),
                    "lengths": result["lengths"][eval_index, sample_index].tolist(),
                    "angles": result["angles"][eval_index, sample_index].tolist(),
                    "frac_coords": result["frac_coords"][eval_index, atom_offset:next_offset].tolist(),
                }
            )
            atom_offset = next_offset
    return result, refined_rows


def build_arg_parser() -> argparse.ArgumentParser:
    """代码：build_arg_parser，功能：定义 Decompiler 命令行入口。"""

    parser = argparse.ArgumentParser(description="Decode ScafVPA scaffold token JSONL into CIF files and optionally run Stage2 diffusion.")
    parser.add_argument("--scaffold-jsonl", type=Path, required=True)
    parser.add_argument("--bin-config", type=Path, required=True)
    parser.add_argument("--parser-contract", type=Path, required=True)
    parser.add_argument("--standardized-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--save-cif-text", action="store_true")
    parser.add_argument("--allow-angle-fallback-from-standardized", action="store_true")
    parser.add_argument("--min-distance-hard-threshold", type=float, default=0.5)
    parser.add_argument("--run-stage2-diffusion", action="store_true")
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--augment", type=Path, default=None, help="Stage2 diffusion checkpoint path; kept for the user's server convention.")
    parser.add_argument("--chkpt-name", "--chkpt_name", dest="chkpt_name", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default="mp_20")
    parser.add_argument("--stage2-batch-size", type=int, default=128)
    parser.add_argument("--diff-steps", type=int, default=800)
    parser.add_argument("--num-evals", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--run-type", type=str, default="train")
    parser.add_argument("--step-lr", type=float, default=-1.0)
    parser.add_argument("--min-atomic-number", type=int, default=1)
    parser.add_argument("--max-atomic-number-exclusive", type=int, default=100)
    parser.add_argument("--min-natoms", type=int, default=1)
    parser.add_argument("--max-natoms", type=int, default=20)
    parser.add_argument("--output-pt-name", type=str, default="scafvpa_decompiler_diffusion.pt")
    return parser


def run(args: argparse.Namespace) -> None:
    """代码：run，功能：执行 Decompiler 主流程并写出 JSONL、CIF 和 summary。"""

    if args.run_stage2_diffusion:
        if args.gpu is None:
            raise ValueError("--gpu is required when --run-stage2-diffusion is enabled")
        apply_gpu_env(args.gpu)
        resolve_diffusion_checkpoint(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bin_config = json_load(args.bin_config)
    parser_contract = json_load(args.parser_contract)
    if parser_contract.get("grammar_version") != EXPECTED_GRAMMAR_VERSION:
        # 代码：兼容提醒，功能：允许读取旧 contract，但旧 scaffold 缺 angle 时仍会严格失败。
        pass
    rows = read_jsonl(args.scaffold_jsonl, args.max_rows)
    standardized_index = load_standardized_index(args.standardized_jsonl, args.max_rows)
    output_rows, failures, summary = decompile_rows(
        rows,
        bin_config,
        args.output_dir,
        save_cif_text=args.save_cif_text,
        min_distance_hard_threshold=args.min_distance_hard_threshold,
        standardized_index=standardized_index,
        allow_angle_fallback_from_standardized=args.allow_angle_fallback_from_standardized,
    )
    summary.update(
        {
            "scaffold_jsonl": str(args.scaffold_jsonl),
            "bin_config": str(args.bin_config),
            "parser_contract": str(args.parser_contract),
            "standardized_jsonl": str(args.standardized_jsonl) if args.standardized_jsonl else None,
            "uses_standardized_for_metrics_only": bool(args.standardized_jsonl),
            "allow_angle_fallback_from_standardized": bool(args.allow_angle_fallback_from_standardized),
        }
    )
    write_jsonl(args.output_dir / "decompiled_structures.jsonl", output_rows)
    write_jsonl(args.output_dir / "decompile_failures.jsonl", failures)
    if args.run_stage2_diffusion:
        stage2_rows, stage2_data_dict_rows, stage2_failures, stage2_summary = build_stage2_inputs_from_decompiled_rows(
            output_rows, args
        )
        write_jsonl(args.output_dir / "stage2_interface_rows.jsonl", stage2_rows)
        write_jsonl(args.output_dir / "stage2_interface_failures.jsonl", stage2_failures)
        write_jsonl(args.output_dir / "stage2_data_dicts.jsonl", [jsonable(row) for row in stage2_data_dict_rows])
        diffusion_result, refined_rows = run_stage2_diffusion_from_data_dicts(stage2_data_dict_rows, args)
        write_jsonl(args.output_dir / "stage2_refined_structures.jsonl", refined_rows)
        stage2_summary.update(
            {
                "stage2_diffusion_checkpoint": str(resolve_diffusion_checkpoint(args)),
                "stage2_output_pt": str(args.output_dir / args.output_pt_name),
                "stage2_num_sent_to_diffusion": len(stage2_data_dict_rows),
                "stage2_num_diffusion_success": len(stage2_data_dict_rows),
                "stage2_diffusion_output_keys": list(diffusion_result.keys()),
                "stage2_batch_size": args.stage2_batch_size,
                "diff_steps": args.diff_steps,
                "num_evals": args.num_evals,
                "timesteps": args.timesteps,
                "run_type": args.run_type,
            }
        )
        json_dump(args.output_dir / "stage2_diffusion_summary.json", stage2_summary)
        summary["stage2_diffusion"] = stage2_summary
    json_dump(args.output_dir / "decompile_summary.json", summary)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """代码：main，功能：解析命令行参数并启动 Decompiler。"""

    parser = build_arg_parser()
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
