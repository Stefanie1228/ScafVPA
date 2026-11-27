# -*- coding: utf-8 -*-
# 模型 ScafVPA 完成数据预处理 Standardizer 与 ScaffoldCompiler 两个预处理模块
# （20 行 pilot 小样本完整预处理）执行步骤 1：python Data_Preprocessing.py --data-dir /yourpath --max-rows 20。完成运行 Standardizer，再只用训练集拟合 bin 配置

# 命令行参数 python Data_Preprocessing.py --gpu 1 --data-dir /yourpath 或 python Data_Preprocessing.py --gpu 0,2 --data-dir /yourpath 支持指定单卡或多卡



"""MP20 scaffold preprocessing for physics-validation-driven upstream alignment.

代码：Data_Preprocessing.py，功能：只实现 Standardizer 与 ScaffoldCompiler 两个预处理模块。
代码：Data_Preprocessing.py，功能：不修改 CrysLLMGen 的训练、采样、diffusion、DPO/ORPO 或 CHGNet 代码。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SCHEMA_VERSION = "scaffold_preprocess_v1"
GRAMMAR_VERSION = "scaffold_grammar_v2_compact_text"
PROMPT_TEMPLATE_NAME = "mp20_scaffold_sft_preview"
PROMPT_TEMPLATE_VERSION = "v1"


class AngleTokenEncodingError(ValueError):
    """代码：AngleTokenEncodingError，功能：专门标记 angle token 编码失败，便于 summary 单独统计。"""


class AngleLineEncodingError(AngleTokenEncodingError):
    pass


CHEMICAL_SYMBOLS = [
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
]

ATOMIC_NUMBERS = {symbol: number for number, symbol in enumerate(CHEMICAL_SYMBOLS)}
ALLOWED_SPLITS = {"train", "val", "test"}


@dataclass
class RuntimeModules:
    """代码：RuntimeModules，功能：集中保存服务器运行时才需要的第三方依赖对象。"""

    np: Any
    Structure: Any
    Lattice: Any
    SpacegroupAnalyzer: Any
    CifParser: Any


def build_arg_parser() -> argparse.ArgumentParser:
    """代码：build_arg_parser，功能：定义命令行参数和计划中锁定的默认值。"""

    parser = argparse.ArgumentParser(
        description="Build MP20 standardized rows and scaffold-token rows."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/yourpath"),
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="CUDA GPU ids to expose, for example: 0 or 0,1. Allowed ids: 0,1,2,3.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=sorted(ALLOWED_SPLITS),
        default=["train", "val", "test"],
    )
    parser.add_argument("--token-cell", choices=["model", "symmetry"], default="model")
    parser.add_argument("--site-mode", choices=["atom", "orbit"], default="atom")
    parser.add_argument(
        "--orbit-mismatch-policy",
        choices=["fail", "atom_fallback"],
        default="fail",
    )
    parser.add_argument("--cif-column", default="cif")
    parser.add_argument("--primitive", action="store_true", default=False)
    parser.add_argument(
        "--niggli",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--sanitize-before-model-cell",
        action="store_true",
        default=False,
    )
    parser.add_argument("--coord-bins", type=int, default=32)
    parser.add_argument("--ratio-bins", type=int, default=16)
    parser.add_argument("--volume-bins", type=int, default=32)
    parser.add_argument("--symprec", type=float, default=0.01)
    parser.add_argument("--fallback-symprec", type=float, default=0.1)
    parser.add_argument("--angle-tolerance", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--dry-run-summary", action="store_true", default=False)
    return parser


def normalize_gpu_selection(gpu_value: Optional[str]) -> Optional[str]:
    """代码：normalize_gpu_selection，功能：校验并规范化 --gpu 传入的显卡编号。"""

    if gpu_value is None:
        return None
    cleaned = str(gpu_value).strip()
    if not cleaned:
        return None
    gpu_ids = [item.strip() for item in cleaned.split(",") if item.strip()]
    allowed = {"0", "1", "2", "3"}
    if not gpu_ids or any(gpu_id not in allowed for gpu_id in gpu_ids):
        raise ValueError("--gpu must contain only GPU ids from {0,1,2,3}, for example --gpu 0 or --gpu 0,1")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpu must not contain duplicate GPU ids")
    return ",".join(gpu_ids)


def apply_gpu_env(args: argparse.Namespace) -> Optional[str]:
    """代码：apply_gpu_env，功能：根据 --gpu 设置 CUDA_VISIBLE_DEVICES，限制脚本可见显卡。"""

    normalized = normalize_gpu_selection(getattr(args, "gpu", None))
    if normalized is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = normalized
    return normalized


def validate_args(args: argparse.Namespace) -> None:
    """代码：validate_args，功能：在真正处理数据前阻止会造成语义错误的参数组合。"""

    if "train" not in args.splits:
        raise ValueError("--splits must include train because bin bounds are fit from train only")
    if args.token_cell != "model":
        raise ValueError("compact scaffold grammar v2 supports only --token-cell model; symmetry-cell compact parser is not implemented")
    if args.site_mode != "atom":
        raise ValueError("compact scaffold grammar v2 supports only --site-mode atom; orbit compact blocks are not implemented")
    if args.coord_bins <= 0 or args.ratio_bins <= 0 or args.volume_bins <= 0:
        raise ValueError("--coord-bins, --ratio-bins, and --volume-bins must be positive")
    if args.max_rows is not None and args.max_rows <= 0:
        raise ValueError("--max-rows must be positive when provided")
    for split in args.splits:
        path = args.data_dir / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Required split file is missing: {path}")


def get_output_dir(args: argparse.Namespace) -> Path:
    """代码：get_output_dir，功能：pilot 输出强制隔离，避免覆盖正式预处理结果。"""

    if args.max_rows is not None:
        return args.output_dir / f"pilot_maxrows_{args.max_rows}"
    return args.output_dir


def load_runtime_modules() -> RuntimeModules:
    """代码：load_runtime_modules，功能：延迟导入 pymatgen 等依赖，让 --help 和本地语法检查不依赖服务器环境。"""

    try:
        import numpy as np
        from pymatgen.core.lattice import Lattice
        from pymatgen.core.structure import Structure
        from pymatgen.io.cif import CifParser
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    except Exception as exc:
        raise RuntimeError(
            "Data preprocessing requires numpy, pymatgen, and spglib. "
            "The provided server environment.yml already lists these packages."
        ) from exc
    return RuntimeModules(
        np=np,
        Structure=Structure,
        Lattice=Lattice,
        SpacegroupAnalyzer=SpacegroupAnalyzer,
        CifParser=CifParser,
    )


def package_version(distribution: str) -> str:
    """代码：package_version，功能：记录真实运行环境的包版本，避免只信 environment.yml。"""

    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not_installed"


def runtime_versions() -> Dict[str, str]:
    """代码：runtime_versions，功能：写入 bin_config，方便复现实验环境。"""

    return {
        "python_version": sys.version.replace("\n", " "),
        "pymatgen_version": package_version("pymatgen"),
        "spglib_version": package_version("spglib"),
        "numpy_version": package_version("numpy"),
        "pandas_version": package_version("pandas"),
        "tqdm_version": package_version("tqdm"),
    }


def configure_warning_filters() -> None:
    """代码：configure_warning_filters，功能：只过滤已确认无害且会刷屏的依赖库 Warning。"""

    warnings.filterwarnings(
        "ignore",
        message=r"dict interface is deprecated\. Use attribute interface instead",
        category=DeprecationWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"Issues encountered while parsing CIF: .*fractional coordinates rounded to ideal values.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"No Pauling electronegativity for (He|Ne|Ar).*",
        category=UserWarning,
    )


def atomic_number(symbol: str) -> int:
    """代码：atomic_number，功能：把元素符号转换成原子序数，用于稳定排序。"""

    clean = str(symbol)
    if clean not in ATOMIC_NUMBERS:
        raise ValueError(f"Unknown element symbol: {symbol}")
    return ATOMIC_NUMBERS[clean]


def composition_count_tokens(composition: Dict[str, int]) -> List[str]:
    """代码：composition_count_tokens，功能：按原子序数输出 [COUNT_Na=3] 这类稳定 token。"""

    tokens = []
    for element in sorted(composition, key=atomic_number):
        tokens.append(f"[COUNT_{element}={int(composition[element])}]")
    return tokens


def frac_coord_to_bin(value: float, coord_bins: int) -> Tuple[int, bool]:
    """代码：frac_coord_to_bin，功能：先把分数坐标折回 [0,1)，再计算坐标 bin。"""

    raw = float(value)
    if not math.isfinite(raw):
        raise ValueError(f"Fractional coordinate is not finite: {value}")
    wrapped = raw < 0.0 or raw >= 1.0
    folded = raw % 1.0
    bin_index = min(int(math.floor(folded * coord_bins)), coord_bins - 1)
    return bin_index, wrapped


def build_stage2_compatibility(
    args: argparse.Namespace,
    *,
    model_cell_exact_match: bool,
    uses_baseline_cif_column: bool,
) -> Dict[str, Any]:
    """代码：build_stage2_compatibility，功能：判断 scaffold 是否严格兼容现有 CrysLLMGen Stage 2 路线。"""

    missing = []
    if args.token_cell != "model":
        missing.append("token_cell=model")
    if args.site_mode != "atom":
        missing.append("site_mode=atom")
    if not model_cell_exact_match:
        missing.append("model_cell_exact_match=True")
    if not uses_baseline_cif_column:
        missing.append("uses_baseline_cif_column=True")
    if not args.niggli:
        missing.append("niggli=True")
    if args.primitive:
        missing.append("primitive=False")
    if args.sanitize_before_model_cell:
        missing.append("sanitize_before_model_cell=False")

    if not missing:
        return {
            "stage2_direct_compatible": True,
            "stage2_compatibility": "direct",
            "stage2_compatibility_reason": "matches CrysLLMGen process_one(cif_str, True, False, ...)",
        }

    compatibility = "partial" if args.token_cell == "model" else "none"
    return {
        "stage2_direct_compatible": False,
        "stage2_compatibility": compatibility,
        "stage2_compatibility_reason": "requires " + ", ".join(missing),
    }


def json_dump(path: Path, data: Dict[str, Any]) -> None:
    """代码：json_dump，功能：用 UTF-8 和 ensure_ascii=False 写中文友好的 JSON。"""

    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """代码：write_jsonl，功能：逐行写 JSONL，供后续大文件流式读取。"""

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def short_traceback(exc: BaseException) -> str:
    """代码：short_traceback，功能：把异常栈压缩成一行，便于 failure JSONL 后续筛选。"""

    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=3)).strip()


def normalize_count(value: float) -> int:
    """代码：normalize_count，功能：把 pymatgen composition 的浮点计数安全转成整数。"""

    as_float = float(value)
    rounded = int(round(as_float))
    if abs(as_float - rounded) > 1e-6:
        raise ValueError(f"Composition count is not close to integer: {value}")
    return rounded


def composition_dict(structure: Any) -> Dict[str, int]:
    """代码：composition_dict，功能：提取完整晶胞里的元素计数。"""

    raw = structure.composition.get_el_amt_dict()
    return {str(element): normalize_count(amount) for element, amount in raw.items()}


def structure_species(structure: Any) -> List[str]:
    """代码：structure_species，功能：按 site 顺序提取元素符号。"""

    species = []
    for site in structure:
        if hasattr(site, "specie"):
            species.append(str(site.specie.symbol))
        else:
            species.append(str(site.species_string))
    return species


def structure_payload(structure: Any) -> Dict[str, Any]:
    """代码：structure_payload，功能：把 pymatgen Structure 转成可写入 JSON 的稳定结构信息。"""

    lengths = [float(x) for x in structure.lattice.parameters[:3]]
    angles = [float(x) for x in structure.lattice.parameters[3:]]
    volume = float(structure.lattice.volume)
    natom = int(len(structure))
    counts = composition_dict(structure)
    return {
        "natom": natom,
        "abc": lengths,
        "angles": angles,
        "volume": volume,
        "volume_per_atom": volume / natom if natom else None,
        "frac_coords": [[float(x) for x in coord] for coord in structure.frac_coords],
        "species": structure_species(structure),
        "composition": counts,
        "formula_reduced": str(structure.composition.reduced_formula),
        "formula_full": str(structure.composition.formula),
    }


def selected_cell_payload(row: Dict[str, Any], token_cell: str) -> Optional[Dict[str, Any]]:
    """代码：selected_cell_payload，功能：按 token_cell 选择 model_cell 或 symmetry_cell。"""

    if token_cell == "model":
        return row.get("model_cell")
    if token_cell == "symmetry":
        return row.get("symmetry_cell")
    raise ValueError(f"Unknown token_cell: {token_cell}")


def finite_positive(value: float, name: str) -> float:
    """代码：finite_positive，功能：ratio/volume 进 log 前先检查有限且大于 0。"""

    x = float(value)
    if not math.isfinite(x) or x <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return x


def continuous_values_from_payload(payload: Dict[str, Any]) -> Dict[str, float]:
    """代码：continuous_values_from_payload，功能：从晶胞参数计算 bin fitting 所需连续值。"""

    a, b, c = [finite_positive(x, "cell_length") for x in payload["abc"]]
    volume = finite_positive(payload["volume"], "volume")
    natom = int(payload["natom"])
    if natom <= 0:
        raise ValueError("natom must be positive")
    return {
        "ratio_ba": finite_positive(b / a, "ratio_ba"),
        "ratio_ca": finite_positive(c / a, "ratio_ca"),
        "volume": volume,
        "volume_per_atom": finite_positive(volume / natom, "volume_per_atom"),
    }


def dataset_get(dataset: Any, key: str, default: Any = None) -> Any:
    """代码：dataset_get，功能：兼容 spglib dataset 的 dict-like 与属性访问两种 API。"""

    if dataset is None:
        return default
    if isinstance(dataset, dict):
        return dataset.get(key, default)
    if hasattr(dataset, key):
        return getattr(dataset, key)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"dict interface is deprecated\. Use attribute interface instead",
                category=DeprecationWarning,
            )
            as_dict = dict(dataset)
        return as_dict.get(key, default)
    except Exception:
        return default


def dataset_keys(dataset: Any) -> List[str]:
    """代码：dataset_keys，功能：记录 symmetry dataset 的字段名，便于排查版本差异。"""

    if dataset is None:
        return []
    if isinstance(dataset, dict):
        return sorted(str(k) for k in dataset.keys())
    dataclass_fields = getattr(dataset, "__dataclass_fields__", None)
    if dataclass_fields:
        return sorted(str(k) for k in dataclass_fields.keys())
    if hasattr(dataset, "_fields"):
        return sorted(str(k) for k in getattr(dataset, "_fields"))
    if hasattr(dataset, "__dict__") and getattr(dataset, "__dict__"):
        return sorted(str(k) for k in dataset.__dict__.keys() if not str(k).startswith("_"))
    return sorted(k for k in dir(dataset) if not k.startswith("_"))


def build_equivalent_groups(equivalent_atoms: Sequence[int]) -> List[List[int]]:
    """代码：build_equivalent_groups，功能：把 spglib equivalent_atoms 标签转成 site index 分组。"""

    groups: Dict[int, List[int]] = defaultdict(list)
    for index, group_id in enumerate(equivalent_atoms):
        groups[int(group_id)].append(index)
    return [groups[key] for key in sorted(groups)]


def require_symmetry_metadata(dataset: Any, structure_len: int) -> Tuple[int, List[str], List[int]]:
    """代码：require_symmetry_metadata，功能：确认 symmetry dataset 有空间群、Wyckoff 和 equivalent_atoms。"""

    number = dataset_get(dataset, "number")
    wyckoffs = dataset_get(dataset, "wyckoffs")
    equivalent_atoms = dataset_get(dataset, "equivalent_atoms")
    if number is None:
        raise ValueError("symmetry dataset has no space group number")
    if wyckoffs is None or equivalent_atoms is None:
        raise ValueError("symmetry dataset has no wyckoffs or equivalent_atoms")
    wyckoffs = [str(x) for x in list(wyckoffs)]
    equivalent_atoms = [int(x) for x in list(equivalent_atoms)]
    if len(wyckoffs) != structure_len or len(equivalent_atoms) != structure_len:
        raise ValueError("symmetry metadata length does not match symmetry_cell sites")
    return int(number), wyckoffs, equivalent_atoms


def canonical_structure_from_parameters(structure: Any, rt: RuntimeModules) -> Any:
    """代码：canonical_structure_from_parameters，功能：完全复现 CrysLLMGen 用 lattice parameters 重建 Structure。"""

    return rt.Structure(
        lattice=rt.Lattice.from_parameters(*structure.lattice.parameters),
        species=structure.species,
        coords=structure.frac_coords,
        coords_are_cartesian=False,
    )


class Standardizer:
    """代码：Standardizer，功能：把 CSV 行里的 CIF 转成 model_cell 和 symmetry_cell 两个域。"""

    def __init__(self, args: argparse.Namespace, rt: RuntimeModules):
        self.args = args
        self.rt = rt

    def _read_structure(self, cif_text: str) -> Any:
        """代码：_read_structure，功能：按默认路径用 Structure.from_str 读取 CIF。"""

        if not self.args.sanitize_before_model_cell:
            return self.rt.Structure.from_str(cif_text, fmt="cif")
        parser = self.rt.CifParser.from_str(cif_text)
        structures = parser.parse_structures(primitive=False)
        if not structures:
            raise ValueError("CifParser returned no structure")
        return structures[0]

    def build_model_cell(self, cif_text: str) -> Any:
        """代码：build_model_cell，功能：严格复现 CrysLLMGen build_crystal 的 model_cell 路线。"""

        crystal = self._read_structure(cif_text)
        if self.args.primitive:
            crystal = crystal.get_primitive_structure()
        if self.args.niggli:
            crystal = crystal.get_reduced_structure()
        return canonical_structure_from_parameters(crystal, self.rt)

    def _analyze_symmetry_once(
        self,
        source_structure: Any,
        symprec: float,
    ) -> Dict[str, Any]:
        """代码：_analyze_symmetry_once，功能：先得到 conventional symmetry_cell，再在该 cell 上重新提取 metadata。"""

        first = self.rt.SpacegroupAnalyzer(
            source_structure,
            symprec=symprec,
            angle_tolerance=self.args.angle_tolerance,
        )
        symmetry_cell = first.get_conventional_standard_structure(
            international_monoclinic=True
        )
        second = self.rt.SpacegroupAnalyzer(
            symmetry_cell,
            symprec=symprec,
            angle_tolerance=self.args.angle_tolerance,
        )
        dataset = second.get_symmetry_dataset()
        number, wyckoffs, equivalent_atoms = require_symmetry_metadata(
            dataset,
            len(symmetry_cell),
        )
        symmetrized = second.get_symmetrized_structure()
        groups = build_equivalent_groups(equivalent_atoms)
        return {
            "symmetry_cell_structure": canonical_structure_from_parameters(symmetry_cell, self.rt),
            "spacegroup_number": number,
            "crystal_system": str(second.get_crystal_system()),
            "lattice_type": str(second.get_lattice_type()),
            "wyckoffs": wyckoffs,
            "equivalent_atoms": equivalent_atoms,
            "equivalent_groups": groups,
            "dataset_keys": dataset_keys(dataset),
            "num_symmetrized_groups": len(getattr(symmetrized, "equivalent_sites", []) or []),
        }

    def build_symmetry_cell(self, cif_text: str) -> Tuple[str, Optional[Dict[str, Any]], Optional[BaseException]]:
        """代码：build_symmetry_cell，功能：按 strict -> fallback 顺序获得 symmetry_cell 和对称性 metadata。"""

        source = self._read_structure(cif_text)
        strict_error: Optional[BaseException] = None
        try:
            result = self._analyze_symmetry_once(source, self.args.symprec)
            result["symprec_used"] = self.args.symprec
            result["spacegroup_source"] = "strict"
            result["strict_spacegroup_number"] = result["spacegroup_number"]
            result["fallback_spacegroup_number"] = None
            return "strict_success", result, None
        except Exception as exc:
            strict_error = exc

        try:
            result = self._analyze_symmetry_once(source, self.args.fallback_symprec)
            result["symprec_used"] = self.args.fallback_symprec
            result["spacegroup_source"] = "fallback"
            result["strict_spacegroup_number"] = None
            result["fallback_spacegroup_number"] = result["spacegroup_number"]
            return "fallback_success", result, strict_error
        except Exception as exc:
            failed = {
                "symprec_used": None,
                "spacegroup_source": "failed",
                "strict_spacegroup_number": None,
                "fallback_spacegroup_number": None,
                "strict_error": repr(strict_error) if strict_error else None,
            }
            return "failed", failed, exc

    def standardize_row(self, split: str, row_index: int, csv_row: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """代码：standardize_row，功能：处理单行 CSV，并返回标准化 row 与该阶段 failure 记录。"""

        failures: List[Dict[str, Any]] = []
        material_id = csv_row.get("material_id") or csv_row.get("Unnamed: 0") or str(row_index)
        cif_text = csv_row.get(self.args.cif_column)
        base = {
            "schema_version": SCHEMA_VERSION,
            "split": split,
            "row_index": row_index,
            "material_id": material_id,
            "raw_material_id": material_id,
            "cif_column": self.args.cif_column,
            "uses_baseline_cif_column": self.args.cif_column == "cif",
            "model_cell_exact_match": not self.args.sanitize_before_model_cell,
            "primitive_used": bool(self.args.primitive),
            "niggli_used": bool(self.args.niggli),
            "sanitize_before_model_cell": bool(self.args.sanitize_before_model_cell),
            "token_cell_source": self.args.token_cell,
            "model_status": "not_run",
            "symmetry_status": "not_run",
            "scaffold_status": "not_run",
            "csv_spacegroup_number": csv_row.get("spacegroup.number"),
            "csv_spacegroup_number_conv": csv_row.get("spacegroup.number.conv"),
            "strict_spacegroup_number": None,
            "fallback_spacegroup_number": None,
            "strict_symprec": self.args.symprec,
            "fallback_symprec": self.args.fallback_symprec,
            "symprec_used": None,
            "recomputed_spacegroup_number": None,
            "spacegroup_source": "not_run",
            "spacegroup_match_csv": None,
        }

        if not cif_text:
            exc = ValueError(f"CIF column {self.args.cif_column!r} is empty or missing")
            base["model_status"] = "failed"
            failures.append(make_failure_row(self.args, base, "model_cell", exc))
            return base, failures

        try:
            model_cell = self.build_model_cell(cif_text)
            base["model_status"] = "success"
            base["model_cell"] = structure_payload(model_cell)
            base["model_cell_route"] = (
                "Structure.from_str -> optional primitive -> optional Niggli -> "
                "Structure(Lattice.from_parameters, species, frac_coords)"
            )
        except Exception as exc:
            base["model_status"] = "failed"
            failures.append(make_failure_row(self.args, base, "model_cell", exc))
            return base, failures

        symmetry_status, symmetry_result, symmetry_error = self.build_symmetry_cell(cif_text)
        base["symmetry_status"] = symmetry_status
        if symmetry_status in {"strict_success", "fallback_success"} and symmetry_result:
            base["symmetry_cell"] = structure_payload(symmetry_result["symmetry_cell_structure"])
            base["symmetry_metadata"] = {
                "wyckoffs": symmetry_result["wyckoffs"],
                "equivalent_atoms": symmetry_result["equivalent_atoms"],
                "equivalent_groups": symmetry_result["equivalent_groups"],
                "dataset_keys": symmetry_result["dataset_keys"],
                "num_symmetrized_groups": symmetry_result["num_symmetrized_groups"],
            }
            base["strict_spacegroup_number"] = symmetry_result["strict_spacegroup_number"]
            base["fallback_spacegroup_number"] = symmetry_result["fallback_spacegroup_number"]
            base["symprec_used"] = symmetry_result["symprec_used"]
            base["recomputed_spacegroup_number"] = symmetry_result["spacegroup_number"]
            base["spacegroup_source"] = symmetry_result["spacegroup_source"]
            base["crystal_system"] = symmetry_result["crystal_system"]
            base["lattice_type"] = symmetry_result["lattice_type"]
            csv_sg = base.get("csv_spacegroup_number_conv") or base.get("csv_spacegroup_number")
            base["spacegroup_match_csv"] = str(csv_sg) == str(symmetry_result["spacegroup_number"])
        else:
            base["symmetry_status"] = "failed"
            base["symprec_used"] = None
            base["spacegroup_source"] = "failed"
            if symmetry_error is not None and self.args.token_cell == "symmetry":
                failures.append(make_failure_row(self.args, base, "symmetry_cell", symmetry_error))

        return base, failures


def make_failure_row(
    args: argparse.Namespace,
    row: Dict[str, Any],
    failed_stage: str,
    exc: Optional[BaseException],
    *,
    site_mode_effective: Optional[str] = None,
) -> Dict[str, Any]:
    """代码：make_failure_row，功能：统一 failure JSONL 的字段，便于后续排错。"""

    compat = build_stage2_compatibility(
        args,
        model_cell_exact_match=bool(row.get("model_cell_exact_match")),
        uses_baseline_cif_column=bool(row.get("uses_baseline_cif_column")),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "split": row.get("split"),
        "row_index": row.get("row_index"),
        "material_id": row.get("material_id"),
        "cif_column": row.get("cif_column", args.cif_column),
        "model_status": row.get("model_status"),
        "symmetry_status": row.get("symmetry_status"),
        "scaffold_status": row.get("scaffold_status", "failed"),
        "failed_stage": failed_stage,
        "exception_type": type(exc).__name__ if exc else None,
        "exception_message": str(exc) if exc else None,
        "traceback_short": short_traceback(exc) if exc else None,
        "symprec_used": row.get("symprec_used"),
        "token_cell": args.token_cell,
        "site_mode": args.site_mode,
        "site_mode_requested": args.site_mode,
        "site_mode_effective": site_mode_effective or args.site_mode,
        "spacegroup_source": row.get("spacegroup_source"),
        "stage2_compatibility": compat["stage2_compatibility"],
        "stage2_direct_compatible": compat["stage2_direct_compatible"],
        "orbit_species_mismatch": bool(row.get("orbit_species_mismatch", False)),
    }


def row_is_bin_eligible(args: argparse.Namespace, row: Dict[str, Any]) -> bool:
    """代码：row_is_bin_eligible，功能：按 token_cell 精确定义 bin fitting 的成功条件。"""

    if args.token_cell == "model":
        return row.get("model_status") == "success" and row.get("model_cell") is not None
    return (
        row.get("symmetry_status") in {"strict_success", "fallback_success"}
        and row.get("symmetry_cell") is not None
    )


def fit_log_bound(
    values: Sequence[float],
    *,
    field_name: str,
    is_pilot: bool,
) -> Dict[str, Any]:
    """代码：fit_log_bound，功能：拟合一个 log-space bin 边界并处理 pilot 退化边界。"""

    if not values:
        raise ValueError(f"No values available for fitting {field_name}")
    logs = [math.log(finite_positive(value, field_name)) for value in values]
    log_min = min(logs)
    log_max = max(logs)
    degenerate = False
    if not log_min < log_max:
        if not is_pilot:
            raise ValueError(f"Degenerate {field_name} bounds in formal mode: min == max == {log_min}")
        eps = max(abs(log_min) * 1e-6, 1e-6)
        log_min -= eps
        log_max += eps
        degenerate = True
    return {
        f"log_{field_name}_min": log_min,
        f"log_{field_name}_max": log_max,
        f"raw_{field_name}_min": math.exp(log_min),
        f"raw_{field_name}_max": math.exp(log_max),
        f"{field_name}_degenerate_bounds": degenerate,
    }


def fit_bin_config(
    args: argparse.Namespace,
    rows_by_split: Dict[str, List[Dict[str, Any]]],
    stage2: Dict[str, Any],
    failures: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """代码：fit_bin_config，功能：只用 train split 拟合 token_cell 绑定的 ratio/volume bin_config。"""

    ratio_ba: List[float] = []
    ratio_ca: List[float] = []
    volume: List[float] = []
    skipped = 0
    for row in rows_by_split.get("train", []):
        if not row_is_bin_eligible(args, row):
            skipped += 1
            continue
        payload = selected_cell_payload(row, args.token_cell)
        try:
            vals = continuous_values_from_payload(payload)
        except Exception as exc:
            row["bin_eligibility_status"] = "failed"
            failures.append(make_failure_row(args, row, "bin_fitting", exc))
            skipped += 1
            continue
        row["bin_eligibility_status"] = "success"
        ratio_ba.append(vals["ratio_ba"])
        ratio_ca.append(vals["ratio_ca"])
        volume.append(vals["volume"])

    is_pilot = args.max_rows is not None
    bounds: Dict[str, Any] = {}
    bounds.update(fit_log_bound(ratio_ba, field_name="ba", is_pilot=is_pilot))
    bounds.update(fit_log_bound(ratio_ca, field_name="ca", is_pilot=is_pilot))
    bounds.update(fit_log_bound(volume, field_name="volume", is_pilot=is_pilot))
    degenerate = any(
        bool(value)
        for key, value in bounds.items()
        if key.endswith("_degenerate_bounds")
    )

    config = {
        "schema_version": SCHEMA_VERSION,
        "grammar_version": GRAMMAR_VERSION,
        "bin_source_cell": args.token_cell,
        "token_cell": args.token_cell,
        "coord_bins": args.coord_bins,
        "ratio_bins": args.ratio_bins,
        "volume_bins": args.volume_bins,
        "num_train_rows_for_bins": len(ratio_ba),
        "num_train_rows_skipped_for_bins": skipped,
        "degenerate_bounds": degenerate,
        "is_pilot": is_pilot,
        "valid_for_full_run": not is_pilot,
        "max_rows": args.max_rows,
        "do_not_use_for_training": bool(is_pilot),
        "niggli": bool(args.niggli),
        "primitive": bool(args.primitive),
        "sanitize_before_model_cell": bool(args.sanitize_before_model_cell),
        "stage2_direct_compatible": stage2["stage2_direct_compatible"],
        "stage2_compatibility": stage2["stage2_compatibility"],
        "gpu": args.gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    config.update(bounds)
    config.update(runtime_versions())
    if config["num_train_rows_for_bins"] == 0:
        raise ValueError("No train rows available for bin fitting")
    return config


def log_bin(
    value: float,
    *,
    log_min: float,
    log_max: float,
    bins: int,
) -> Tuple[int, bool]:
    """代码：log_bin，功能：把正数映射到 log-space bin，并返回是否发生 clipping。"""

    log_value = math.log(finite_positive(value, "bin_value"))
    clipped = False
    if log_value <= log_min:
        return 0, log_value < log_min
    if log_value >= log_max:
        return bins - 1, log_value > log_max
    width = (log_max - log_min) / bins
    index = int(math.floor((log_value - log_min) / width))
    return min(max(index, 0), bins - 1), clipped


def lattice_template(row: Dict[str, Any], payload: Dict[str, Any]) -> str:
    """代码：lattice_template，功能：生成粗粒度 lattice template token 内容。"""

    crystal_system = row.get("crystal_system")
    lattice_type = row.get("lattice_type")
    if crystal_system and lattice_type:
        return f"{crystal_system}_{lattice_type}"
    angles = payload.get("angles") or []
    if len(angles) == 3 and all(abs(float(a) - 90.0) < 1e-3 for a in angles):
        return "orthogonal_metric"
    return "general_metric"


class ScaffoldCompiler:
    """代码：ScaffoldCompiler，功能：把标准化后的 model_cell 编译成 compact scaffold 文本。"""

    def __init__(self, args: argparse.Namespace, bin_config: Dict[str, Any]):
        self.args = args
        self.bin_config = bin_config

    def _bin_indices(self, payload: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, int]]:
        """代码：_bin_indices，功能：根据固定 bin_config 计算 ratio_ba、ratio_ca 和 total volume 的离散 bin。"""

        vals = continuous_values_from_payload(payload)
        ratio_ba_bin, ratio_ba_clipped = log_bin(
            vals["ratio_ba"],
            log_min=self.bin_config["log_ba_min"],
            log_max=self.bin_config["log_ba_max"],
            bins=self.args.ratio_bins,
        )
        ratio_ca_bin, ratio_ca_clipped = log_bin(
            vals["ratio_ca"],
            log_min=self.bin_config["log_ca_min"],
            log_max=self.bin_config["log_ca_max"],
            bins=self.args.ratio_bins,
        )
        volume_bin, volume_clipped = log_bin(
            vals["volume"],
            log_min=self.bin_config["log_volume_min"],
            log_max=self.bin_config["log_volume_max"],
            bins=self.args.volume_bins,
        )
        return (
            {
                "source_cell": self.args.token_cell,
                "token_ratio_ba_bin": ratio_ba_bin,
                "token_ratio_ca_bin": ratio_ca_bin,
                "token_volume_bin": volume_bin,
            },
            {
                "ratio": int(ratio_ba_clipped) + int(ratio_ca_clipped),
                "volume": int(volume_clipped),
            },
        )

    def _angle_line(self, payload: Dict[str, Any]) -> str:
        """代码：_angle_line，功能：把 payload['angles'] 编码成 compact grammar 的 angles alpha beta gamma 行。"""

        angles = payload.get("angles")
        if not isinstance(angles, list) or len(angles) != 3:
            raise AngleLineEncodingError(f"selected cell angles must contain 3 values, got {angles!r}")
        checked = []
        for name, value in zip(["alpha", "beta", "gamma"], angles):
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise AngleLineEncodingError(f"{name} angle is not finite: {value!r}")
            angle = int(round(float(value)))
            if angle <= 0 or angle >= 180:
                raise AngleLineEncodingError(f"{name} angle {angle!r} out of valid open range (0, 180)")
            checked.append(angle)
        return "angles " + " ".join(str(angle) for angle in checked)

    def _sg_audit_value(self, row: Dict[str, Any]) -> str:
        """代码：_sg_audit_value，功能：读取 symmetry audit 空间群，失败时返回 UNK。"""

        if row.get("symmetry_status") in {"strict_success", "fallback_success"}:
            value = row.get("recomputed_spacegroup_number")
            return str(value) if value not in {None, ""} else "UNK"
        return "UNK"

    def _compact_scaffold_lines(
        self,
        row: Dict[str, Any],
        payload: Dict[str, Any],
        bin_indices: Dict[str, int],
        blocks: List[Dict[str, Any]],
    ) -> List[str]:
        """代码：_compact_scaffold_lines，功能：按行级 compact grammar 生成一个晶体的 scaffold 文本行列表。"""

        lines = [
            "<crystal>",
            f"formula {payload['formula_reduced']}",
            f"natoms {payload['natom']}",
            "counts",
        ]
        for element, count in sorted(payload["composition"].items(), key=lambda item: atomic_number(item[0])):
            lines.append(f"{element} {int(count)}")
        lines.extend(
            [
                f"sg_audit {self._sg_audit_value(row)}",
                f"vol_bin {bin_indices['token_volume_bin']}",
                f"ratio_ba_bin {bin_indices['token_ratio_ba_bin']}",
                f"ratio_ca_bin {bin_indices['token_ratio_ca_bin']}",
                self._angle_line(payload),
                "sites",
            ]
        )
        for block in blocks:
            lines.append(f"{block['element']} {block['xbin']} {block['ybin']} {block['zbin']}")
        lines.append("</crystal>")
        return lines

    def _atom_site_blocks(self, row: Dict[str, Any], payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], int]:
        """代码：_atom_site_blocks，功能：为 atom-mode 的每个原子生成一个 multiplicity=1 的 debug block。"""

        blocks = []
        num_wrapped = 0
        for original_index, (element, coord) in enumerate(zip(payload["species"], payload["frac_coords"])):
            xbin, xwrapped = frac_coord_to_bin(coord[0], self.args.coord_bins)
            ybin, ywrapped = frac_coord_to_bin(coord[1], self.args.coord_bins)
            zbin, zwrapped = frac_coord_to_bin(coord[2], self.args.coord_bins)
            num_wrapped += int(xwrapped) + int(ywrapped) + int(zwrapped)
            blocks.append(
                {
                    "site_index": original_index,
                    "original_index": original_index,
                    "element": element,
                    "atomic_number": atomic_number(element),
                    "frac_coords": [float(x) for x in coord],
                    "xbin": xbin,
                    "ybin": ybin,
                    "zbin": zbin,
                    "mult": 1,
                    "wyckoff": "UNK",
                    "orbit_id": "UNK",
                }
            )
        blocks.sort(key=lambda b: (b["atomic_number"], b["xbin"], b["ybin"], b["zbin"], b["original_index"]))
        return blocks, num_wrapped

    def compile(self, row: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Dict[str, int]]:
        """代码：compile，功能：把一条 standardized row 编译为 compact scaffold row。"""

        payload = selected_cell_payload(row, self.args.token_cell)
        if payload is None:
            exc = ValueError(f"No payload available for token_cell={self.args.token_cell}")
            row["scaffold_status"] = "failed"
            return None, make_failure_row(self.args, row, "scaffold_compile", exc), {"ratio": 0, "volume": 0, "coord_wrapped": 0}

        try:
            site_mode_requested = self.args.site_mode
            site_mode_effective = "atom"
            orbit_species_mismatch = False
            blocks, num_wrapped = self._atom_site_blocks(row, payload)

            reconstructed = Counter()
            for block in blocks:
                reconstructed[block["element"]] += int(block["mult"])
            composition_closed = dict(reconstructed) == dict(payload["composition"])
            if not composition_closed:
                raise ValueError("site token composition does not close to full cell counts")

            bin_indices, clipping = self._bin_indices(payload)
            scaffold_lines = self._compact_scaffold_lines(row, payload, bin_indices, blocks)
            token_text = "\n".join(scaffold_lines)
            tokens = token_text.split()
            prompt = "Generate a compact scaffold text for an MP20 crystal:"
            scaffold = {
                "schema_version": SCHEMA_VERSION,
                "compiler_version": "scaffold_compiler_v2_compact_text",
                "row_index": row["row_index"],
                "raw_material_id": row["raw_material_id"],
                "material_id": row["material_id"],
                "split": row["split"],
                "token_cell_source": self.args.token_cell,
                "token_natom": payload["natom"],
                "tokens": tokens,
                "scaffold_lines": scaffold_lines,
                "token_text": token_text,
                "prompt_type": "scaffold_sft_preview",
                "prompt_schema_version": PROMPT_TEMPLATE_VERSION,
                "condition_fields": [],
                "prompt": prompt,
                "completion": token_text,
                "sft_text": prompt + "\n" + token_text,
                "prompt_template_name": PROMPT_TEMPLATE_NAME,
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "grammar_version": GRAMMAR_VERSION,
                "sft_preview_only": True,
                "site_mode_requested": site_mode_requested,
                "site_mode_effective": site_mode_effective,
                "site_sort_strategy": "(atomic_number, xbin, ybin, zbin, original_index); not original model_cell site order",
                "num_site_blocks": len(blocks),
                "num_atoms_reconstructed": int(sum(block["mult"] for block in blocks)),
                "composition_reconstructed": dict(reconstructed),
                "composition_closed": composition_closed,
                "orbit_species_mismatch": orbit_species_mismatch,
                "bin_indices": bin_indices,
                "bin_config_id": self.bin_config_id(),
                "site_blocks_debug": blocks,
                "scaffold_status": "success",
            }
            row["scaffold_status"] = "success"
            return scaffold, None, {
                "ratio": clipping["ratio"],
                "volume": clipping["volume"],
                "coord_wrapped": num_wrapped,
            }
        except Exception as exc:
            row["scaffold_status"] = "failed"
            failed_stage = "angle_line_encoding" if isinstance(exc, AngleLineEncodingError) else "scaffold_compile"
            return None, make_failure_row(self.args, row, failed_stage, exc), {"ratio": 0, "volume": 0, "coord_wrapped": 0}

    def bin_config_id(self) -> str:
        """代码：bin_config_id，功能：把关键 bin 参数编码成短 id，写入每条 scaffold row。"""

        return (
            f"{self.args.token_cell}_coord{self.args.coord_bins}_"
            f"ratio{self.args.ratio_bins}_volume{self.args.volume_bins}_compact_v2"
        )


def build_parser_contract(args: argparse.Namespace, stage2: Dict[str, Any]) -> Dict[str, Any]:
    """代码：build_parser_contract，功能：写出 compact scaffold grammar v2 的行级解析契约。"""

    return {
        "schema_version": SCHEMA_VERSION,
        "grammar_version": GRAMMAR_VERSION,
        "default_token_cell_source": "model",
        "default_site_mode": "atom",
        "supported_token_cell": ["model"],
        "supported_site_mode": ["atom"],
        "stage2_direct_compatible": stage2["stage2_direct_compatible"],
        "stage2_compatibility": stage2["stage2_compatibility"],
        "stage2_compatibility_reason": stage2["stage2_compatibility_reason"],
        "token_order": [
            "<crystal>",
            "formula",
            "natoms",
            "counts",
            "count_rows",
            "sg_audit",
            "vol_bin",
            "ratio_ba_bin",
            "ratio_ca_bin",
            "angles",
            "sites",
            "site_rows",
            "</crystal>",
        ],
        "required_fields": [
            "<crystal>",
            "formula",
            "natoms",
            "counts",
            "sg_audit",
            "vol_bin",
            "ratio_ba_bin",
            "ratio_ca_bin",
            "angles",
            "sites",
            "</crystal>",
        ],
        "optional_fields": [],
        "missing_field_strategy": "reject missing required compact lines; sg_audit may be UNK",
        "site_boundary_rule": "The line 'sites' is followed by exactly natoms rows; each row is: Element xbin ybin zbin.",
        "bin_inverse_formulas": {
            "ratio": "exp(log_min + (bin + 0.5) * (log_max - log_min) / ratio_bins)",
            "volume": "exp(log_min + (bin + 0.5) * (log_max - log_min) / volume_bins)",
            "coord": "(bin + 0.5) / coord_bins",
        },
        "angle_encoding": {
            "type": "integer_degree_line",
            "source": "payload['angles']",
            "format": "angles {alpha:d} {beta:d} {gamma:d}",
            "rounding": "nearest_integer_ties_to_even",
            "unit": "degree",
            "valid_open_range": [0, 180],
        },
        "token_vocab_policy": {
            "line_keywords": ["<crystal>", "formula", "natoms", "counts", "sg_audit", "vol_bin", "ratio_ba_bin", "ratio_ca_bin", "angles", "sites", "</crystal>"],
            "element_generation": "chemical symbols appear at the beginning of count rows and site rows",
            "count_row_generation": "Element integer_count sorted by atomic number",
            "site_row_generation": "Element xbin ybin zbin sorted by (atomic_number, xbin, ybin, zbin, original_index)",
            "bin_generation": "integer bins generated from CLI bin counts and train-only bin_config",
        },
    }


def read_split_rows(path: Path, max_rows: Optional[int]) -> List[Dict[str, Any]]:
    """代码：read_split_rows，功能：读取 MP20 CSV，多行 CIF 字段由 csv.DictReader 正确处理。"""

    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            if max_rows is not None and index >= max_rows:
                break
            rows.append(row)
    return rows


def summarize(
    args: argparse.Namespace,
    rows_by_split: Dict[str, List[Dict[str, Any]]],
    failures: List[Dict[str, Any]],
    scaffold_rows_by_split: Dict[str, List[Dict[str, Any]]],
    clipping_counts: Dict[str, int],
    stage2: Dict[str, Any],
    *,
    dry_run_summary: bool,
) -> Dict[str, Any]:
    """代码：summarize，功能：汇总 Standardizer、Compiler 和 bin clipping 的可信度统计。"""

    all_rows = [row for rows in rows_by_split.values() for row in rows]
    processed_rows = len(all_rows)
    model_success = sum(row.get("model_status") == "success" for row in all_rows)
    model_failure = sum(row.get("model_status") == "failed" for row in all_rows)
    symmetry_success = sum(row.get("symmetry_status") in {"strict_success", "fallback_success"} for row in all_rows)
    symmetry_failure = sum(row.get("symmetry_status") == "failed" for row in all_rows)
    symmetry_skipped = processed_rows - symmetry_success - symmetry_failure
    scaffold_success = sum(len(rows) for rows in scaffold_rows_by_split.values())
    scaffold_failure = sum(
        1 for fail in failures if fail.get("failed_stage") in {"scaffold_compile", "angle_token_encoding", "angle_line_encoding"}
    )
    scaffold_skipped = processed_rows - scaffold_success - scaffold_failure
    by_stage = Counter(fail.get("failed_stage") for fail in failures)
    is_pilot = args.max_rows is not None
    return {
        "schema_version": SCHEMA_VERSION,
        "grammar_version": GRAMMAR_VERSION,
        "processed_rows": processed_rows,
        "splits": args.splits,
        "token_cell": args.token_cell,
        "site_mode": args.site_mode,
        "gpu": args.gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "dry_run_summary": dry_run_summary,
        "is_pilot": is_pilot,
        "valid_for_full_run": not is_pilot,
        "max_rows": args.max_rows,
        "do_not_use_for_training": bool(is_pilot),
        "uses_baseline_cif_column": args.cif_column == "cif",
        "model_cell_exact_match": not args.sanitize_before_model_cell,
        "num_model_success": model_success,
        "num_model_failure": model_failure,
        "model_success_plus_failure_equals_processed_rows": model_success + model_failure == processed_rows,
        "num_symmetry_success": symmetry_success,
        "num_symmetry_skipped": symmetry_skipped,
        "num_symmetry_strict_success": sum(row.get("symmetry_status") == "strict_success" for row in all_rows),
        "num_symmetry_fallback_success": sum(row.get("symmetry_status") == "fallback_success" for row in all_rows),
        "num_symmetry_failed": symmetry_failure,
        "symmetry_count_check": symmetry_success + symmetry_failure + symmetry_skipped == processed_rows,
        "num_scaffold_success": scaffold_success,
        "num_scaffold_failure": scaffold_failure,
        "num_scaffold_skipped": scaffold_skipped,
        "scaffold_count_check": scaffold_success + scaffold_failure + scaffold_skipped == processed_rows,
        "num_failures_by_stage": dict(by_stage),
        "num_angle_line_invalid": by_stage.get("angle_line_encoding", 0),
        "num_angle_token_invalid": by_stage.get("angle_token_encoding", 0),
        "num_clipped_ratio_bins": clipping_counts.get("ratio", 0),
        "num_clipped_volume_bins": clipping_counts.get("volume", 0),
        "num_coord_wrapped": clipping_counts.get("coord_wrapped", 0),
        "num_orbit_species_mismatch": sum(
            row.get("orbit_species_mismatch", False)
            for rows in scaffold_rows_by_split.values()
            for row in rows
        )
        + sum(bool(fail.get("orbit_species_mismatch", False)) for fail in failures),
        "num_composition_not_closed": sum(
            not row.get("composition_closed", False)
            for rows in scaffold_rows_by_split.values()
            for row in rows
        )
        + sum(
            "composition" in str(fail.get("exception_message", "")).lower()
            for fail in failures
        ),
        "stage2_direct_compatible": stage2["stage2_direct_compatible"],
        "stage2_compatibility": stage2["stage2_compatibility"],
        "stage2_compatibility_reason": stage2["stage2_compatibility_reason"],
    }


def run(args: argparse.Namespace) -> None:
    """代码：run，功能：组织两遍预处理流程并写出所有计划要求的文件。"""

    apply_gpu_env(args)
    validate_args(args)
    output_dir = get_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    rt = load_runtime_modules()
    standardizer = Standardizer(args, rt)
    stage2 = build_stage2_compatibility(
        args,
        model_cell_exact_match=not args.sanitize_before_model_cell,
        uses_baseline_cif_column=args.cif_column == "cif",
    )

    rows_by_split: Dict[str, List[Dict[str, Any]]] = {}
    failures: List[Dict[str, Any]] = []
    for split in args.splits:
        csv_rows = read_split_rows(args.data_dir / f"{split}.csv", args.max_rows)
        standardized_rows = []
        for row_index, csv_row in enumerate(csv_rows):
            row, row_failures = standardizer.standardize_row(split, row_index, csv_row)
            standardized_rows.append(row)
            failures.extend(row_failures)
        rows_by_split[split] = standardized_rows

    bin_config = fit_bin_config(args, rows_by_split, stage2, failures)
    parser_contract = build_parser_contract(args, stage2)
    json_dump(output_dir / "mp20_preprocessing_bin_config.json", bin_config)
    json_dump(output_dir / "parser_contract.json", parser_contract)

    scaffold_rows_by_split: Dict[str, List[Dict[str, Any]]] = {split: [] for split in args.splits}
    clipping_counts = {"ratio": 0, "volume": 0, "coord_wrapped": 0}

    if not args.dry_run_summary:
        compiler = ScaffoldCompiler(args, bin_config)
        for split, rows in rows_by_split.items():
            for row in rows:
                if row.get("model_status") != "success":
                    row["scaffold_status"] = "skipped"
                    continue
                scaffold, failure, clipping = compiler.compile(row)
                clipping_counts["ratio"] += clipping.get("ratio", 0)
                clipping_counts["volume"] += clipping.get("volume", 0)
                clipping_counts["coord_wrapped"] += clipping.get("coord_wrapped", 0)
                if scaffold is not None:
                    scaffold_rows_by_split[split].append(scaffold)
                if failure is not None:
                    failures.append(failure)

        for split in args.splits:
            write_jsonl(output_dir / f"mp20_standardized_{split}.jsonl", rows_by_split[split])
            write_jsonl(output_dir / f"mp20_scaffold_{split}.jsonl", scaffold_rows_by_split[split])
        preview_rows = [
            {
                "schema_version": row["schema_version"],
                "prompt": row["prompt"],
                "completion": row["completion"],
                "sft_text": row["sft_text"],
                "tokens": row["tokens"],
                "token_text": row["token_text"],
                "scaffold_lines": row.get("scaffold_lines", row["token_text"].splitlines()),
                "prompt_template_name": row["prompt_template_name"],
                "prompt_template_version": row["prompt_template_version"],
                "grammar_version": row["grammar_version"],
                "sft_preview_only": True,
            }
            for split in args.splits
            for row in scaffold_rows_by_split[split]
        ]
        write_jsonl(output_dir / "sft_preview.jsonl", preview_rows)

    summary = summarize(
        args,
        rows_by_split,
        failures,
        scaffold_rows_by_split,
        clipping_counts,
        stage2,
        dry_run_summary=args.dry_run_summary,
    )
    json_dump(output_dir / "mp20_preprocessing_summary.json", summary)
    if failures and not args.dry_run_summary:
        write_jsonl(output_dir / "mp20_preprocessing_failures.jsonl", failures)
    elif not args.dry_run_summary:
        write_jsonl(output_dir / "mp20_preprocessing_failures.jsonl", [])


def main(argv: Optional[Sequence[str]] = None) -> None:
    """代码：main，功能：命令行入口，解析参数后启动预处理。"""

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    apply_gpu_env(args)
    run(args)


if __name__ == "__main__":
    main()
