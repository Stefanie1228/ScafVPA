"""计算 S0、S1、S2 周期晶体结构差异及 C01/C12。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


NUMERIC_TOLERANCE = 1e-12


@dataclass(frozen=True)
class StructureArrays:
    """不依赖 pymatgen 的最小晶体结构数组表示。"""

    species: tuple[str, ...]
    frac_coords: np.ndarray
    lattice: np.ndarray

    def __post_init__(self) -> None:
        frac = np.asarray(self.frac_coords, dtype=np.float64)
        lattice = np.asarray(self.lattice, dtype=np.float64)
        if frac.shape != (len(self.species), 3):
            raise ValueError("fractional coordinates 的形状必须是 (natom, 3)")
        if lattice.shape != (3, 3):
            raise ValueError("lattice matrix 的形状必须是 (3, 3)")
        if not np.isfinite(frac).all() or not np.isfinite(lattice).all():
            raise ValueError("结构坐标和晶格必须全部为有限数")
        determinant = float(np.linalg.det(lattice))
        if not math.isfinite(determinant) or abs(determinant) <= NUMERIC_TOLERANCE:
            raise ValueError("晶格矩阵奇异")
        if determinant < 0:
            raise ValueError("晶格矩阵体积方向为负")
        object.__setattr__(self, "frac_coords", frac)
        object.__setattr__(self, "lattice", lattice)

    @property
    def natom(self) -> int:
        return len(self.species)

    @property
    def volume(self) -> float:
        return float(np.linalg.det(self.lattice))

    @property
    def composition(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for symbol in self.species:
            result[symbol] = result.get(symbol, 0) + 1
        return result


def structure_arrays(value: Any) -> StructureArrays:
    """从 pymatgen Structure、as_dict 或紧凑字段构建数组表示。"""

    if isinstance(value, StructureArrays):
        return value
    if hasattr(value, "lattice") and hasattr(value, "frac_coords"):
        species = tuple(str(site.specie) for site in value)
        return StructureArrays(species, np.asarray(value.frac_coords), np.asarray(value.lattice.matrix))
    if not isinstance(value, Mapping):
        raise TypeError("结构必须是 Structure、StructureArrays 或字典")
    if "species" in value and "frac_coords" in value:
        lattice = value.get("lattice_matrix", value.get("lattice"))
        if isinstance(lattice, Mapping):
            lattice = lattice.get("matrix")
        return StructureArrays(tuple(map(str, value["species"])), np.asarray(value["frac_coords"]), np.asarray(lattice))
    if "sites" in value and "lattice" in value:
        species = []
        coords = []
        for site in value["sites"]:
            species_data = site.get("species", [])
            if not species_data:
                raise ValueError("pymatgen 结构字典中的 site 缺少 species")
            species.append(str(species_data[0]["element"]))
            coords.append(site["abc"])
        return StructureArrays(tuple(species), np.asarray(coords), np.asarray(value["lattice"]["matrix"]))
    raise ValueError("无法识别结构字典格式")


def _wrap_fractional(delta: np.ndarray) -> np.ndarray:
    return delta - np.rint(delta)


def _translation_for_fixed_mapping(
    delta_frac: np.ndarray,
    lattice: np.ndarray | None = None,
    iterations: int = 32,
) -> np.ndarray:
    """迭代求去除整体周期平移后的分数坐标平移。"""

    if len(delta_frac) == 0:
        return np.zeros(3, dtype=np.float64)
    starts = [np.zeros(3), *[row.copy() for row in delta_frac[: min(32, len(delta_frac))]]]
    best_translation = np.zeros(3)
    best_score = float("inf")
    for start in starts:
        translation = _wrap_fractional(np.asarray(start, dtype=np.float64))
        for _ in range(iterations):
            residual = _wrap_fractional(delta_frac - translation)
            update = residual.mean(axis=0)
            new_translation = _wrap_fractional(translation + update)
            if np.linalg.norm(_wrap_fractional(new_translation - translation)) <= 1e-13:
                translation = new_translation
                break
            translation = new_translation
        residual = _wrap_fractional(delta_frac - translation)
        scored_residual = residual if lattice is None else residual @ lattice
        score = float(np.sum(scored_residual * scored_residual))
        tie = tuple(np.round(_wrap_fractional(translation), 14))
        best_tie = tuple(np.round(_wrap_fractional(best_translation), 14))
        if score < best_score - 1e-14 or (abs(score - best_score) <= 1e-14 and tie < best_tie):
            best_score = score
            best_translation = translation
    return _wrap_fractional(best_translation)


def _fixed_mapping_displacement(a: StructureArrays, b: StructureArrays) -> dict[str, Any]:
    delta_frac = b.frac_coords - a.frac_coords
    translation = _translation_for_fixed_mapping(delta_frac, a.lattice)
    residual_frac = _wrap_fractional(delta_frac - translation)
    residual_cart = residual_frac @ a.lattice
    norms = np.linalg.norm(residual_cart, axis=1)
    return {
        "mapping": list(range(a.natom)),
        "translation_fractional": translation.tolist(),
        "displacements_cartesian": residual_cart.tolist(),
        "rms_displacement_A": float(np.sqrt(np.mean(norms**2))) if len(norms) else 0.0,
        "max_displacement_A": float(norms.max()) if len(norms) else 0.0,
    }


def _assignment_mapping(a: StructureArrays, b: StructureArrays, translation: np.ndarray) -> list[int]:
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError as exc:
        raise RuntimeError("计算 C12 需要 scipy.optimize.linear_sum_assignment") from exc
    mapping = [-1] * a.natom
    for symbol in sorted(set(a.species)):
        left = [index for index, item in enumerate(a.species) if item == symbol]
        right = [index for index, item in enumerate(b.species) if item == symbol]
        if len(left) != len(right):
            raise ValueError("C12 两个结构的元素组成不同")
        delta = b.frac_coords[right][None, :, :] - a.frac_coords[left][:, None, :] - translation
        cart = _wrap_fractional(delta) @ a.lattice
        cost = np.sum(cart * cart, axis=2)
        rows, columns = linear_sum_assignment(cost)
        for row, column in zip(rows.tolist(), columns.tolist()):
            mapping[left[row]] = right[column]
    if any(index < 0 for index in mapping):
        raise RuntimeError("同元素 Hungarian assignment 没有覆盖全部原子")
    return mapping


def _assigned_displacement(a: StructureArrays, b: StructureArrays) -> dict[str, Any]:
    starts = [np.zeros(3)]
    for symbol in sorted(set(a.species)):
        left = [index for index, item in enumerate(a.species) if item == symbol]
        right = [index for index, item in enumerate(b.species) if item == symbol]
        for i in left[:4]:
            for j in right[:4]:
                starts.append(_wrap_fractional(b.frac_coords[j] - a.frac_coords[i]))
    best: dict[str, Any] | None = None
    for start in starts:
        translation = np.asarray(start, dtype=np.float64)
        mapping: list[int] = []
        for _ in range(32):
            mapping = _assignment_mapping(a, b, translation)
            delta = b.frac_coords[mapping] - a.frac_coords
            new_translation = _translation_for_fixed_mapping(delta, a.lattice)
            if np.linalg.norm(_wrap_fractional(new_translation - translation)) <= 1e-13:
                translation = new_translation
                break
            translation = new_translation
        delta = b.frac_coords[mapping] - a.frac_coords
        residual_frac = _wrap_fractional(delta - translation)
        residual_cart = residual_frac @ a.lattice
        norms = np.linalg.norm(residual_cart, axis=1)
        current = {
            "mapping": mapping,
            "translation_fractional": _wrap_fractional(translation).tolist(),
            "displacements_cartesian": residual_cart.tolist(),
            "rms_displacement_A": float(np.sqrt(np.mean(norms**2))) if len(norms) else 0.0,
            "max_displacement_A": float(norms.max()) if len(norms) else 0.0,
        }
        key = (
            current["rms_displacement_A"],
            tuple(mapping),
            tuple(np.round(current["translation_fractional"], 14)),
        )
        if best is None or key < best["_key"]:
            current["_key"] = key
            best = current
    assert best is not None
    best.pop("_key")
    return best


def _lattice_metrics(a: StructureArrays, b: StructureArrays) -> dict[str, Any]:
    gram_a = a.lattice @ a.lattice.T
    gram_b = b.lattice @ b.lattice.T
    denominator = float(np.linalg.norm(gram_a))
    if denominator <= NUMERIC_TOLERANCE:
        raise ValueError("参考晶格 Gram matrix 范数为零")
    lengths_a = np.linalg.norm(a.lattice, axis=1)
    lengths_b = np.linalg.norm(b.lattice, axis=1)

    def angles(matrix: np.ndarray) -> np.ndarray:
        pairs = ((1, 2), (0, 2), (0, 1))
        values = []
        lengths = np.linalg.norm(matrix, axis=1)
        for left, right in pairs:
            cosine = np.dot(matrix[left], matrix[right]) / (lengths[left] * lengths[right])
            values.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
        return np.asarray(values)

    return {
        "dG": float(np.linalg.norm(gram_b - gram_a) / (denominator + NUMERIC_TOLERANCE)),
        "relative_volume_change": float(abs(b.volume - a.volume) / a.volume),
        "relative_length_changes": (np.abs(lengths_b - lengths_a) / lengths_a).astype(np.float64).tolist(),
        "angle_changes_deg": np.abs(angles(b.lattice) - angles(a.lattice)).astype(np.float64).tolist(),
    }


def raw_structure_difference(a_value: Any, b_value: Any, *, allow_same_element_assignment: bool) -> dict[str, Any]:
    """计算未归一化结构差异；C01 禁止 assignment，C12 允许同元素 assignment。"""

    a = structure_arrays(a_value)
    b = structure_arrays(b_value)
    if a.natom != b.natom or a.composition != b.composition:
        raise ValueError("两个阶段结构的原子数或元素组成不同")
    if not allow_same_element_assignment and a.species != b.species:
        raise ValueError("C01 要求 S0/S1 的 species index 顺序保持不变")
    displacement = _assigned_displacement(a, b) if allow_same_element_assignment else _fixed_mapping_displacement(a, b)
    return {**displacement, **_lattice_metrics(a, b), "dX": displacement["rms_displacement_A"]}


def fit_p95(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("没有有效训练值，不能拟合 P95")
    if not np.isfinite(array).all():
        raise ValueError("P95 训练值包含非有限数")
    if np.all(np.abs(array) <= NUMERIC_TOLERANCE):
        return {"scale": None, "degenerate": True, "num_values": int(array.size)}
    scale = float(np.percentile(array, 95))
    if not math.isfinite(scale) or scale <= NUMERIC_TOLERANCE:
        raise ValueError("P95 与训练值分布矛盾或接近零")
    return {"scale": scale, "degenerate": False, "num_values": int(array.size)}


def normalized_component(value: float, scale_record: Mapping[str, Any]) -> float:
    if scale_record.get("degenerate"):
        return 0.0
    scale = float(scale_record["scale"])
    return float(np.clip(float(value) / scale, 0.0, 2.0))


def combined_c_metric(
    raw: Mapping[str, Any],
    *,
    displacement_scale: Mapping[str, Any],
    gram_scale: Mapping[str, Any],
) -> float:
    return 0.5 * normalized_component(float(raw["dX"]), displacement_scale) + 0.5 * normalized_component(
        float(raw["dG"]), gram_scale
    )


def fit_pair_thresholds(c01: Sequence[float], c12: Sequence[float]) -> dict[str, float]:
    a = np.asarray(c01, dtype=np.float64)
    b = np.asarray(c12, dtype=np.float64)
    if a.size == 0 or b.size == 0 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("preference-train 没有可用的 C01/C12")
    iqr01 = float(np.percentile(a, 75) - np.percentile(a, 25))
    iqr12 = float(np.percentile(b, 75) - np.percentile(b, 25))
    return {
        "m01": float(np.clip(0.2 * iqr01, 0.05, 0.25)),
        "eps12": float(np.clip(0.2 * iqr12, 0.05, 0.20)),
        "tau01": float(np.percentile(a, 25)),
    }
