"""ScafVPA DPO V2 的 basis、PBC、geometry、C01/C12 与冻结阈值实现。"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from shared.runtime_support.dpo_candidate_io import package_versions, stable_json_sha256
from shared.repair_metrics.dpo_v2_contracts import engineering_threshold


GRAM_EPSILON = 1e-12
X_SCALE_ZERO_ATOL_A = 1e-12
G_SCALE_ZERO_ATOL = 1e-12
NORMALIZATION_CLIP = 2.0
MIN_PERIODIC_DISTANCE_A = 0.5
TRANSLATION_TOL = 1e-10
CIRCULAR_RESULTANT_TOL = 1e-12
OBJECTIVE_ATOL_A2 = 1e-12
OBJECTIVE_RTOL = 1e-10
INTEGER_TOL = 1e-8

POWELL_OPTIONS = {
    "xtol": 1e-10,
    "ftol": 1e-12,
    "maxiter": 500,
    "maxfev": 5000,
    "direc": np.eye(3, dtype=np.float64),
}


@dataclass(frozen=True)
class V2Structure:
    species: tuple[str, ...]
    frac_coords: np.ndarray
    lattice: np.ndarray
    normalization_audit: Mapping[str, Any]

    def __post_init__(self) -> None:
        frac = np.asarray(self.frac_coords, dtype=np.float64)
        lattice = np.asarray(self.lattice, dtype=np.float64)
        if frac.shape != (len(self.species), 3) or lattice.shape != (3, 3):
            raise ValueError("V2 structure shape 无效")
        if not np.isfinite(frac).all() or not np.isfinite(lattice).all():
            raise ValueError("V2 structure 包含非有限数")
        determinant = float(np.linalg.det(lattice))
        if not math.isfinite(determinant) or determinant <= GRAM_EPSILON:
            raise ValueError("V2 lattice 必须有限、非奇异且右手")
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


def _raw_arrays(value: Any) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    if isinstance(value, V2Structure):
        return value.species, value.frac_coords.copy(), value.lattice.copy()
    if hasattr(value, "lattice") and hasattr(value, "frac_coords"):
        return (
            tuple(str(site.specie) for site in value),
            np.asarray(value.frac_coords, dtype=np.float64),
            np.asarray(value.lattice.matrix, dtype=np.float64),
        )
    if not isinstance(value, Mapping):
        raise TypeError("structure 必须是映射或 pymatgen Structure")
    payload = value.get("pymatgen_structure", value)
    if "species" in payload and "frac_coords" in payload:
        lattice = payload.get("lattice_matrix", payload.get("lattice"))
        if isinstance(lattice, Mapping):
            lattice = lattice.get("matrix")
        return (
            tuple(map(str, payload["species"])),
            np.asarray(payload["frac_coords"], dtype=np.float64),
            np.asarray(lattice, dtype=np.float64),
        )
    if "sites" in payload and "lattice" in payload:
        species, coords = [], []
        for site in payload["sites"]:
            species_data = site.get("species") or []
            if not species_data:
                raise ValueError("site 缺少 species")
            species.append(str(species_data[0]["element"]))
            coords.append(site["abc"])
        return (
            tuple(species),
            np.asarray(coords, dtype=np.float64),
            np.asarray(payload["lattice"]["matrix"], dtype=np.float64),
        )
    raise ValueError("无法识别 structure payload")


def normalize_right_handed(value: Any, *, cartesian_atol_A: float = 1e-10) -> V2Structure:
    """在内部结构校验前修复左手基，并记录 wrap 的整数 image shift。"""

    species, raw_frac, raw_lattice = _raw_arrays(value)
    if not np.isfinite(raw_frac).all() or not np.isfinite(raw_lattice).all():
        raise ValueError("raw lattice/coordinates 必须 finite")
    determinant = float(np.linalg.det(raw_lattice))
    if not math.isfinite(determinant) or abs(determinant) <= GRAM_EPSILON:
        raise ValueError("raw lattice 奇异或非有限")
    transform = np.eye(3, dtype=np.float64)
    normalized_lattice = raw_lattice.copy()
    normalized_frac = raw_frac.copy()
    if determinant < 0:
        transform = np.diag([-1.0, 1.0, 1.0])
        normalized_lattice = transform @ raw_lattice
        normalized_frac = raw_frac @ np.linalg.inv(transform)
    before_error = float(np.max(np.abs(raw_frac @ raw_lattice - normalized_frac @ normalized_lattice)))
    if before_error > cartesian_atol_A:
        raise ValueError("right-handed normalization 未保持 Cartesian 等价")
    wrapped = np.mod(normalized_frac, 1.0)
    image_shift = np.rint(normalized_frac - wrapped).astype(np.int64)
    periodic_error = normalized_frac - wrapped - image_shift
    if float(np.max(np.abs(periodic_error))) > INTEGER_TOL:
        raise ValueError("fractional wrap 未保持周期等价")
    audit = {
        "row_vector_convention": "cartesian=frac@lattice",
        "raw_determinant": determinant,
        "right_handed_transform": transform.astype(int).tolist(),
        "cartesian_equivalence_max_abs_A": before_error,
        "fractional_wrap": "[0,1)",
        "integer_image_shift": image_shift.tolist(),
        "periodic_equivalence_max_abs_fractional": float(np.max(np.abs(periodic_error))),
    }
    return V2Structure(species, wrapped, normalized_lattice, audit)


def restore_target_to_source_basis(
    target: V2Structure,
    basis_contract: Mapping[str, Any],
    *,
    cartesian_atol_A: float = 1e-10,
) -> tuple[V2Structure, dict[str, Any]]:
    """只接受上游明确声明的 identity 或批准整数 basis transform。"""

    status = basis_contract.get("status")
    if status not in {"preserved", "explicit_integer_transform"}:
        raise ValueError("basis_correspondence_status_unproven")
    if status == "preserved":
        transform = np.eye(3, dtype=np.float64)
    else:
        transform = np.asarray(basis_contract.get("target_from_source_matrix"), dtype=np.float64)
        if transform.shape != (3, 3) or not np.isfinite(transform).all():
            raise ValueError("显式 basis transform 无效")
        rounded = np.rint(transform)
        if float(np.max(np.abs(transform - rounded))) > INTEGER_TOL:
            raise ValueError("basis transform 不是整数矩阵")
        determinant = round(float(np.linalg.det(rounded)))
        if abs(determinant) != 1:
            raise ValueError("basis transform 不是 unimodular matrix")
        transform = rounded
    restored_lattice = np.linalg.inv(transform) @ target.lattice
    restored_frac = target.frac_coords @ transform
    before = target.frac_coords @ target.lattice
    after = restored_frac @ restored_lattice
    error = float(np.max(np.abs(before - after)))
    if error > cartesian_atol_A:
        raise ValueError("显式 basis 恢复未保持 Cartesian 等价")
    restored = normalize_right_handed(
        {"species": target.species, "frac_coords": restored_frac, "lattice_matrix": restored_lattice},
        cartesian_atol_A=cartesian_atol_A,
    )
    return restored, {
        "basis_correspondence_status": "preserved_or_explicitly_transformed",
        "declared_status": status,
        "target_from_source_matrix": transform.astype(int).tolist(),
        "cartesian_equivalence_max_abs_A": error,
        "basis_contract_sha256": stable_json_sha256(basis_contract),
    }


def canonicalize_translation(value: np.ndarray) -> np.ndarray:
    result = (np.asarray(value, dtype=np.float64) + 0.5) % 1.0 - 0.5
    result[np.isclose(result, 0.5, atol=TRANSLATION_TOL, rtol=0.0)] = -0.5
    return result


def translation_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(canonicalize_translation(np.asarray(left) - np.asarray(right)))))


def _pbc_vectors(lattice: np.ndarray, left: np.ndarray, right: np.ndarray, *, return_d2: bool = False) -> Any:
    try:
        from pymatgen.core import Lattice
        from pymatgen.util.coord import pbc_shortest_vectors
    except ImportError as exc:
        raise RuntimeError("V2 PBC metric 需要 pymatgen") from exc
    return pbc_shortest_vectors(Lattice(lattice), left, right, return_d2=return_d2)


def fixed_mapping_vectors(lattice: np.ndarray, source_frac: np.ndarray, target_frac: np.ndarray) -> np.ndarray:
    vectors = np.asarray(_pbc_vectors(lattice, source_frac, target_frac), dtype=np.float64)
    size = len(source_frac)
    if vectors.shape != (size, size, 3):
        raise RuntimeError(f"pbc_shortest_vectors shape 异常: {vectors.shape}")
    index = np.arange(size)
    return vectors[index, index]


def translation_objective(
    translation: np.ndarray,
    *,
    lattice: np.ndarray,
    source_frac: np.ndarray,
    target_frac: np.ndarray,
) -> float:
    vectors = fixed_mapping_vectors(lattice, source_frac, target_frac - canonicalize_translation(translation))
    value = float(np.mean(np.sum(vectors * vectors, axis=1)))
    return value if math.isfinite(value) else float("inf")


def _objective_close(left: float, right: float) -> bool:
    return abs(left - right) <= OBJECTIVE_ATOL_A2 + OBJECTIVE_RTOL * max(abs(left), abs(right))


def _circular_start(delta: np.ndarray) -> np.ndarray | None:
    result = np.mean(np.exp(2j * np.pi * delta), axis=0)
    if np.any(np.abs(result) < CIRCULAR_RESULTANT_TOL):
        return None
    return canonicalize_translation(np.angle(result) / (2 * np.pi))


def _translation_starts(delta: np.ndarray, candidate_id: str) -> tuple[list[np.ndarray], bool]:
    starts = [np.zeros(3, dtype=np.float64)]
    circular = _circular_start(delta)
    undefined = circular is None
    if circular is not None:
        starts.append(circular)
    indices = list(range(len(delta)))
    if len(indices) > 32:
        indices.sort(key=lambda index: hashlib.sha256(f"{candidate_id}\0{index}".encode()).hexdigest())
        indices = indices[:32]
    starts.extend(canonicalize_translation(delta[index]) for index in indices)
    unique: list[np.ndarray] = []
    for start in starts:
        if not any(translation_distance(start, old) <= TRANSLATION_TOL for old in unique):
            unique.append(canonicalize_translation(start))
    return unique, undefined


def _fixed_point(
    start: np.ndarray,
    *,
    lattice: np.ndarray,
    source_frac: np.ndarray,
    target_frac: np.ndarray,
) -> dict[str, Any]:
    translation = canonicalize_translation(start)
    objective = translation_objective(
        translation, lattice=lattice, source_frac=source_frac, target_frac=target_frac
    )
    history = [objective]
    for iteration in range(1, 101):
        residual_cart = fixed_mapping_vectors(lattice, source_frac, target_frac - translation)
        residual_frac = residual_cart @ np.linalg.inv(lattice)
        update = np.mean(residual_frac, axis=0)
        proposal = canonicalize_translation(translation + update)
        proposed_objective = translation_objective(
            proposal, lattice=lattice, source_frac=source_frac, target_frac=target_frac
        )
        tolerance = OBJECTIVE_ATOL_A2 + OBJECTIVE_RTOL * max(abs(objective), abs(proposed_objective))
        if proposed_objective > objective + tolerance:
            return {
                "valid": False,
                "reason": "objective_increase",
                "translation": translation,
                "objective": objective,
                "iterations": iteration,
                "history": history,
            }
        distance = translation_distance(proposal, translation)
        translation, objective = proposal, proposed_objective
        history.append(objective)
        if distance <= TRANSLATION_TOL:
            return {
                "valid": True,
                "translation": translation,
                "objective": objective,
                "iterations": iteration,
                "history": history,
            }
    return {
        "valid": False,
        "reason": "max_iterations",
        "translation": translation,
        "objective": objective,
        "iterations": 100,
        "history": history,
    }


def solve_global_translation(
    *,
    lattice: np.ndarray,
    source_frac: np.ndarray,
    target_frac: np.ndarray,
    candidate_id: str,
) -> dict[str, Any]:
    """固定 index、mean-squared objective 的确定性多起点求解器。"""

    source = np.asarray(source_frac, dtype=np.float64)
    target = np.asarray(target_frac, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) == 0:
        raise ValueError("translation solver 输入 shape 无效")
    delta = target - source
    starts, circular_undefined = _translation_starts(delta, candidate_id)
    candidates: list[dict[str, Any]] = []
    fixed_audit = []
    minimize = None
    for start in starts:
        fixed = _fixed_point(start, lattice=lattice, source_frac=source, target_frac=target)
        fixed_audit.append({**fixed, "translation": np.asarray(fixed["translation"]).tolist()})
        if fixed["valid"] and math.isfinite(float(fixed["objective"])):
            candidates.append({"solver": "fixed_point", **fixed})
            continue
        # The contract is per start: a rejected/non-converged fixed-point path
        # immediately receives its own bounded Powell fallback.  A successful
        # start must not suppress fallback for another deterministic basin.
        if minimize is None:
            try:
                from scipy.optimize import minimize as scipy_minimize
            except ImportError as exc:
                raise RuntimeError("translation Powell fallback 需要 scipy") from exc
            minimize = scipy_minimize
        if minimize is not None:
            result = minimize(
                lambda value: translation_objective(
                    value, lattice=lattice, source_frac=source, target_frac=target
                ),
                start,
                method="Powell",
                bounds=[(-0.5, 0.5)] * 3,
                options=POWELL_OPTIONS,
            )
            translation = canonicalize_translation(result.x)
            objective = translation_objective(
                translation, lattice=lattice, source_frac=source, target_frac=target
            )
            if bool(result.success) and math.isfinite(objective):
                candidates.append(
                    {
                        "solver": "powell",
                        "valid": True,
                        "translation": translation,
                        "objective": objective,
                        "iterations": int(getattr(result, "nit", -1)),
                        "function_evaluations": int(getattr(result, "nfev", -1)),
                        "message": str(result.message),
                    }
                )
    if not candidates:
        raise RuntimeError("translation_solver_failure")
    candidates.sort(key=lambda row: (float(row["objective"]), tuple(canonicalize_translation(row["translation"]))))
    best = candidates[0]
    for current in candidates[1:]:
        if _objective_close(float(current["objective"]), float(best["objective"])):
            if tuple(canonicalize_translation(current["translation"])) < tuple(
                canonicalize_translation(best["translation"])
            ):
                best = current
        elif float(current["objective"]) < float(best["objective"]):
            best = current
    translation = canonicalize_translation(best["translation"])
    vectors = fixed_mapping_vectors(lattice, source, target - translation)
    objective = float(np.mean(np.sum(vectors * vectors, axis=1)))
    return {
        "translation_fractional": translation.tolist(),
        "translation_solver": best["solver"],
        "converged": True,
        "iterations": int(best.get("iterations", -1)),
        "objective_mean_squared_A2": objective,
        "rms_displacement_A": float(math.sqrt(objective)),
        "displacements_cartesian_A": vectors.tolist(),
        "circular_mean_undefined": circular_undefined,
        "num_deterministic_starts": len(starts),
        "fixed_point_audit": fixed_audit,
    }


def _lattice_angles(lattice: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(lattice, axis=1)
    pairs = ((1, 2), (0, 2), (0, 1))
    return np.asarray(
        [
            math.degrees(
                math.acos(float(np.clip(np.dot(lattice[i], lattice[j]) / (lengths[i] * lengths[j]), -1, 1)))
            )
            for i, j in pairs
        ]
    )


def lattice_metrics(source: V2Structure, target: V2Structure) -> dict[str, Any]:
    gram_source = source.lattice @ source.lattice.T
    gram_target = target.lattice @ target.lattice.T
    denominator = float(np.linalg.norm(gram_source))
    if denominator <= GRAM_EPSILON:
        raise ValueError("source Gram norm 退化")
    lengths_source = np.linalg.norm(source.lattice, axis=1)
    lengths_target = np.linalg.norm(target.lattice, axis=1)
    return {
        "dG": float(np.linalg.norm(gram_target - gram_source) / (denominator + GRAM_EPSILON)),
        "dV_audit": float(abs(target.volume - source.volume) / source.volume),
        "dL_audit": (np.abs(lengths_target - lengths_source) / lengths_source).tolist(),
        "dTheta_deg_audit": np.abs(_lattice_angles(target.lattice) - _lattice_angles(source.lattice)).tolist(),
        "audit_usage": {
            "used_in_metric": False,
            "used_in_gate": False,
            "used_in_matching": False,
            "used_in_reporting_main": False,
        },
    }


def raw_structure_difference_v2(
    source_value: Any,
    target_value: Any,
    *,
    candidate_id: str,
    basis_contract: Mapping[str, Any],
    source_stage: str,
    hungarian_audit: bool = False,
) -> dict[str, Any]:
    source = normalize_right_handed(source_value)
    target_raw = normalize_right_handed(target_value)
    target, basis_audit = restore_target_to_source_basis(target_raw, basis_contract)
    if source.natom != target.natom or source.composition != target.composition:
        raise ValueError("stage 间 natom/composition 不守恒")
    if source.species != target.species:
        raise ValueError("stage 间 species index tuple 不守恒")
    displacement = solve_global_translation(
        lattice=source.lattice,
        source_frac=source.frac_coords,
        target_frac=target.frac_coords,
        candidate_id=candidate_id,
    )
    result = {
        "dX": displacement["rms_displacement_A"],
        **lattice_metrics(source, target),
        **displacement,
        "mapping": list(range(source.natom)),
        "displacement_reference_lattice": source_stage,
        "displacement_semantics": "non_affine_internal_displacement_in_source_lattice",
        "basis_audit": basis_audit,
    }
    if hungarian_audit:
        try:
            from scipy.optimize import linear_sum_assignment

            shifted = target.frac_coords - np.asarray(displacement["translation_fractional"])
            _, d2 = _pbc_vectors(source.lattice, source.frac_coords, shifted, return_d2=True)
            squared = np.asarray(d2, dtype=np.float64)
            assignment_squared = []
            assignment = []
            for species in sorted(set(source.species)):
                left_indices = [index for index, value in enumerate(source.species) if value == species]
                right_indices = [index for index, value in enumerate(target.species) if value == species]
                block = squared[np.ix_(left_indices, right_indices)]
                rows, columns = linear_sum_assignment(block)
                for row_index, column_index in zip(rows, columns):
                    assignment_squared.append(float(block[row_index, column_index]))
                    assignment.append([left_indices[int(row_index)], right_indices[int(column_index)]])
            result.update(
                {
                    "dX_assignment_audit_A": float(math.sqrt(np.mean(assignment_squared))),
                    "assignment_audit_mapping": sorted(assignment),
                    "assignment_audit_used_in_metric": False,
                    "assignment_audit_used_in_gate": False,
                    "assignment_audit_used_in_matching": False,
                    "assignment_audit_algorithm": "species-aware Hungarian on official pbc_shortest_vectors d2",
                }
            )
        except Exception as exc:
            result.update(
                {
                    "dX_assignment_audit_A": None,
                    "assignment_audit_error": str(exc),
                    "assignment_audit_used_in_metric": False,
                }
            )
    return result


def shortest_self_image(lattice_matrix: np.ndarray, *, radius_atol_A: float = 1e-10) -> dict[str, Any]:
    """用 pymatgen LLL 映射寻找最短非零 lattice translation。"""

    try:
        from pymatgen.core import Lattice
    except ImportError as exc:
        raise RuntimeError("self-image metric 需要 pymatgen") from exc
    lattice = Lattice(lattice_matrix)
    lll = lattice.get_lll_reduced_lattice()
    radius = float(np.nextafter(min(lll.abc) + radius_atol_A, math.inf))
    points = lll.get_points_in_sphere(np.zeros((1, 3)), np.zeros(3), radius)
    candidates = []
    for frac, distance, _, image in points:
        n_lll = np.asarray(image, dtype=np.float64)
        n_original_float = np.asarray(lattice.get_frac_coords_from_lll(n_lll), dtype=np.float64)
        n_original = np.rint(n_original_float).astype(np.int64)
        if float(np.max(np.abs(n_original_float - n_original))) > INTEGER_TOL:
            raise RuntimeError("LLL image 无法恢复为原 basis 整数 jimage")
        manual = n_lll @ np.asarray(lattice.lll_mapping)
        if float(np.max(np.abs(manual - n_original_float))) > INTEGER_TOL:
            raise RuntimeError("LLL official/manual mapping 不一致")
        if np.all(n_original == 0):
            continue
        distance_original = float(np.linalg.norm(n_original @ np.asarray(lattice.matrix)))
        distance_lll = float(np.linalg.norm(n_lll @ np.asarray(lll.matrix)))
        if abs(distance_original - distance_lll) > 1e-8:
            raise RuntimeError("LLL/original self-image 距离不一致")
        candidates.append((distance_original, tuple(n_original.tolist()), tuple(n_lll.tolist())))
    if not candidates:
        raise RuntimeError("self_image_enumeration_failure")
    candidates.sort()
    distance, original, reduced = candidates[0]
    return {
        "min_self_image_distance_A": distance,
        "original_jimage": list(original),
        "lll_jimage": list(reduced),
        "enumeration_radius_A": radius,
        "candidate_image_count": len(candidates),
    }


def _parser_bounds(parser_contract: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    lengths = parser_contract.get("lengths_A") or parser_contract.get("lattice_lengths_A")
    angles = parser_contract.get("angles_deg") or parser_contract.get("lattice_angles_deg")
    if not isinstance(lengths, Mapping) or not isinstance(angles, Mapping):
        raise ValueError("parser contract 缺少标准化 lengths_A/angles_deg")
    return lengths, angles


def _inside_bounds(values: np.ndarray, bounds: Mapping[str, Any]) -> bool:
    lower_value, upper_value = bounds.get("min"), bounds.get("max")
    lower_ok = np.ones_like(values, dtype=bool)
    upper_ok = np.ones_like(values, dtype=bool)
    if lower_value is not None:
        lower = float(lower_value)
        lower_ok = values >= lower if bool(bounds.get("min_inclusive", True)) else values > lower
    if upper_value is not None:
        upper = float(upper_value)
        upper_ok = values <= upper if bool(bounds.get("max_inclusive", True)) else values < upper
    return bool(np.all(lower_ok & upper_ok))


def geometry_gate_v2(
    value: Any,
    *,
    parser_contract: Mapping[str, Any],
    mp20_vpa_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    structure = normalize_right_handed(value)
    lengths = np.linalg.norm(structure.lattice, axis=1)
    angles = _lattice_angles(structure.lattice)
    length_bounds, angle_bounds = _parser_bounds(parser_contract)
    parser_pass = _inside_bounds(lengths, length_bounds) and _inside_bounds(angles, angle_bounds)
    try:
        _, d2 = _pbc_vectors(
            structure.lattice, structure.frac_coords, structure.frac_coords, return_d2=True
        )
        distance_squared = np.asarray(d2, dtype=np.float64)
        if structure.natom > 1:
            np.fill_diagonal(distance_squared, math.inf)
            min_inter = float(math.sqrt(float(np.min(distance_squared))))
        else:
            # There is no i != j pair in a one-site cell.  ``None`` is the
            # scientifically correct not-applicable value and remains valid
            # strict JSON; +Inf previously made the whole candidate manifest
            # impossible to serialize for valid one-site G2 candidates.
            min_inter = None
        self_image = shortest_self_image(structure.lattice)
        min_self = float(self_image["min_self_image_distance_A"])
    except Exception as exc:
        return {
            "physical_geometry_gate_pass": False,
            "failure_code": "periodic_distance_failure",
            "error": str(exc),
        }
    vpa = structure.volume / structure.natom
    condition = float(np.linalg.cond(structure.lattice))
    failure_flags = []
    if not np.isfinite(lengths).all() or not np.isfinite(angles).all():
        failure_flags.append("nonfinite_lattice_length_or_angle")
    if not parser_pass:
        failure_flags.append("parser_geometry_bounds_failure")
    if min_inter is not None and not math.isfinite(min_inter):
        failure_flags.append("nonfinite_inter_site_distance")
    if min_inter is not None and min_inter < MIN_PERIODIC_DISTANCE_A:
        failure_flags.append("intersite_overlap")
    if not math.isfinite(min_self):
        failure_flags.append("nonfinite_self_image_distance")
    if min_self < MIN_PERIODIC_DISTANCE_A:
        failure_flags.append("self_image_too_short")
    if not math.isfinite(vpa) or vpa <= 0:
        failure_flags.append("invalid_volume_per_atom")
    if not math.isfinite(condition):
        failure_flags.append("nonfinite_lattice_condition_number")
    domain_support = None
    if mp20_vpa_range is not None and math.isfinite(vpa):
        lower, upper = map(float, mp20_vpa_range)
        tolerance = max(1e-8, 1e-8 * max(abs(lower), abs(upper)))
        domain_support = lower - tolerance <= vpa <= upper + tolerance
    min_inter_output = min_inter if min_inter is not None and math.isfinite(min_inter) else None
    min_self_output = min_self if math.isfinite(min_self) else None
    min_periodic_output = (
        min_self_output
        if min_inter_output is None
        else min(min_inter_output, min_self_output)
        if min_self_output is not None
        else min_inter_output
    )
    self_image_output = {
        **self_image,
        "min_self_image_distance_A": min_self_output,
        "enumeration_radius_A": (
            self_image.get("enumeration_radius_A")
            if math.isfinite(float(self_image.get("enumeration_radius_A", math.nan)))
            else None
        ),
    }
    return {
        "physical_geometry_gate_pass": not failure_flags,
        "failure_flags": failure_flags,
        "failure_code": failure_flags[0] if failure_flags else None,
        "lattice_lengths_A": [float(value) if math.isfinite(float(value)) else None for value in lengths],
        "lattice_angles_deg": [float(value) if math.isfinite(float(value)) else None for value in angles],
        "volume_per_atom_A3": vpa if math.isfinite(vpa) else None,
        "lattice_condition_number": condition if math.isfinite(condition) else None,
        "condition_number_warning_only": math.isfinite(condition) and condition > 10,
        "min_inter_site_distance_A": min_inter_output,
        **self_image_output,
        "min_periodic_distance_A": min_periodic_output,
        "mp20_domain_support_pass": domain_support,
        "minimum_distance_contract": engineering_threshold(
            MIN_PERIODIC_DISTANCE_A,
            unit="angstrom",
            scope="S0/S1/S2 round0 and corresponding fresh rollout",
        ),
        "normalization_audit": structure.normalization_audit,
    }


def fit_p95_v2(values: Sequence[float], *, component: str, unit: str, zero_atol: float) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{component} 没有 finite scaler 输入")
    all_near_zero = bool(np.all(np.abs(array) <= zero_atol))
    scale = float(np.percentile(array, 95, method="linear"))
    if all_near_zero or not math.isfinite(scale) or scale <= zero_atol:
        raise RuntimeError(f"degenerate_repair_scale:{component}")
    return {
        "component": component,
        "scale": scale,
        "degenerate": False,
        "component_enabled": True,
        "num_values": int(array.size),
        "percentile": 95.0,
        "method": "linear",
        "zero_atol": zero_atol,
        "unit": unit,
        "numpy_version": np.__version__,
        "threshold_metadata": engineering_threshold(
            {"quantile": 0.95, "zero_atol": zero_atol},
            unit=unit,
            scope=f"{component} round0 train scaler and corresponding fresh rollout",
        ),
    }


def normalized_component_v2(value: float, scale_record: Mapping[str, Any]) -> float:
    if scale_record.get("degenerate") or not scale_record.get("component_enabled", True):
        raise RuntimeError("正式 V2 不允许 degenerate/disabled scaler")
    scale = float(scale_record["scale"])
    if not math.isfinite(value) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("normalized component 输入无效")
    return float(np.clip(value / scale, 0.0, NORMALIZATION_CLIP))


def combined_c_metric_v2(
    raw: Mapping[str, Any], *, displacement_scale: Mapping[str, Any], gram_scale: Mapping[str, Any]
) -> float:
    return 0.5 * normalized_component_v2(float(raw["dX"]), displacement_scale) + 0.5 * normalized_component_v2(
        float(raw["dG"]), gram_scale
    )


def fit_preference_contract_v2(c01: Sequence[float], c12: Sequence[float]) -> dict[str, Any]:
    a, b = np.asarray(c01, dtype=np.float64), np.asarray(c12, dtype=np.float64)
    if len(a) != len(b) or len(a) < 4 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("preference contract 至少需要四条 finite、对齐的 Core 记录")
    q25 = float(np.percentile(a, 25, method="linear"))
    q75 = float(np.percentile(a, 75, method="linear"))
    c12_q25 = float(np.percentile(b, 25, method="linear"))
    c12_q75 = float(np.percentile(b, 75, method="linear"))
    m01 = float(np.clip(0.2 * (q75 - q25), 0.05, 0.25))
    eps12 = float(np.clip(0.2 * (c12_q75 - c12_q25), 0.05, 0.20))
    tiers = np.where(a <= q25, "R0", np.where(a <= q75, "R1", "R2"))
    counts = {name: int(np.sum(tiers == name)) for name in ("R0", "R1", "R2")}
    disabled = []
    allowed = (("R0", "R0"), ("R0", "R1"), ("R0", "R2"), ("R1", "R1"), ("R1", "R2"), ("R2", "R2"))
    for left, right in allowed:
        if counts[left] == 0 or counts[right] == 0:
            disabled.append(f"{left}->{right}")
    return {
        "repair_tiers": {
            "q25": q25,
            "q75": q75,
            "tau01_alias": "repair_tiers.q25",
            "counts": counts,
            "repair_tier_degenerate": q25 >= q75,
            "disabled_channels": disabled,
        },
        "m01": m01,
        "epsilon12": eps12,
        "u12": 2.0 * eps12,
        "percentile_method": "linear",
        "num_values": int(len(a)),
        "low_sample_warning": len(a) < 100,
        "threshold_metadata": {
            "iqr_coefficient": engineering_threshold(0.2, unit="dimensionless", scope="m01 and epsilon12"),
            "m01_clip": engineering_threshold([0.05, 0.25], unit="normalized C01", scope="RTMP C01 margin"),
            "epsilon12_clip": engineering_threshold([0.05, 0.20], unit="normalized C12", scope="RTMP Q classification"),
            "u12_multiplier": engineering_threshold(2.0, unit="epsilon12 multiples", scope="RTMP Qplus upper bound"),
        },
    }


def metric_contract_v2() -> dict[str, Any]:
    return {
        "schema": "scafvpa_metric_contract_v2",
        "gram_epsilon": GRAM_EPSILON,
        "normalization_clip": NORMALIZATION_CLIP,
        "weights": {"dX": 0.5, "dG": 0.5},
        "translation": {
            "objective": "mean_squared_fixed_index_pbc_displacement",
            "translation_tolerance_linf": TRANSLATION_TOL,
            "circular_resultant_tolerance": CIRCULAR_RESULTANT_TOL,
            "objective_atol_A2": OBJECTIVE_ATOL_A2,
            "objective_rtol": OBJECTIVE_RTOL,
            "powell": {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in POWELL_OPTIONS.items()},
        },
        "thresholds": {
            "normalization_clip": engineering_threshold(2.0, unit="dimensionless", scope="C01/C12"),
            "minimum_periodic_distance": engineering_threshold(0.5, unit="angstrom", scope="S0/S1/S2"),
        },
        "packages": package_versions(["numpy", "scipy", "pymatgen"]),
    }
