"""Minimal validity and COV kernels for the ScafVAP evaluation environment.

The original ``models_ddpm.eval_utils`` module imports the complete DiffCSP
training stack at module import time.  The final ScafVPA evaluation only needs
three small, CPU-side metric kernels, so importing that module incorrectly
makes ``diffcsp`` a dependency of the ScafVAP environment.

The formulas below intentionally match the DPO_V3 ``models_ddpm/eval_utils.py``
implementation.  The composition scaler constants and element table are loaded
from FlowLLM's vendored CrystalLLM ``eval_util.py`` (the same CDVAE constants)
instead of from DiffCSP.
"""

from __future__ import annotations

import importlib.util
import itertools
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


CRYSTALLLM_EVAL_UTIL = Path("/yourpath") / 'rfm/generation_evaluation/eval_util.py'


@lru_cache(maxsize=1)
def _load_eval_util() -> Any:
    if not CRYSTALLLM_EVAL_UTIL.is_file():
        raise FileNotFoundError(
            "missing FlowLLM CrystalLLM metric constants: "
            f"{CRYSTALLLM_EVAL_UTIL}"
        )
    specification = importlib.util.spec_from_file_location(
        "scafdpo64_crystalllm_eval_util", CRYSTALLLM_EVAL_UTIL
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot load {CRYSTALLLM_EVAL_UTIL}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    for name in ("chemical_symbols", "StandardScaler", "CompScalerMeans", "CompScalerStds"):
        if not hasattr(module, name):
            raise RuntimeError(f"{CRYSTALLLM_EVAL_UTIL} is missing {name}")
    return module


def preflight() -> dict[str, Any]:
    """Import every runtime dependency used by these metric kernels."""

    import scipy
    import smact
    from smact.screening import pauling_test  # noqa: F401

    utility = _load_eval_util()
    means = np.asarray(utility.CompScalerMeans, dtype=float)
    stds = np.asarray(utility.CompScalerStds, dtype=float)
    if means.ndim != 1 or means.size == 0 or means.shape != stds.shape:
        raise RuntimeError("invalid CrystalLLM composition-scaler constants")
    if not np.isfinite(means).all() or not np.isfinite(stds).all() or np.any(stds == 0):
        raise RuntimeError("non-finite or zero CrystalLLM composition-scaler constants")
    if len(utility.chemical_symbols) <= 99:
        raise RuntimeError("CrystalLLM element table does not cover the frozen Z < 100 domain")
    scaler = utility.StandardScaler(means=means, stds=stds, replace_nan_token=0.0)
    scaled_means = np.asarray(scaler.transform([means]), dtype=float)
    if scaled_means.shape != (1, means.size) or not np.allclose(scaled_means, 0.0):
        raise RuntimeError("CrystalLLM composition scaler failed its zero-mean smoke test")
    return {
        "eval_util": str(CRYSTALLLM_EVAL_UTIL),
        "composition_features": int(means.size),
        "scipy": scipy.__version__,
        "smact": getattr(smact, "__version__", "unknown"),
    }


def smact_validity(
    composition: Sequence[int],
    counts: Sequence[int],
    use_pauling_test: bool = True,
    include_alloys: bool = True,
) -> bool:
    """Match DPO_V3 ``models_ddpm.eval_utils.smact_validity`` exactly."""

    import smact
    from smact.screening import pauling_test

    utility = _load_eval_util()
    element_symbols = tuple(utility.chemical_symbols[int(element)] for element in composition)
    space = smact.element_dictionary(element_symbols)
    smact_elements = [entry[1] for entry in space.items()]
    electronegativities = [element.pauling_eneg for element in smact_elements]
    oxidation_combinations = [element.oxidation_states for element in smact_elements]
    if len(set(element_symbols)) == 1:
        return True
    if include_alloys and all(symbol in smact.metals for symbol in element_symbols):
        return True

    threshold = np.max(counts)
    number_of_combinations = 1
    for oxidation_states in oxidation_combinations:
        number_of_combinations *= len(oxidation_states)
    if number_of_combinations > 10_000_000:
        return False

    for oxidation_states in itertools.product(*oxidation_combinations):
        stoichiometries = [(count,) for count in counts]
        neutral, _ratios = smact.neutral_ratios(
            oxidation_states,
            stoichs=stoichiometries,
            threshold=threshold,
        )
        if not neutral:
            continue
        electronegativity_ok = True
        if use_pauling_test:
            try:
                electronegativity_ok = pauling_test(oxidation_states, electronegativities)
            except TypeError:
                # Preserve the reference behavior for elements without EN data.
                electronegativity_ok = True
        if electronegativity_ok:
            return True
    return False


def structure_validity(crystal: Any, cutoff: float = 0.5) -> bool:
    """Match DPO_V3 ``models_ddpm.eval_utils.structure_validity`` exactly."""

    distance_matrix = np.asarray(crystal.distance_matrix)
    distance_matrix = distance_matrix + np.diag(
        np.ones(distance_matrix.shape[0]) * (cutoff + 10.0)
    )
    return bool(distance_matrix.min() >= cutoff and crystal.volume >= 0.1)


def _filter_fingerprints(
    structure_fingerprints: Sequence[Any],
    composition_fingerprints: Sequence[Any],
) -> tuple[list[Any], list[Any]]:
    if len(structure_fingerprints) != len(composition_fingerprints):
        raise ValueError("structure/composition fingerprint lengths differ")
    filtered = [
        (structure, composition)
        for structure, composition in zip(structure_fingerprints, composition_fingerprints)
        if structure is not None and composition is not None
    ]
    return [item[0] for item in filtered], [item[1] for item in filtered]


def compute_cov(
    crystals: Sequence[Any],
    reference_crystals: Sequence[Any],
    struc_cutoff: float,
    comp_cutoff: float,
    num_gen_crystals: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Match the frozen DPO_V3 COV formula without importing DiffCSP.

    In particular, precision uses the pre-filter ``num_gen_crystals`` as its
    denominator.  Invalid generated fingerprints therefore remain failures.
    """

    from scipy.spatial.distance import cdist

    structure_fingerprints = [crystal.struct_fp for crystal in crystals]
    composition_fingerprints = [crystal.comp_fp for crystal in crystals]
    reference_structure_fingerprints = [crystal.struct_fp for crystal in reference_crystals]
    reference_composition_fingerprints = [crystal.comp_fp for crystal in reference_crystals]
    if len(reference_structure_fingerprints) != len(reference_composition_fingerprints):
        raise ValueError("reference structure/composition fingerprint lengths differ")
    if num_gen_crystals is None:
        num_gen_crystals = len(structure_fingerprints)
    if num_gen_crystals <= 0:
        raise ValueError("num_gen_crystals must be positive")

    structure_fingerprints, composition_fingerprints = _filter_fingerprints(
        structure_fingerprints, composition_fingerprints
    )
    if not structure_fingerprints:
        raise ValueError("no generated crystal has both fingerprints")
    if not reference_structure_fingerprints:
        raise ValueError("no reference crystal fingerprints were provided")
    if any(value is None for value in reference_structure_fingerprints):
        raise ValueError("reference structure fingerprint is missing")
    if any(value is None for value in reference_composition_fingerprints):
        raise ValueError("reference composition fingerprint is missing")

    utility = _load_eval_util()
    scaler = utility.StandardScaler(
        means=np.asarray(utility.CompScalerMeans),
        stds=np.asarray(utility.CompScalerStds),
        replace_nan_token=0.0,
    )
    composition_fingerprints = scaler.transform(composition_fingerprints)
    reference_composition_fingerprints = scaler.transform(reference_composition_fingerprints)

    structure_distances = cdist(
        np.asarray(structure_fingerprints), np.asarray(reference_structure_fingerprints)
    )
    composition_distances = cdist(
        np.asarray(composition_fingerprints), np.asarray(reference_composition_fingerprints)
    )
    structure_recall = structure_distances.min(axis=0)
    structure_precision = structure_distances.min(axis=1)
    composition_recall = composition_distances.min(axis=0)
    composition_precision = composition_distances.min(axis=1)

    recall_matches = np.logical_and(
        structure_recall <= struc_cutoff, composition_recall <= comp_cutoff
    )
    precision_matches = np.logical_and(
        structure_precision <= struc_cutoff, composition_precision <= comp_cutoff
    )
    metrics = {
        "cov_recall": np.mean(recall_matches),
        "cov_precision": np.sum(precision_matches) / num_gen_crystals,
        "amsd_recall": np.mean(structure_recall),
        "amsd_precision": np.mean(structure_precision),
        "amcd_recall": np.mean(composition_recall),
        "amcd_precision": np.mean(composition_precision),
    }
    distances = {
        "struc_recall_dist": structure_recall.tolist(),
        "struc_precision_dist": structure_precision.tolist(),
        "comp_recall_dist": composition_recall.tolist(),
        "comp_precision_dist": composition_precision.tolist(),
    }
    return metrics, distances


def s1_validity(
    rows: Sequence[Mapping[str, Any]], *, expected_count: int
) -> dict[str, Any]:
    """Reproduce the frozen benchmark's per-axis S1 validity summary."""

    from pymatgen.core import Structure

    structural_valid = compositional_valid = available = 0
    for row in rows:
        try:
            payload = row.get("s1_structure")
            if not isinstance(payload, Mapping):
                continue
            structure = Structure.from_dict(dict(payload))
            available += 1
            structural_valid += bool(structure_validity(structure, cutoff=0.5))
            atomic_numbers = [int(site.specie.Z) for site in structure]
            unique = sorted(set(atomic_numbers))
            counts = [atomic_numbers.count(value) for value in unique]
            compositional_valid += bool(smact_validity(unique, counts))
        except Exception:
            continue
    return {
        "stage": "S1_diffusion_output",
        "N_gen": expected_count,
        "s1_structure_available": available,
        "structural_valid_count": structural_valid,
        "structural_valid_rate": structural_valid / expected_count,
        "compositional_valid_count": compositional_valid,
        "compositional_valid_rate": compositional_valid / expected_count,
        "structure_distance_cutoff_A": 0.5,
    }
