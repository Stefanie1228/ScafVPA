"""Numerical audits shared by the FlowLLM RFM refinement entry points."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


PERIODIC_COLLISION_ATOL = 1e-12


def periodic_collision_audit(
    records: Sequence[dict[str, Any]],
    *,
    atol: float = PERIODIC_COLLISION_ATOL,
) -> dict[str, Any]:
    """Report atom pairs occupying the same periodic fractional position."""

    sample_ids: list[int] = []
    pair_count = 0
    for record in records:
        sample_id = int(record["sample_id"])
        num_atoms = int(record["num_atoms"])
        frac = np.asarray(record["frac_coords"], dtype=np.float64)
        if frac.shape != (num_atoms, 3):
            raise RuntimeError(
                f"sample_id={sample_id}: invalid fractional-coordinate shape {frac.shape}"
            )
        if not np.isfinite(frac).all():
            raise RuntimeError(
                f"sample_id={sample_id}: input fractional coordinates are non-finite"
            )

        row_pairs = 0
        for left in range(num_atoms):
            delta = frac[left + 1 :] - frac[left]
            delta = np.remainder(delta + 0.5, 1.0) - 0.5
            row_pairs += int(np.count_nonzero(np.max(np.abs(delta), axis=1) <= atol))
        if row_pairs:
            sample_ids.append(sample_id)
            pair_count += row_pairs

    return {
        "row_count": len(sample_ids),
        "pair_count": pair_count,
        "sample_ids": sample_ids,
    }


def nonfinite_output_sample_ids(
    records: Sequence[dict[str, Any]],
    frac_coords: np.ndarray,
    lattices: np.ndarray,
) -> dict[str, list[int]]:
    """Map non-finite flattened RFM outputs back to input sample IDs."""

    frac = np.asarray(frac_coords)
    lattice = np.asarray(lattices)
    total_atoms = sum(int(record["num_atoms"]) for record in records)
    if frac.shape != (total_atoms, 3):
        raise RuntimeError(
            f"RFM fractional-coordinate shape={frac.shape}, expected {(total_atoms, 3)}"
        )
    if lattice.shape != (len(records), 3, 3):
        raise RuntimeError(
            f"RFM lattice shape={lattice.shape}, expected {(len(records), 3, 3)}"
        )

    frac_sample_ids: list[int] = []
    lattice_sample_ids: list[int] = []
    cursor = 0
    for index, record in enumerate(records):
        sample_id = int(record["sample_id"])
        num_atoms = int(record["num_atoms"])
        if not np.isfinite(frac[cursor : cursor + num_atoms]).all():
            frac_sample_ids.append(sample_id)
        if not np.isfinite(lattice[index]).all():
            lattice_sample_ids.append(sample_id)
        cursor += num_atoms

    return {
        "frac_sample_ids": frac_sample_ids,
        "lattice_sample_ids": lattice_sample_ids,
    }
