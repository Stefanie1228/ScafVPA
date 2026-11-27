"""Minimal frozen feature standardization used by COV evaluation only."""

from __future__ import annotations

import numpy as np


class FrozenStandardScaler:
    """Numerically identical ``StandardScaler.transform`` for fixed statistics."""

    def __init__(self, *, means: np.ndarray, stds: np.ndarray, replace_nan_token: float) -> None:
        self.means = means
        self.stds = stds
        self.replace_nan_token = replace_nan_token

    def transform(self, values: object) -> np.ndarray:
        array = np.array(values).astype(float)
        transformed_with_nan = (array - self.means) / self.stds
        return np.where(np.isnan(transformed_with_nan), self.replace_nan_token, transformed_with_nan)

