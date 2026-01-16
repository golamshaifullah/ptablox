from __future__ import annotations
from collections.abc import Sequence
import numpy as np

Array = np.ndarray

class GaussianBlockProposal:
    """Symmetric Gaussian random-walk proposal for a block of indices."""
    symmetric = True

    def __init__(self, idx: Sequence[int], cov: Array, scale: float = 1.0, name: str | None = None):
        self.idx = np.asarray(idx, dtype=int)
        self.cov = np.asarray(cov, dtype=float)
        self.scale = float(scale)
        self.name = name or "gaussian_block"
        if self.cov.shape != (self.idx.size, self.idx.size):
            raise ValueError("cov shape does not match proposal block")

    def draw(self, x: Array, rng: np.random.Generator) -> Array:
        y = np.asarray(x, dtype=float).copy()
        step = rng.multivariate_normal(np.zeros(self.idx.size), self.scale**2 * self.cov)
        y[self.idx] += step
        return y
