from __future__ import annotations
from collections.abc import Sequence
import numpy as np
import scipy.linalg as sl

Array = np.ndarray

class DerivativeTimingProposal:
    """Gaussian timing proposal using local Fisher information.

    covariance ≈ (J^T N^-1 J + P^-1 + ridge I)^-1
    """
    symmetric = True

    def __init__(
        self,
        idx: Sequence[int],
        J: Array,
        inv_noise_diag: Array,
        prior_sigma: float | Array = 5.0,
        scale: float = 1.0,
        ridge: float = 1e-12,
        name: str | None = None,
    ):
        self.idx = np.asarray(idx, dtype=int)
        J = np.asarray(J, dtype=float)
        inv_noise_diag = np.asarray(inv_noise_diag, dtype=float)
        if J.shape[1] != self.idx.size:
            raise ValueError("J column count must match proposal block size")
        ps = np.broadcast_to(np.asarray(prior_sigma, dtype=float), (self.idx.size,))
        prior_prec = np.diag(1.0 / ps**2)
        fisher = J.T @ (inv_noise_diag[:, None] * J) + prior_prec + ridge * np.eye(self.idx.size)
        self.cov = sl.inv(fisher, check_finite=False)
        self.scale = float(scale)
        self.name = name or "derivative_timing"

    def draw(self, x: Array, rng: np.random.Generator) -> Array:
        y = np.asarray(x, dtype=float).copy()
        y[self.idx] += rng.multivariate_normal(np.zeros(self.idx.size), self.scale**2 * self.cov)
        return y
