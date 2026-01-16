from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from .gaussian import GaussianBlockProposal

Array = np.ndarray

class AdaptiveGaussianBlockProposal(GaussianBlockProposal):
    """Gaussian block proposal with warm-up covariance adaptation.

    Call `observe` during warm-up. Freeze it before collecting production samples.
    """
    def __init__(self, idx: Sequence[int], init_cov: Array, scale: float = 1.0, ridge: float = 1e-6, min_samples: int = 20, name: str | None = None):
        super().__init__(idx=idx, cov=init_cov, scale=scale, name=name or "adaptive_gaussian_block")
        self.ridge = float(ridge)
        self.min_samples = int(min_samples)
        self._samples: list[Array] = []
        self.frozen = False

    def observe(self, x: Array) -> None:
        if self.frozen:
            return
        self._samples.append(np.asarray(x, dtype=float)[self.idx].copy())
        if len(self._samples) >= self.min_samples:
            arr = np.vstack(self._samples)
            cov = np.cov(arr, rowvar=False)
            if cov.ndim == 0:
                cov = np.asarray([[float(cov)]])
            self.cov = cov + self.ridge * np.eye(self.idx.size)

    def freeze(self) -> None:
        self.frozen = True
