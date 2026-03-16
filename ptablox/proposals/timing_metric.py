from __future__ import annotations
from dataclasses import dataclass
import numpy as np

Array = np.ndarray


@dataclass
class TimingMetricProposal:
    """Gaussian proposal in the local timing metric H = J^T C^{-1} J."""
    idx: Array
    likelihood: any
    scale: float = 1.0
    jitter: float = 1.0e-12

    def __post_init__(self):
        self.idx = np.asarray(self.idx, dtype=int)
        self.cov = self.likelihood.proposal_covariance(scale=self.scale, jitter=self.jitter)

    def refresh(self) -> None:
        self.cov = self.likelihood.proposal_covariance(scale=self.scale, jitter=self.jitter)

    def propose(self, x: Array, rng: np.random.Generator) -> Array:
        x = np.asarray(x, dtype=float)
        y = x.copy()
        if self.idx.size == 0:
            return y
        step = rng.multivariate_normal(np.zeros(self.idx.size), self.cov)
        y[self.idx] += step
        return y
