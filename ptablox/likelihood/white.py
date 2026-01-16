from __future__ import annotations
from dataclasses import dataclass
import numpy as np

Array = np.ndarray

@dataclass
class WhiteLikelihood:
    """Diagonal white-noise Gaussian likelihood."""
    residuals: Array
    toaerrs: Array
    efac: float = 1.0
    equad: float = 0.0

    def ndiag(self) -> Array:
        return self.efac**2 * self.toaerrs**2 + self.equad**2

    def invdiag(self) -> Array:
        return 1.0 / self.ndiag()

    def loglike(self, residuals: Array | None = None) -> float:
        r = self.residuals if residuals is None else np.asarray(residuals, dtype=float)
        n = self.ndiag()
        if np.any(n <= 0) or r.shape != n.shape:
            return -np.inf
        return float(-0.5 * (np.sum(r * r / n) + np.sum(np.log(n)) + r.size * np.log(2.0 * np.pi)))
