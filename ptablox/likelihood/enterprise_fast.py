from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable, Sequence
import numpy as np

Array = np.ndarray

@dataclass
class QuadraticBlockFastLogLike:
    """Local quadratic surrogate for one block of an exact log-likelihood.

    This is deliberately conservative and model-agnostic: it uses a small number
    of exact likelihood evaluations at an anchor point, then evaluates a cheap
    diagonal quadratic approximation for proposals that only move `idx`.

    It is suitable as a delayed-acceptance stage-1 screen. The stage-2 exact
    likelihood must still be used to preserve the target posterior.
    """
    x_ref: Array
    idx: Array
    f0: float
    grad: Array
    hdiag: Array

    @classmethod
    def from_exact(
        cls,
        loglike_exact: Callable[[Array], float],
        x_ref: Array,
        idx: Sequence[int],
        *,
        step: float | Sequence[float] = 1.0e-3,
        max_abs_curvature: float | None = 1.0e12,
    ) -> "QuadraticBlockFastLogLike":
        x_ref = np.asarray(x_ref, dtype=float).copy()
        idx = np.asarray(idx, dtype=int)
        step_arr = np.broadcast_to(np.asarray(step, dtype=float), (idx.size,)).copy()
        if np.any(step_arr <= 0):
            raise ValueError("finite-difference step must be positive")
        f0 = float(loglike_exact(x_ref))
        grad = np.empty(idx.size, dtype=float)
        hdiag = np.empty(idx.size, dtype=float)
        for j, i in enumerate(idx):
            xp = x_ref.copy(); xm = x_ref.copy()
            xp[i] += step_arr[j]
            xm[i] -= step_arr[j]
            fp = float(loglike_exact(xp))
            fm = float(loglike_exact(xm))
            h = step_arr[j]
            grad[j] = (fp - fm) / (2.0 * h)
            hdiag[j] = (fp - 2.0 * f0 + fm) / (h * h)
        if max_abs_curvature is not None:
            lim = float(max_abs_curvature)
            hdiag = np.clip(hdiag, -lim, lim)
        return cls(x_ref=x_ref, idx=idx, f0=f0, grad=grad, hdiag=hdiag)

    def __call__(self, x: Array) -> float:
        x = np.asarray(x, dtype=float)
        d = x[self.idx] - self.x_ref[self.idx]
        return float(self.f0 + np.dot(self.grad, d) + 0.5 * np.dot(self.hdiag, d * d))

    def report(self) -> dict[str, object]:
        return {
            "idx": self.idx.tolist(),
            "f0": float(self.f0),
            "grad": self.grad.tolist(),
            "hdiag": self.hdiag.tolist(),
        }
