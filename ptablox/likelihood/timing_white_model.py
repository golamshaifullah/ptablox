from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ptablox.backends.libstempo_backend import LibstempoBackend
from .white import WhiteLikelihood

Array = np.ndarray

@dataclass
class TimingWhiteModel:
    """Exact nonlinear timing residual likelihood plus linearized fast likelihood."""
    backend: LibstempoBackend
    timing_params: list[str]
    white: WhiteLikelihood
    jacobian: Array

    @classmethod
    def from_backend(cls, backend: LibstempoBackend, timing_params: list[str], eps: float = 1e-3, efac: float = 1.0, equad: float = 0.0):
        white = WhiteLikelihood(backend.base_residuals(), backend.toaerrs(), efac=efac, equad=equad)
        J = backend.finite_difference_jacobian(timing_params, eps=eps)
        return cls(backend=backend, timing_params=timing_params, white=white, jacobian=J)

    def exact_loglike(self, z: Array) -> float:
        r = self.backend.residuals_at_scaled(self.timing_params, z, reset=True)
        return self.white.loglike(r)

    def fast_loglike(self, z: Array) -> float:
        # residual(z) ≈ residual(0) + J z
        r = self.backend.base_residuals() + self.jacobian @ np.asarray(z, dtype=float)
        return self.white.loglike(r)

    def inv_noise_diag(self) -> Array:
        return self.white.invdiag()
