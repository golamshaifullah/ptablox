from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.linalg as sl

Array = np.ndarray


@dataclass
class WoodburyGPLikelihood:
    """Gaussian residual likelihood with diagonal white noise plus low-rank GP.

    C = N + F Phi F^T, with N and Phi diagonal.  The implementation exposes a
    C^{-1} operator and log determinant, which are the objects needed by the
    timing-manifold likelihood and metric proposal.
    """

    ndiag: Array
    F: Array | None = None
    phi_diag: Array | None = None

    def __post_init__(self):
        self.ndiag = np.asarray(self.ndiag, dtype=float).reshape(-1)
        if np.any(~np.isfinite(self.ndiag)) or np.any(self.ndiag <= 0):
            raise ValueError("ndiag must be finite and strictly positive")
        if self.F is None:
            self.F = np.empty((self.ndiag.size, 0), dtype=float)
        else:
            self.F = np.asarray(self.F, dtype=float)
        if self.F.ndim != 2 or self.F.shape[0] != self.ndiag.size:
            raise ValueError("F must have shape (nobs, ncoeff)")
        if self.phi_diag is None:
            self.phi_diag = np.empty(0, dtype=float)
        else:
            self.phi_diag = np.asarray(self.phi_diag, dtype=float).reshape(-1)
        if self.phi_diag.size != self.F.shape[1]:
            raise ValueError("phi_diag length must match F columns")
        if np.any(self.phi_diag <= 0) or np.any(~np.isfinite(self.phi_diag)):
            raise ValueError("phi_diag entries must be finite and strictly positive")
        self._refresh()

    @classmethod
    def diagonal(cls, ndiag: Array) -> "WoodburyGPLikelihood":
        return cls(ndiag=np.asarray(ndiag, dtype=float), F=None, phi_diag=None)

    def _refresh(self) -> None:
        self.nobs = int(self.ndiag.size)
        self.ncoeff = int(self.F.shape[1])
        self.Ninv = 1.0 / self.ndiag
        self.logdetN = float(np.sum(np.log(self.ndiag)))
        if self.ncoeff == 0:
            self._cho = None
            self._B = None
            self.logdetC = self.logdetN
            return
        FN = self.F * self.Ninv[:, None]
        A = np.diag(1.0 / self.phi_diag) + self.F.T @ FN
        self._cho = sl.cho_factor(A, lower=True, check_finite=False)
        self._B = FN
        logdetA = 2.0 * float(np.sum(np.log(np.diag(self._cho[0]))))
        self.logdetC = self.logdetN + float(np.sum(np.log(self.phi_diag))) + logdetA

    def cinv_dot(self, y: Array) -> Array:
        y = np.asarray(y, dtype=float)
        if y.shape[0] != self.nobs:
            raise ValueError(f"expected leading dimension {self.nobs}, got {y.shape[0]}")
        yN = self.Ninv[:, None] * y if y.ndim == 2 else self.Ninv * y
        if self.ncoeff == 0:
            return yN
        rhs = self.F.T @ yN
        sol = sl.cho_solve(self._cho, rhs, check_finite=False)
        corr = self._B @ sol
        return yN - corr

    def quad(self, r: Array) -> float:
        r = np.asarray(r, dtype=float).reshape(-1)
        return float(r @ self.cinv_dot(r))

    def loglike(self, r: Array) -> float:
        r = np.asarray(r, dtype=float).reshape(-1)
        if r.size != self.nobs:
            return -np.inf
        return float(-0.5 * (self.quad(r) + self.logdetC + self.nobs * np.log(2.0 * np.pi)))

    def timing_metric(self, J: Array) -> Array:
        J = np.asarray(J, dtype=float)
        return J.T @ self.cinv_dot(J)

    def timing_gradient(self, r: Array, J: Array) -> Array:
        # Gradient of logL wrt local z for residual r + J dz at dz=0.
        return -np.asarray(J, dtype=float).T @ self.cinv_dot(np.asarray(r, dtype=float).reshape(-1))

    def profile_linear(self, r: Array, M: Array, *, ridge: float = 0.0) -> tuple[Array, float, Array]:
        """Profile over local linear timing offsets eta in r + M eta.

        Returns eta_hat, profiled log likelihood, and the normal matrix.  No
        Tempo2 fit is involved; this is the GLS solve corresponding to a local
        timing fit under the current noise covariance.
        """
        r = np.asarray(r, dtype=float).reshape(-1)
        M = np.asarray(M, dtype=float)
        G = self.timing_metric(M)
        if ridge > 0.0:
            G = G + float(ridge) * np.eye(G.shape[0])
        b = M.T @ self.cinv_dot(r)
        eta = -sl.solve(G, b, assume_a="pos", check_finite=False)
        rp = r + M @ eta
        return eta, self.loglike(rp), G

    def dense_covariance(self) -> Array:
        C = np.diag(self.ndiag)
        if self.ncoeff:
            C = C + self.F @ np.diag(self.phi_diag) @ self.F.T
        return C
