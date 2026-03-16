from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import scipy.linalg as sl

from .woodbury import WoodburyGPLikelihood

Array = np.ndarray


@dataclass
class TimingManifoldLikelihood:
    """Likelihood adapted to nonlinear timing parameters.

    The engine supplies exact residuals r(z).  Around an anchor z_a we cache
    r_a and J_a = dr/dz.  The local likelihood uses

        r(z) ≈ r_a + J_a (z - z_a)

    for cheap delayed-acceptance screening and for constructing the timing
    metric H = J^T C^{-1} J.  The exact likelihood still recomputes residuals,
    but never calls a Tempo2 fit.
    """

    engine: Any
    noise: WoodburyGPLikelihood
    anchor_z: Array | None = None
    jac_eps: float = 1.0e-4
    refresh_count: int = 0
    exact_calls: int = 0
    local_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        ndim = len(getattr(self.engine, "timing_params", []))
        if ndim <= 0:
            raise ValueError("engine must expose at least one timing parameter")
        if self.anchor_z is None:
            self.anchor_z = np.zeros(ndim, dtype=float)
        else:
            self.anchor_z = np.asarray(self.anchor_z, dtype=float).reshape(-1)
        self.refresh_anchor(self.anchor_z)

    @property
    def timing_params(self) -> list[str]:
        return list(self.engine.timing_params)

    @property
    def ndim(self) -> int:
        return int(self.anchor_z.size)

    def refresh_anchor(self, z: Array | None = None, *, recompute_jacobian: bool = True) -> None:
        if z is not None:
            self.anchor_z = np.asarray(z, dtype=float).reshape(-1).copy()
        self.r_anchor = self.engine.residual_at(self.anchor_z)
        if recompute_jacobian or not hasattr(self, "J_anchor"):
            self.J_anchor = self.engine.jacobian(self.anchor_z, eps=self.jac_eps)
        self.metric_anchor = self.noise.timing_metric(self.J_anchor)
        self.gradient_anchor = self.noise.timing_gradient(self.r_anchor, self.J_anchor)
        self.refresh_count += 1

    def exact_residuals(self, z: Array) -> Array:
        return self.engine.residual_at(np.asarray(z, dtype=float).reshape(-1))

    def local_residuals(self, z: Array) -> Array:
        z = np.asarray(z, dtype=float).reshape(-1)
        dz = z - self.anchor_z
        return self.r_anchor + self.J_anchor @ dz

    def exact_loglike(self, z: Array) -> float:
        self.exact_calls += 1
        return self.noise.loglike(self.exact_residuals(z))

    def local_loglike(self, z: Array) -> float:
        self.local_calls += 1
        return self.noise.loglike(self.local_residuals(z))

    def local_taylor_loglike(self, dz: Array) -> float:
        dz = np.asarray(dz, dtype=float).reshape(-1)
        ll0 = self.noise.loglike(self.r_anchor)
        return float(ll0 + self.gradient_anchor @ dz - 0.5 * dz @ self.metric_anchor @ dz)

    def proposal_covariance(self, *, scale: float = 1.0, jitter: float = 1.0e-12, max_condition: float = 1.0e12) -> Array:
        H = np.asarray(self.metric_anchor, dtype=float)
        H = H + float(jitter) * np.eye(H.shape[0])
        cond = np.linalg.cond(H)
        if not np.isfinite(cond) or cond > max_condition:
            H = H + max(jitter, np.trace(H) / max(1, H.shape[0]) * 1e-8) * np.eye(H.shape[0])
        return float(scale) ** 2 * sl.inv(H, check_finite=False)

    def profile_local_offsets(self, z: Array | None = None, M: Array | None = None, *, ridge: float = 0.0) -> dict[str, Any]:
        r = self.local_residuals(self.anchor_z if z is None else z)
        M = self.J_anchor if M is None else np.asarray(M, dtype=float)
        eta, loglike, G = self.noise.profile_linear(r, M, ridge=ridge)
        return {"eta_hat": eta, "loglike_profiled": float(loglike), "normal_matrix": G}

    def trust_region_error(self, z: Array) -> dict[str, float]:
        """Compare local and exact residual/likelihood at z for DA diagnostics."""
        z = np.asarray(z, dtype=float).reshape(-1)
        rex = self.exact_residuals(z)
        rloc = self.local_residuals(z)
        diff = rex - rloc
        return {
            "max_abs_residual_error": float(np.max(np.abs(diff))),
            "rms_residual_error": float(np.sqrt(np.mean(diff * diff))),
            "exact_loglike": float(self.noise.loglike(rex)),
            "local_loglike": float(self.noise.loglike(rloc)),
            "abs_loglike_error": float(abs(self.noise.loglike(rex) - self.noise.loglike(rloc))),
        }

    def report(self) -> dict[str, Any]:
        fit_count = getattr(self.engine, "fit_count", None)
        return {
            "backend": "timing_manifold",
            "timing_params": self.timing_params,
            "ndim": self.ndim,
            "nobs": int(self.r_anchor.size),
            "refresh_count": int(self.refresh_count),
            "exact_calls": int(self.exact_calls),
            "local_calls": int(self.local_calls),
            "engine_fit_count": None if fit_count is None else int(fit_count),
            "metric_condition": float(np.linalg.cond(self.metric_anchor)),
            "metadata": dict(self.metadata),
        }
