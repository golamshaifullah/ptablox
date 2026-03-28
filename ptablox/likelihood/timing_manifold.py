from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import scipy.linalg as sl

from .woodbury import WoodburyGPLikelihood

Array = np.ndarray


def _symmetrize(A: Array) -> Array:
    A = np.asarray(A, dtype=float)
    return 0.5 * (A + A.T)


def metric_spectrum(H: Array, *, rtol: float = 1.0e-12, max_condition: float = 1.0e12, jitter: float = 1.0e-24) -> dict[str, Any]:
    """Return robust rank/conditioning diagnostics for a timing metric.

    The raw timing metric H = J^T C^{-1} J can be singular when timing
    columns are linearly dependent under the current noise metric or when raw
    finite-difference steps are badly scaled.  The sampler should not invert
    H directly; it should use the regularized eigen spectrum reported here.
    """
    Hs = _symmetrize(H)
    if Hs.size == 0:
        return {
            "rank": 0,
            "dimension": 0,
            "rank_rtol": float(rtol),
            "eigenvalues": [],
            "singular_values": [],
            "condition_raw": float("inf"),
            "condition_regularized": float("inf"),
            "regularization_floor": float(jitter),
            "is_rank_deficient": True,
        }
    evals = np.linalg.eigvalsh(Hs)
    evals = np.asarray(evals, dtype=float)
    # H should be PSD.  Small negative values can appear from numerical noise.
    abs_evals = np.abs(evals)
    max_eval = float(np.max(abs_evals)) if abs_evals.size else 0.0
    tol = float(rtol) * max(max_eval, 1.0)
    rank = int(np.sum(abs_evals > tol))
    positive = evals[evals > tol]
    if positive.size == evals.size and positive.size > 0:
        cond_raw = float(np.max(positive) / np.min(positive))
    else:
        cond_raw = float("inf")
    floor_from_condition = max_eval / float(max_condition) if max_eval > 0 and np.isfinite(max_eval) else 0.0
    floor = max(float(jitter), floor_from_condition, tol)
    clipped = np.maximum(evals, floor)
    cond_reg = float(np.max(clipped) / np.min(clipped)) if clipped.size else float("inf")
    return {
        "rank": rank,
        "dimension": int(evals.size),
        "rank_rtol": float(rtol),
        "eigenvalues": [float(x) for x in evals],
        "singular_values": [float(x) for x in np.sort(abs_evals)[::-1]],
        "condition_raw": cond_raw,
        "condition_regularized": cond_reg,
        "regularization_floor": float(floor),
        "is_rank_deficient": bool(rank < int(evals.size)),
    }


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
    jac_eps: Any = None
    rank_rtol: float = 1.0e-12
    max_condition: float = 1.0e12
    metric_jitter: float = 1.0e-24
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
        self.metric_spectrum_anchor = metric_spectrum(self.metric_anchor, rtol=self.rank_rtol, max_condition=self.max_condition, jitter=self.metric_jitter)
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

    def proposal_covariance(self, *, scale: float = 1.0, jitter: float | None = None, max_condition: float | None = None) -> Array:
        """Regularized inverse timing metric covariance.

        This never directly inverts a singular H.  It diagonalizes the
        symmetrized metric and clips eigenvalues to a floor set by jitter,
        rank tolerance, and maximum condition number.  The returned covariance
        is therefore finite even for rank-deficient timing metrics, and the
        rank deficiency is exposed in report() rather than hidden.
        """
        H = _symmetrize(np.asarray(self.metric_anchor, dtype=float))
        jitter = self.metric_jitter if jitter is None else float(jitter)
        max_condition = self.max_condition if max_condition is None else float(max_condition)
        spec = metric_spectrum(H, rtol=self.rank_rtol, max_condition=max_condition, jitter=jitter)
        evals, evecs = np.linalg.eigh(H)
        floor = float(spec["regularization_floor"])
        clipped = np.maximum(evals, floor)
        invH = (evecs * (1.0 / clipped)) @ evecs.T
        cov = float(scale) ** 2 * _symmetrize(invH)
        return cov

    def metric_report(self) -> dict[str, Any]:
        return dict(self.metric_spectrum_anchor)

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


    def calibrate_trust_region(
        self,
        *,
        steps: list[float] | tuple[float, ...] | np.ndarray | None = None,
        max_local_loglike_error: float = 1.0,
        direction: Array | None = None,
    ) -> dict[str, Any]:
        """Calibrate the local-linear trust region for timing moves.

        The timing-manifold likelihood is only meant to be used locally.  This
        routine compares local and exact no-fit residual likelihoods at a
        deterministic ladder of scaled displacements and returns the largest
        accepted step with |logL_exact - logL_local| below the supplied
        threshold.  It does not call fit(); it only calls exact residual
        evaluation through the residual engine.
        """
        if steps is None:
            steps = [1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 5.0e-2]
        steps_arr = np.asarray(list(steps), dtype=float).reshape(-1)
        if steps_arr.size == 0:
            raise ValueError("trust-region step ladder may not be empty")
        if np.any(~np.isfinite(steps_arr)) or np.any(steps_arr <= 0.0):
            raise ValueError("trust-region steps must be finite and positive")
        steps_arr = np.unique(np.sort(steps_arr))
        if direction is None:
            direction_vec = np.ones(self.ndim, dtype=float)
        else:
            direction_vec = np.asarray(direction, dtype=float).reshape(-1)
            if direction_vec.size != self.ndim:
                raise ValueError(f"expected direction of length {self.ndim}, got {direction_vec.size}")
            if np.any(~np.isfinite(direction_vec)) or not np.any(direction_vec != 0.0):
                raise ValueError("trust-region direction must be finite and nonzero")
        table: list[dict[str, Any]] = []
        accepted_steps: list[float] = []
        maxerr = float(max_local_loglike_error)
        for step in steps_arr:
            z = self.anchor_z + float(step) * direction_vec
            terr = self.trust_region_error(z)
            accepted = bool(np.isfinite(terr["abs_loglike_error"]) and terr["abs_loglike_error"] <= maxerr)
            row = {
                "step": float(step),
                "accepted": accepted,
                **terr,
            }
            table.append(row)
            if accepted:
                accepted_steps.append(float(step))
        best = max(accepted_steps) if accepted_steps else None
        recommended = None if best is None else 0.3 * float(best)
        return {
            "accepted": bool(best is not None),
            "max_step": None if best is None else float(best),
            "recommended_proposal_scale": None if recommended is None else float(recommended),
            "max_local_loglike_error": maxerr,
            "direction": [float(x) for x in direction_vec],
            "n_steps": int(steps_arr.size),
            "exact_calls_used": int(steps_arr.size),
            "table": table,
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
            "metric_condition": float(self.metric_spectrum_anchor["condition_raw"]),
            "metric_condition_raw": float(self.metric_spectrum_anchor["condition_raw"]),
            "metric_condition_regularized": float(self.metric_spectrum_anchor["condition_regularized"]),
            "metric_rank": int(self.metric_spectrum_anchor["rank"]),
            "metric_dimension": int(self.metric_spectrum_anchor["dimension"]),
            "metric_rank_deficient": bool(self.metric_spectrum_anchor["is_rank_deficient"]),
            "metric_singular_values": list(self.metric_spectrum_anchor["singular_values"]),
            "metric_eigenvalues": list(self.metric_spectrum_anchor["eigenvalues"]),
            "metric_regularization_floor": float(self.metric_spectrum_anchor["regularization_floor"]),
            "jacobian_diagnostics": self.engine.jacobian_diagnostics() if hasattr(self.engine, "jacobian_diagnostics") else None,
            "metadata": dict(self.metadata),
        }
