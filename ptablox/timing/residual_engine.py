from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Any
import numpy as np

from ..libstempo_utils import libstempo_loader_report

from .registry import (
    default_timing_scale,
    default_timing_eps,
    timing_parameter_rule,
    rule_report,
    wrap_near_reference,
)

Array = np.ndarray


DEFAULT_TIMING_PARAMETER_SCALES: dict[str, float] = {
    # Backwards-compatible exact-name view used by older code/tests.
    name: default_timing_scale(name)
    for name in [
        "F0", "F1", "F2", "F3", "DM", "DM1", "DM2", "PX", "PMRA", "PMDEC",
        "PMELONG", "PMELAT", "ELONG", "ELAT", "RAJ", "DECJ", "A1", "PB",
        "T0", "TASC", "ECC", "E", "OM", "SINI", "M2", "KOM", "KIN",
    ]
}

DEFAULT_TIMING_PARAMETER_EPS: dict[str, float] = {
    # Backwards-compatible exact-name view used by older code/tests.
    name: default_timing_eps(name)
    for name in DEFAULT_TIMING_PARAMETER_SCALES
}

def _finite_positive(x: Any) -> bool:
    try:
        xf = float(x)
    except Exception:
        return False
    return bool(np.isfinite(xf) and xf > 0.0)


class ResidualEngine(Protocol):
    """Protocol for nonlinear timing residual engines.

    Coordinates passed to the likelihood are dimensionless scaled timing
    offsets z.  The engine returns residuals in seconds.  Implementations must
    not call a timing fit inside residual_at() or jacobian().
    """

    timing_params: list[str]

    def residual_at(self, z: Array) -> Array: ...
    def jacobian(self, z: Array | None = None, eps: float | dict[str, float] | Array | None = None) -> Array: ...
    def reference_residuals(self) -> Array: ...


@dataclass(frozen=True)
class TimingParameterScale:
    name: str
    value: float
    scale: float


class ArrayResidualEngine:
    """Deterministic residual engine for tests and algorithm development.

    residual(z) = r0 + J z + optional quadratic curvature.
    fit_count is deliberately always zero; tests use it to enforce that the
    manifold likelihood does not require fitting.
    """

    def __init__(self, r0: Array, J: Array, *, curvature: Array | None = None, timing_params: list[str] | None = None):
        self.r0 = np.asarray(r0, dtype=float).copy()
        self.J = np.asarray(J, dtype=float).copy()
        if self.J.ndim != 2 or self.J.shape[0] != self.r0.size:
            raise ValueError("J must have shape (nobs, ndim)")
        self.curvature = None if curvature is None else np.asarray(curvature, dtype=float).copy()
        if self.curvature is not None and self.curvature.shape != (self.r0.size, self.J.shape[1], self.J.shape[1]):
            raise ValueError("curvature must have shape (nobs, ndim, ndim)")
        self.timing_params = timing_params or [f"theta_{i}" for i in range(self.J.shape[1])]
        self.fit_count = 0
        self.residual_calls = 0
        self.jacobian_calls = 0
        self._last_jacobian_diagnostics: list[dict[str, Any]] = []

    def reference_residuals(self) -> Array:
        return self.r0.copy()

    def residual_at(self, z: Array) -> Array:
        self.residual_calls += 1
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.size != self.J.shape[1]:
            raise ValueError(f"expected {self.J.shape[1]} timing coordinates, got {z.size}")
        out = self.r0 + self.J @ z
        if self.curvature is not None:
            # 0.5 * z_i H_obs,ij z_j per observation.
            out = out + 0.5 * np.einsum("i,oij,j->o", z, self.curvature, z)
        return out.astype(float, copy=True)

    def jacobian(self, z: Array | None = None, eps: float | dict[str, float] | Array | None = None) -> Array:
        self.jacobian_calls += 1
        J = self.J.copy() if self.curvature is None or z is None else self.J + np.einsum("oij,j->oi", self.curvature, np.asarray(z, dtype=float).reshape(-1))
        self._last_jacobian_diagnostics = []
        for i, name in enumerate(self.timing_params):
            col = J[:, i]
            self._last_jacobian_diagnostics.append({
                "name": name,
                "eps": None,
                "scale": 1.0,
                "physical_step": None,
                "max_abs_delta_residual": None,
                "rms_delta_residual": None,
                "column_norm": float(np.linalg.norm(col)),
                "column_rms": float(np.sqrt(np.mean(col * col))),
                "column_max_abs": float(np.max(np.abs(col))),
            })
        return J

    def jacobian_diagnostics(self) -> list[dict[str, Any]]:
        return list(self._last_jacobian_diagnostics)

    def parameter_scale_report(self) -> list[dict[str, float | str]]:
        return [{"name": p, "reference_value": 0.0, "scale": 1.0, "source": "synthetic"} for p in self.timing_params]

    def calibrate_eps(
        self,
        z: Array | None = None,
        *,
        initial_eps: float | dict[str, float] | Array | None = None,
        min_rms_delta_residual: float = 1.0e-11,
        max_eps: float = 1.0,
        growth: float = 10.0,
        max_rounds: int = 8,
    ) -> tuple[dict[str, float], list[dict[str, Any]]]:
        eps_vec = np.full(len(self.timing_params), 1.0e-3) if initial_eps is None else (
            np.asarray([float(initial_eps.get(p, 1.0e-3)) for p in self.timing_params]) if isinstance(initial_eps, dict) else
            np.full(len(self.timing_params), float(initial_eps)) if np.ndim(initial_eps) == 0 else
            np.asarray(initial_eps, dtype=float).reshape(-1)
        )
        reports = []
        chosen = {}
        J = self.jacobian(z)
        for i, p in enumerate(self.timing_params):
            col = J[:, i]
            eps = float(eps_vec[i])
            reports.append({
                "name": p,
                "eps": eps,
                "scale": 1.0,
                "physical_step": None,
                "rms_delta_residual": float(2.0 * eps * np.sqrt(np.mean(col * col))),
                "max_abs_delta_residual": float(2.0 * eps * np.max(np.abs(col))),
                "column_norm": float(np.linalg.norm(col)),
                "column_rms": float(np.sqrt(np.mean(col * col))),
                "column_max_abs": float(np.max(np.abs(col))),
                "rounds": 1,
                "accepted": bool(np.any(col != 0.0)),
            })
            chosen[p] = eps
        return chosen, reports


class LibstempoResidualEngine:
    """libstempo-backed residual engine that never calls Tempo2 fit in the loop.

    Parameters are represented as scaled offsets

        z_i = (lambda_i - lambda_ref_i) / scale_i

    where scale_i defaults to parameter-specific fallbacks when par-file
    uncertainties are unavailable.  residual_at() mutates the t2pulsar values,
    reads residuals, and restores the reference values.  It does not call fit().
    """

    def __init__(self, parfile: str | Path, timfile: str | Path, timing_params: list[str], *, maxobs: int | None = None, scales: dict[str, float] | None = None, sort_toas: bool = True, dofit: bool = True):
        import libstempo as T

        self.parfile = str(Path(parfile))
        self.timfile = str(Path(timfile))
        kwargs = {"dofit": bool(dofit)}
        if maxobs is not None:
            kwargs["maxobs"] = int(maxobs)
        self._libstempo_load_kwargs = dict(kwargs)
        self._libstempo_dofit_requested = bool(dofit)
        self.t2pulsar = T.tempopulsar(parfile=self.parfile, timfile=self.timfile, **kwargs)
        self._libstempo_dofit_applied = bool(kwargs.get("dofit", False))
        self._libstempo_loader_report = libstempo_loader_report(
            parfile=self.parfile,
            timfile=self.timfile,
            call_kwargs=kwargs,
            t2pulsar=self.t2pulsar,
            loader_label="fast_libstempo_residual_engine",
        )
        self.name = str(getattr(self.t2pulsar, "name", ""))
        available = {str(p) for p in self.t2pulsar.pars()}
        missing = [p for p in timing_params if p not in available]
        if missing:
            raise KeyError(f"timing parameters not available in parfile: {missing}")
        self.timing_params = list(timing_params)
        toas = np.asarray(self.t2pulsar.toas(), dtype=float)
        self._order = np.argsort(toas, kind="mergesort") if sort_toas else np.arange(toas.size)
        self._ref_values = {p: float(self.t2pulsar[p].val) for p in self.timing_params}
        self._rules = {p: timing_parameter_rule(p) for p in self.timing_params}
        self._cyclic_periods: dict[str, float | None] = {p: self._resolve_cyclic_period(p) for p in self.timing_params}
        self._scales: dict[str, float] = {}
        scales = {} if scales is None else dict(scales)
        self._scale_sources: dict[str, str] = {}
        for p in self.timing_params:
            sc = scales.get(p, None)
            source = "override" if sc is not None else "registry_default"
            # v0.9.2: prefer registry timing-specific fallbacks over par-file
            # uncertainties, which can be zero/missing or too small for numerical
            # derivatives in libstempo.  Users can still override explicitly.
            if sc is None:
                sc = default_timing_scale(p)
            if sc is None or not np.isfinite(sc) or sc == 0.0:
                ref = abs(float(self.t2pulsar[p].val))
                sc = max(ref * 1.0e-12, 1.0e-30)
                source = "relative_fallback"
            self._scales[p] = float(abs(sc))
            self._scale_sources[p] = source
        self._r0 = self._residuals_current()
        self.fit_count = 0
        self.residual_calls = 0
        self.jacobian_calls = 0
        self._last_jacobian_diagnostics: list[dict[str, Any]] = []

    @property
    def parameter_scales(self) -> list[TimingParameterScale]:
        return [TimingParameterScale(p, self._ref_values[p], self._scales[p]) for p in self.timing_params]

    def parameter_scale_report(self) -> list[dict[str, float | str]]:
        return [
            rule_report(
                p,
                reference_value=float(self._ref_values[p]),
                scale=float(self._scales[p]),
                source=self._scale_sources.get(p, "unknown"),
                cyclic_period=self._cyclic_periods.get(p, None),
            )
            for p in self.timing_params
        ]

    def _resolve_cyclic_period(self, p: str) -> float | None:
        rule = timing_parameter_rule(p)
        if rule.topology == "cyclic_epoch":
            # T0/TASC live on orbital phase only when PB is known.  Tempo2 PB is
            # usually in days, matching T0/TASC MJD units.  If PB is absent, do
            # not invent a cycle.
            try:
                if "PB" in {str(x) for x in self.t2pulsar.pars()}:
                    pb = float(self.t2pulsar["PB"].val)
                    if np.isfinite(pb) and pb > 0:
                        return pb
            except Exception:
                return None
            return None
        return rule.period

    def _apply_topology(self, p: str, value: float) -> float:
        rule = self._rules[p]
        ref = self._ref_values[p]
        period = self._cyclic_periods.get(p, None)
        out = float(value)
        if rule.topology in {"cyclic_angle", "cyclic_epoch"} and period is not None:
            out = wrap_near_reference(out, ref, float(period))
        # Do not silently clip bounded parameters.  Raising here prevents the
        # sampler from accidentally evaluating impossible eccentricities, SINI,
        # negative periods, etc.  Proposal layers can reflect/transform later.
        if rule.lower is not None and out < float(rule.lower):
            raise ValueError(f"timing parameter {p}={out} violates lower bound {rule.lower}")
        if rule.upper is not None and out > float(rule.upper):
            raise ValueError(f"timing parameter {p}={out} violates upper bound {rule.upper}")
        return out

    def _residuals_current(self) -> Array:
        return np.asarray(self.t2pulsar.residuals(), dtype=float)[self._order].copy()

    def _reset(self) -> None:
        self.t2pulsar.vals({p: self._ref_values[p] for p in self.timing_params})

    def _set_scaled(self, z: Array) -> None:
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.size != len(self.timing_params):
            raise ValueError(f"expected {len(self.timing_params)} timing coordinates, got {z.size}")
        vals = {
            p: self._apply_topology(p, self._ref_values[p] + float(zi) * self._scales[p])
            for p, zi in zip(self.timing_params, z)
        }
        self.t2pulsar.vals(vals)

    def reference_residuals(self) -> Array:
        return self._r0.copy()

    def residual_at(self, z: Array) -> Array:
        self.residual_calls += 1
        self._set_scaled(z)
        try:
            return self._residuals_current()
        finally:
            self._reset()

    def _eps_vector(self, eps: float | dict[str, float] | Array | None = None) -> np.ndarray:
        if eps is None:
            vals = [default_timing_eps(p) for p in self.timing_params]
        elif isinstance(eps, dict):
            vals = [float(eps.get(p, default_timing_eps(p))) for p in self.timing_params]
        elif np.ndim(eps) == 0:
            vals = [float(eps)] * len(self.timing_params)
        else:
            vals = list(np.asarray(eps, dtype=float).reshape(-1))
            if len(vals) != len(self.timing_params):
                raise ValueError(f"expected {len(self.timing_params)} eps values, got {len(vals)}")
        out = np.asarray(vals, dtype=float)
        if np.any(~np.isfinite(out)) or np.any(out <= 0.0):
            raise ValueError("all finite-difference eps values must be finite and positive")
        return out

    def jacobian(self, z: Array | None = None, eps: float | dict[str, float] | Array | None = None) -> Array:
        self.jacobian_calls += 1
        z0 = np.zeros(len(self.timing_params), dtype=float) if z is None else np.asarray(z, dtype=float).reshape(-1)
        eps_vec = self._eps_vector(eps)
        J = np.empty((self._r0.size, len(self.timing_params)), dtype=float)
        diagnostics: list[dict[str, Any]] = []
        for i, p in enumerate(self.timing_params):
            epsi = float(eps_vec[i])
            zp = z0.copy(); zm = z0.copy()
            zp[i] += epsi; zm[i] -= epsi
            rp = self.residual_at(zp)
            rm = self.residual_at(zm)
            delta = rp - rm
            col = delta / (2.0 * epsi)
            J[:, i] = col
            diagnostics.append({
                "name": p,
                "eps": epsi,
                "scale": float(self._scales[p]),
                "category": self._rules[p].category,
                "topology": self._rules[p].topology,
                "cyclic_period": self._cyclic_periods.get(p, None),
                "physical_step": float(epsi * self._scales[p]),
                "max_abs_delta_residual": float(np.max(np.abs(delta))),
                "rms_delta_residual": float(np.sqrt(np.mean(delta * delta))),
                "column_norm": float(np.linalg.norm(col)),
                "column_rms": float(np.sqrt(np.mean(col * col))),
                "column_max_abs": float(np.max(np.abs(col))),
                "nonzero_column": bool(np.any(col != 0.0)),
            })
        self._reset()
        self._last_jacobian_diagnostics = diagnostics
        return J

    def jacobian_diagnostics(self) -> list[dict[str, Any]]:
        return list(self._last_jacobian_diagnostics)

    def calibrate_eps(
        self,
        z: Array | None = None,
        *,
        initial_eps: float | dict[str, float] | Array | None = None,
        min_rms_delta_residual: float = 1.0e-11,
        max_eps: float = 1.0,
        growth: float = 10.0,
        max_rounds: int = 8,
    ) -> tuple[dict[str, float], list[dict[str, Any]]]:
        """Choose finite-difference eps values that produce visible residual changes.

        The calibration is intentionally conservative: it increases each
        parameter's scaled finite-difference step until the central-difference
        residual response has RMS above ``min_rms_delta_residual`` or until
        ``max_eps`` is reached.  It never calls fit().
        """
        z0 = np.zeros(len(self.timing_params), dtype=float) if z is None else np.asarray(z, dtype=float).reshape(-1)
        eps_vec = self._eps_vector(initial_eps)
        reports: list[dict[str, Any]] = []
        chosen: dict[str, float] = {}
        for i, p in enumerate(self.timing_params):
            epsi = float(eps_vec[i])
            last_report: dict[str, Any] | None = None
            for k in range(max_rounds):
                zp = z0.copy(); zm = z0.copy()
                zp[i] += epsi; zm[i] -= epsi
                rp = self.residual_at(zp)
                rm = self.residual_at(zm)
                delta = rp - rm
                rms = float(np.sqrt(np.mean(delta * delta)))
                col = delta / (2.0 * epsi)
                last_report = {
                    "name": p,
                    "eps": epsi,
                    "scale": float(self._scales[p]),
                    "category": self._rules[p].category,
                    "topology": self._rules[p].topology,
                    "cyclic_period": self._cyclic_periods.get(p, None),
                    "physical_step": float(epsi * self._scales[p]),
                    "rms_delta_residual": rms,
                    "max_abs_delta_residual": float(np.max(np.abs(delta))),
                    "column_norm": float(np.linalg.norm(col)),
                    "column_rms": float(np.sqrt(np.mean(col * col))),
                    "column_max_abs": float(np.max(np.abs(col))),
                    "rounds": k + 1,
                    "accepted": bool(rms >= min_rms_delta_residual and np.any(col != 0.0)),
                }
                if last_report["accepted"] or epsi >= max_eps:
                    break
                epsi = min(float(max_eps), epsi * float(growth))
            chosen[p] = float(epsi)
            reports.append(last_report or {"name": p, "eps": epsi, "accepted": False})
        self._reset()
        return chosen, reports
