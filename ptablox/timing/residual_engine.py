from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
import numpy as np

Array = np.ndarray


DEFAULT_TIMING_PARAMETER_SCALES: dict[str, float] = {
    # Dimensionful fallback scales used only when a par-file uncertainty is
    # absent/unusable or when passed explicitly through CLI/config.  Internal
    # manifold coordinates are z_i = (theta_i - theta_ref_i)/scale_i.
    "F0": 1.0e-12,
    "F1": 1.0e-20,
    "F2": 1.0e-30,
    "F3": 1.0e-40,
    "DM": 1.0e-4,
    "DM1": 1.0e-6,
    "DM2": 1.0e-8,
    "PX": 1.0e-3,
    "PMRA": 1.0e-3,
    "PMDEC": 1.0e-3,
    "PMELONG": 1.0e-3,
    "PMELAT": 1.0e-3,
    "ELONG": 1.0e-6,
    "ELAT": 1.0e-6,
    "RAJ": 1.0e-9,
    "DECJ": 1.0e-9,
    "A1": 1.0e-6,
    "PB": 1.0e-9,
    "T0": 1.0e-6,
    "ECC": 1.0e-8,
    "OM": 1.0e-6,
}


class ResidualEngine(Protocol):
    """Protocol for nonlinear timing residual engines.

    Coordinates passed to the likelihood are dimensionless scaled timing
    offsets z.  The engine returns residuals in seconds.  Implementations must
    not call a timing fit inside residual_at() or jacobian().
    """

    timing_params: list[str]

    def residual_at(self, z: Array) -> Array: ...
    def jacobian(self, z: Array | None = None, eps: float = 1.0e-4) -> Array: ...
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

    def jacobian(self, z: Array | None = None, eps: float = 1.0e-4) -> Array:
        self.jacobian_calls += 1
        if self.curvature is None or z is None:
            return self.J.copy()
        z = np.asarray(z, dtype=float).reshape(-1)
        return self.J + np.einsum("oij,j->oi", self.curvature, z)


class LibstempoResidualEngine:
    """libstempo-backed residual engine that never calls Tempo2 fit in the loop.

    Parameters are represented as scaled offsets

        z_i = (lambda_i - lambda_ref_i) / scale_i

    where scale_i defaults to the par-file uncertainty.  residual_at() mutates
    the t2pulsar values, reads residuals, and restores the reference values.  It
    does not call fit().
    """

    def __init__(self, parfile: str | Path, timfile: str | Path, timing_params: list[str], *, maxobs: int | None = None, scales: dict[str, float] | None = None, sort_toas: bool = True):
        import libstempo as T

        self.parfile = str(Path(parfile))
        self.timfile = str(Path(timfile))
        kwargs = {}
        if maxobs is not None:
            kwargs["maxobs"] = int(maxobs)
        self.t2pulsar = T.tempopulsar(parfile=self.parfile, timfile=self.timfile, **kwargs)
        self.name = str(getattr(self.t2pulsar, "name", ""))
        available = {str(p) for p in self.t2pulsar.pars()}
        missing = [p for p in timing_params if p not in available]
        if missing:
            raise KeyError(f"timing parameters not available in parfile: {missing}")
        self.timing_params = list(timing_params)
        toas = np.asarray(self.t2pulsar.toas(), dtype=float)
        self._order = np.argsort(toas, kind="mergesort") if sort_toas else np.arange(toas.size)
        self._ref_values = {p: float(self.t2pulsar[p].val) for p in self.timing_params}
        self._scales = {}
        scales = {} if scales is None else dict(scales)
        self._scale_sources = {}
        for p in self.timing_params:
            sc = scales.get(p, None)
            source = "override" if sc is not None else "par_error"
            if sc is None:
                try:
                    sc = float(self.t2pulsar[p].err)
                except Exception:
                    sc = np.nan
            if not np.isfinite(sc) or sc == 0.0:
                sc = DEFAULT_TIMING_PARAMETER_SCALES.get(p, None)
                source = "default_fallback"
            if sc is None or not np.isfinite(sc) or sc == 0.0:
                # Last-resort relative fallback.  This is intentionally explicit
                # in parameter_scales so users can override it.
                ref = abs(float(self.t2pulsar[p].val))
                sc = max(ref * 1.0e-12, 1.0e-30)
                source = "relative_fallback"
            self._scales[p] = float(abs(sc))
            self._scale_sources[p] = source
        self._r0 = self._residuals_current()
        self.fit_count = 0
        self.residual_calls = 0
        self.jacobian_calls = 0

    @property
    def parameter_scales(self) -> list[TimingParameterScale]:
        return [TimingParameterScale(p, self._ref_values[p], self._scales[p]) for p in self.timing_params]

    def parameter_scale_report(self) -> list[dict[str, float | str]]:
        return [
            {
                "name": p,
                "reference_value": float(self._ref_values[p]),
                "scale": float(self._scales[p]),
                "source": self._scale_sources.get(p, "unknown"),
            }
            for p in self.timing_params
        ]

    def _residuals_current(self) -> Array:
        return np.asarray(self.t2pulsar.residuals(), dtype=float)[self._order].copy()

    def _reset(self) -> None:
        self.t2pulsar.vals({p: self._ref_values[p] for p in self.timing_params})

    def _set_scaled(self, z: Array) -> None:
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.size != len(self.timing_params):
            raise ValueError(f"expected {len(self.timing_params)} timing coordinates, got {z.size}")
        vals = {p: self._ref_values[p] + float(zi) * self._scales[p] for p, zi in zip(self.timing_params, z)}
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

    def jacobian(self, z: Array | None = None, eps: float = 1.0e-4) -> Array:
        self.jacobian_calls += 1
        z0 = np.zeros(len(self.timing_params), dtype=float) if z is None else np.asarray(z, dtype=float).reshape(-1)
        J = np.empty((self._r0.size, len(self.timing_params)), dtype=float)
        for i in range(len(self.timing_params)):
            zp = z0.copy(); zm = z0.copy()
            zp[i] += eps; zm[i] -= eps
            rp = self.residual_at(zp)
            rm = self.residual_at(zm)
            J[:, i] = (rp - rm) / (2.0 * eps)
        self._reset()
        return J
