from __future__ import annotations
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import numpy as np

Array = np.ndarray

@dataclass(frozen=True)
class TimingParameter:
    """Reference value and par-file uncertainty for a timing parameter."""
    name: str
    value: float
    error: float

class LibstempoBackend:
    """Mutable libstempo backend for nonlinear timing proposals.

    Coordinates are dimensionless by default:

        z_i = (lambda_i - lambda_i0) / sigma_i

    where lambda_i0 and sigma_i come from the par file. This mirrors the
    scaling convention used by enterprise_extensions timing proposals.
    """

    def __init__(self, parfile: str | Path, timfile: str | Path, maxobs: int | None = None):
        import libstempo as T
        parfile = str(Path(parfile))
        timfile = str(Path(timfile))
        kwargs = {}
        if maxobs is not None:
            kwargs["maxobs"] = int(maxobs)
        self.t2pulsar = T.tempopulsar(parfile=parfile, timfile=timfile, **kwargs)
        self.name = str(self.t2pulsar.name)
        self.parfile = parfile
        self.timfile = timfile
        self._toas_days_unsorted = np.asarray(self.t2pulsar.toas(), dtype=float)
        self._isort = np.argsort(self._toas_days_unsorted, kind="mergesort")
        self._base_values = {str(p): float(self.t2pulsar[str(p)].val) for p in self.t2pulsar.pars()}
        self._base_errors = {str(p): float(self.t2pulsar[str(p)].err) for p in self.t2pulsar.pars()}
        self._base_residuals = self.residuals()

    def available_fit_parameters(self) -> list[str]:
        return [str(p) for p in self.t2pulsar.pars()]

    def timing_parameters(self, names: list[str]) -> list[TimingParameter]:
        out: list[TimingParameter] = []
        for name in names:
            if name not in self._base_values:
                raise KeyError(f"Timing parameter {name!r} is not a fit parameter in {self.name}")
            err = self._base_errors[name]
            if not np.isfinite(err) or err == 0.0:
                raise ValueError(f"Timing parameter {name!r} has unusable par-file uncertainty {err}")
            out.append(TimingParameter(name=name, value=self._base_values[name], error=err))
        return out

    def current_values(self, names: list[str]) -> dict[str, float]:
        return {name: float(self.t2pulsar[name].val) for name in names}

    def reset(self, names: list[str] | None = None) -> None:
        if names is None:
            names = list(self._base_values)
        vals = OrderedDict((name, self._base_values[name]) for name in names if name in self._base_values)
        if vals:
            self.t2pulsar.vals(vals)

    @contextmanager
    def scaled_context(self, names: list[str], z: Array):
        self.set_scaled(names, z)
        try:
            yield self
        finally:
            self.reset(names)

    def set_scaled(self, names: list[str], z: Array) -> None:
        pars = self.timing_parameters(names)
        z = np.atleast_1d(np.asarray(z, dtype=float))
        if z.size != len(pars):
            raise ValueError(f"Expected {len(pars)} scaled values, got {z.size}")
        vals = OrderedDict((p.name, p.value + float(zi) * p.error) for p, zi in zip(pars, z))
        self.t2pulsar.vals(vals)

    def residuals(self) -> Array:
        return np.asarray(self.t2pulsar.residuals(), dtype=float)[self._isort].copy()

    def base_residuals(self) -> Array:
        return self._base_residuals.copy()

    def toaerrs(self) -> Array:
        # libstempo returns microseconds.
        return np.asarray(self.t2pulsar.toaerrs, dtype=float)[self._isort] * 1.0e-6

    def toas_seconds(self) -> Array:
        return np.asarray(self.t2pulsar.toas(), dtype=float)[self._isort] * 86400.0

    def designmatrix(self) -> Array:
        return np.asarray(self.t2pulsar.designmatrix(), dtype=float)[self._isort, :]

    def residuals_at_scaled(self, names: list[str], z: Array, reset: bool = True) -> Array:
        self.set_scaled(names, z)
        r = self.residuals()
        if reset:
            self.reset(names)
        return r

    def delay_at_scaled(self, names: list[str], z: Array) -> Array:
        return self._base_residuals - self.residuals_at_scaled(names, z, reset=True)

    def finite_difference_jacobian(self, names: list[str], eps: float = 1.0e-3) -> Array:
        """Central finite-difference derivative of residuals wrt scaled z."""
        n = len(names)
        z0 = np.zeros(n)
        J = np.empty((self._base_residuals.size, n), dtype=float)
        for i in range(n):
            zp = z0.copy(); zm = z0.copy()
            zp[i] = eps; zm[i] = -eps
            rp = self.residuals_at_scaled(names, zp, reset=True)
            rm = self.residuals_at_scaled(names, zm, reset=True)
            J[:, i] = (rp - rm) / (2.0 * eps)
        self.reset(names)
        return J
