from __future__ import annotations
import numpy as np

class SimpleEnterprisePulsar:
    """Minimal enterprise-compatible pulsar object built from libstempo.

    This class is only intended for controlled single-pulsar tests. For
    production analyses, compare against `enterprise.pulsar.Pulsar` whenever
    available in the target environment.
    """

    def __init__(self, t2pulsar, keep_t2: bool = True):
        self.name = str(t2pulsar.name)
        self.t2pulsar = t2pulsar if keep_t2 else None
        self._toas = np.asarray(t2pulsar.toas(), dtype=float) * 86400.0
        self._stoas = np.asarray(t2pulsar.stoas, dtype=float) * 86400.0
        self._residuals = np.asarray(t2pulsar.residuals(), dtype=float)
        self._toaerrs = np.asarray(t2pulsar.toaerrs, dtype=float) * 1.0e-6
        self._designmatrix = np.asarray(t2pulsar.designmatrix(), dtype=float)
        self._ssbfreqs = np.asarray(t2pulsar.ssbfreqs(), dtype=float) / 1.0e6
        self.fitpars = ["Offset"] + [str(p) for p in t2pulsar.pars()]
        self.tmparams_orig = {str(p): (float(t2pulsar[str(p)].val), float(t2pulsar[str(p)].err)) for p in t2pulsar.pars()}
        self._flags = {str(k): t2pulsar.flagvals(k) for k in t2pulsar.flags()}
        self._isort = np.argsort(self._toas, kind="mergesort")
        self._iisort = np.empty_like(self._isort)
        self._iisort[self._isort] = np.arange(self._isort.size)

    @property
    def toas(self):
        return self._toas[self._isort]

    @property
    def stoas(self):
        return self._stoas[self._isort]

    @property
    def residuals(self):
        return self._residuals[self._isort]

    @property
    def toaerrs(self):
        return self._toaerrs[self._isort]

    @property
    def freqs(self):
        return self._ssbfreqs[self._isort]

    @property
    def Mmat(self):
        return self._designmatrix[self._isort, :]

    @property
    def flags(self):
        return {k: v[self._isort] for k, v in self._flags.items()}

    @property
    def backend_flags(self):
        names = list(self._flags)
        if not names:
            return np.asarray([""] * len(self._toas))[self._isort]
        dtype = max([self._flags[n].dtype for n in names])
        ret = np.zeros(len(self._toas), dtype=dtype)
        if "fe" in names and "be" in names:
            ret[:] = [(a + "_" + b if (a and b) else "") for a, b in zip(self._flags["fe"], self._flags["be"])]
        for flag in ["f", "i", "sys", "g", "group"]:
            if flag in names:
                ret[:] = np.where(self._flags[flag] == "", ret, self._flags[flag])
        return ret[self._isort]
