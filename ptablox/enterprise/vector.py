from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ptablox.parameters import ParameterVector

Array = np.ndarray

@dataclass
class EnterpriseVectorLogPosterior:
    """Vector adapter around an enterprise PTA object.

    The sampler owns a flat vector; enterprise owns named dictionaries.  This
    class is the exact boundary between the two.  No approximation is made here.
    """
    pta: object
    parameters: ParameterVector

    def params(self, x: Array) -> dict[str, float]:
        return self.parameters.to_dict(x)

    def logprior(self, x: Array) -> float:
        # Use enterprise's own prior, not a duplicated approximation.  The
        # ParameterVector prior is still useful for proposal support and tests.
        p = self.params(x)
        return float(self.pta.get_lnprior(p))

    def vector_box_logprior(self, x: Array) -> float:
        return self.parameters.logprior(x)

    def loglike(self, x: Array) -> float:
        return float(self.pta.get_lnlikelihood(self.params(x)))

    def logpost(self, x: Array) -> float:
        lp = self.logprior(x)
        if not np.isfinite(lp):
            return -np.inf
        return float(lp + self.loglike(x))

class RollbackSafeEnterpriseVectorLogPosterior(EnterpriseVectorLogPosterior):
    """Exact Enterprise target with a TEMPO2 state restoration guard.

    enterprise_extensions normally restores the live libstempo pulsar after its
    deterministic timing call. If an exception interrupts that call, this
    wrapper restores the reference physical values before re-raising. An
    optional periodic state check detects silent state drift.
    """

    def __init__(
        self,
        pta,
        parameters: ParameterVector,
        *,
        t2pulsar=None,
        timing_reference: dict[str, tuple[float, float]] | None = None,
        timing_names: list[str] | tuple[str, ...] | None = None,
        verify_interval: int = 100,
        atol: float = 0.0,
        rtol: float = 0.0,
    ):
        super().__init__(pta=pta, parameters=parameters)
        self.t2pulsar = t2pulsar
        self.timing_reference = {} if timing_reference is None else dict(timing_reference)
        self.timing_names = tuple(str(x) for x in (timing_names or ()))
        self.verify_interval = max(0, int(verify_interval))
        self.atol = float(atol)
        self.rtol = float(rtol)
        self.n_exact_calls = 0
        self.n_exception_restores = 0
        self.n_drift_restores = 0

    def _reference_values(self):
        from collections import OrderedDict
        return OrderedDict(
            (name, float(self.timing_reference[name][0]))
            for name in self.timing_names
            if name in self.timing_reference
        )

    def _restore(self) -> None:
        if self.t2pulsar is None:
            return
        values = self._reference_values()
        if values:
            self.t2pulsar.vals(values)

    def _drifted(self) -> list[str]:
        if self.t2pulsar is None:
            return []
        drifted = []
        for name, ref in self._reference_values().items():
            actual = float(self.t2pulsar[name].val)
            if not np.isclose(actual, ref, atol=self.atol, rtol=self.rtol):
                drifted.append(name)
        return drifted

    def loglike(self, x: Array) -> float:
        try:
            value = super().loglike(x)
        except BaseException:
            self._restore()
            self.n_exception_restores += 1
            raise
        self.n_exact_calls += 1
        if self.verify_interval and self.n_exact_calls % self.verify_interval == 0:
            drifted = self._drifted()
            if drifted:
                self._restore()
                self.n_drift_restores += 1
                raise RuntimeError(
                    "Live TEMPO2 state drifted after exact likelihood evaluation; "
                    f"restored reference values for {drifted}"
                )
        return value

    def guard_report(self) -> dict[str, object]:
        return {
            "enabled": self.t2pulsar is not None and bool(self.timing_names),
            "verify_interval": int(self.verify_interval),
            "timing_names": list(self.timing_names),
            "n_exact_calls": int(self.n_exact_calls),
            "n_exception_restores": int(self.n_exception_restores),
            "n_drift_restores": int(self.n_drift_restores),
        }
