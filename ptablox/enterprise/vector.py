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
