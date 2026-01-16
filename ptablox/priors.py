from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable, Sequence
import numpy as np

Array = np.ndarray

@dataclass(frozen=True)
class ParameterSpec:
    """A scalar parameter used by a sampler block.

    Parameters are represented in the sampler vector `x`. For nonlinear timing
    parameters, PTABlox normally uses scaled coordinates z=(lambda-lambda0)/sigma.
    """
    name: str
    block: str
    lower: float = -np.inf
    upper: float = np.inf
    prior: str = "uniform"

    def logpdf(self, value: float) -> float:
        if not (self.lower <= value <= self.upper):
            return -np.inf
        if self.prior == "uniform":
            width = self.upper - self.lower
            if not np.isfinite(width) or width <= 0:
                return 0.0
            return float(-np.log(width))
        raise NotImplementedError(f"Unsupported prior {self.prior!r}")

class ParameterRegistry:
    """Map named parameters/blocks to positions in a flat sampler vector."""
    def __init__(self, specs: Sequence[ParameterSpec]):
        self.specs = list(specs)
        self.names = [p.name for p in self.specs]
        if len(set(self.names)) != len(self.names):
            raise ValueError("Duplicate parameter names in registry")
        self.index = {name: i for i, name in enumerate(self.names)}

    def indices_for_block(self, block: str) -> np.ndarray:
        return np.asarray([i for i, p in enumerate(self.specs) if p.block == block], dtype=int)

    def logprior(self, x: Array) -> float:
        x = np.asarray(x, dtype=float)
        if x.size != len(self.specs):
            raise ValueError(f"Expected {len(self.specs)} parameters, got {x.size}")
        total = 0.0
        for spec, value in zip(self.specs, x):
            lp = spec.logpdf(float(value))
            if not np.isfinite(lp):
                return -np.inf
            total += lp
        return float(total)

    def as_dict(self, x: Array) -> dict[str, float]:
        x = np.asarray(x, dtype=float)
        return {name: float(x[i]) for name, i in self.index.items()}

def uniform_box_logprior(widths: Array, normalized: bool = True) -> Callable[[Array], float]:
    """Return a uniform box log-prior centered at zero.

    If `normalized` is true, includes the finite prior-volume term. If false,
    returns zero inside the box. For MCMC either is fine, but evidence-related
    calculations require normalized priors.
    """
    widths = np.asarray(widths, dtype=float)
    if np.any(widths <= 0):
        raise ValueError("All widths must be positive")
    log_norm = -np.log(2.0 * widths).sum() if normalized else 0.0

    def _prior(x: Array) -> float:
        x = np.asarray(x, dtype=float)
        if x.shape[-1] != widths.size:
            return -np.inf
        return float(log_norm) if np.all(np.abs(x) <= widths) else -np.inf

    return _prior
