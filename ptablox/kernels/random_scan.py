from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any

import numpy as np

from .delayed_acceptance import delayed_acceptance_step
from .mh import metropolis_step


@dataclass
class RandomScanTimingMove:
    """Choose one timing block per sampler iteration.

    This avoids evaluating every timing block in every sweep. Each chosen block
    uses either exact delayed acceptance with a shared frozen approximate target,
    or ordinary exact MH when ``fast_loglike`` is None.
    """

    proposals: Mapping[str, Any]
    fast_loglike: Any | None = None
    weights: Mapping[str, float] | None = None
    prefix: str = "timing_da"

    def __post_init__(self):
        self.proposals = dict(self.proposals)
        if not self.proposals:
            raise ValueError("RandomScanTimingMove requires at least one proposal")
        self.names = tuple(self.proposals)
        if self.weights is None:
            w = np.ones(len(self.names), dtype=float)
        else:
            w = np.asarray([float(self.weights.get(name, 1.0)) for name in self.names], dtype=float)
        if np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("Random-scan timing weights must be finite and positive")
        self.probabilities = w / np.sum(w)

    def update(self, state, loglike, logprior, rng):
        selected = str(rng.choice(self.names, p=self.probabilities))
        proposal = self.proposals[selected]
        if self.fast_loglike is None:
            result = metropolis_step(state, proposal, loglike, logprior, rng)
            result.move_name = f"timing_exact:{selected}"
        else:
            result = delayed_acceptance_step(
                state,
                proposal,
                loglike,
                self.fast_loglike,
                logprior,
                rng,
            )
            result.move_name = f"timing_da:{selected}"
        return result

    def report(self) -> dict[str, object]:
        return {
            "kind": "random_scan_timing",
            "one_timing_block_per_iteration": True,
            "blocks": list(self.names),
            "probabilities": {
                name: float(self.probabilities[i]) for i, name in enumerate(self.names)
            },
            "delayed_acceptance": self.fast_loglike is not None,
        }
