from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np
from .mh import metropolis_step
from .delayed_acceptance import delayed_acceptance_step

@dataclass
class HybridRandomScanMove:
    proposals: Mapping[str, Any]
    delayed_blocks: set[str]
    fast_loglike: Any | None = None
    weights: Mapping[str, float] | None = None

    def __post_init__(self):
        self.proposals = dict(self.proposals)
        self.delayed_blocks = set(self.delayed_blocks)
        self.names = tuple(self.proposals)
        if not self.names:
            raise ValueError("HybridRandomScanMove requires at least one block")
        w = np.asarray([float((self.weights or {}).get(n, 1.0)) for n in self.names])
        if np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("hybrid block weights must be finite and positive")
        self.probabilities = w / w.sum()
        self.iteration = 0

    def set_iteration(self, iteration: int) -> None:
        self.iteration = int(iteration)
        for p in self.proposals.values():
            if hasattr(p, "set_iteration"): p.set_iteration(iteration)

    def update(self, state, loglike, logprior, rng):
        name = str(rng.choice(self.names, p=self.probabilities))
        proposal = self.proposals[name]
        if name in self.delayed_blocks and self.fast_loglike is not None:
            result = delayed_acceptance_step(state, proposal, loglike, self.fast_loglike, logprior, rng)
            result.move_name = f"hybrid_da:{name}:{proposal.last_kernel}"
        else:
            result = metropolis_step(state, proposal, loglike, logprior, rng)
            result.move_name = f"hybrid_exact:{name}:{proposal.last_kernel}"
        if hasattr(proposal, "observe"):
            proposal.observe(result.state.x, result.accepted)
        return result

    def report(self):
        return {
            "kind": "hybrid_random_scan",
            "one_block_per_microstep": True,
            "probabilities": {n: float(self.probabilities[i]) for i, n in enumerate(self.names)},
            "delayed_blocks": sorted(self.delayed_blocks),
            "blocks": {n: p.report() for n, p in self.proposals.items()},
        }

    def state_dict(self):
        return {
            "iteration": int(self.iteration),
            "names": list(self.names),
            "probabilities": self.probabilities.tolist(),
            "blocks": {
                n: p.state_dict()
                for n, p in self.proposals.items()
                if hasattr(p, "state_dict")
            },
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            return
        saved_names = tuple(state.get("names", self.names))
        if saved_names != self.names:
            raise ValueError(
                "checkpoint hybrid block ordering does not match the current model: "
                f"saved={saved_names!r}, current={self.names!r}"
            )
        saved_probabilities = np.asarray(
            state.get("probabilities", self.probabilities), dtype=float
        )
        if saved_probabilities.shape != self.probabilities.shape or not np.array_equal(
            saved_probabilities, self.probabilities
        ):
            raise ValueError(
                "checkpoint hybrid scheduling probabilities do not match the current config"
            )
        self.iteration = int(state.get("iteration", self.iteration))
        for n, payload in state.get("blocks", {}).items():
            if n in self.proposals and hasattr(self.proposals[n], "load_state_dict"):
                self.proposals[n].load_state_dict(payload)
