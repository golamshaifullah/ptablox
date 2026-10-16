from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Any
import numpy as np

Array = np.ndarray

@dataclass
class ChainState:
    x: Array
    logprior: float
    loglike_exact: float
    loglike_fast: float | None = None
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def logpost(self) -> float:
        return float(self.logprior + self.loglike_exact)

@dataclass
class MoveResult:
    state: ChainState
    accepted: bool
    stage: str
    move_name: str | None = None

@dataclass
class MoveStats:
    iteration: int
    name: str
    accepted: bool
    stage: str

class BlockedMetropolisWithinGibbs:
    """Minimal blocked Metropolis-within-Gibbs driver."""
    def __init__(self, loglike: Callable[[Array], float], logprior: Callable[[Array], float], rng: np.random.Generator | None = None):
        self.loglike = loglike
        self.logprior = logprior
        self.rng = np.random.default_rng() if rng is None else rng
        self.moves: list[tuple[str, Any, bool, Callable[[Array], float] | None]] = []
        self.stats: list[MoveStats] = []

    def initial_state(self, x0: Array) -> ChainState:
        x0 = np.asarray(x0, dtype=float).copy()
        lp = float(self.logprior(x0))
        ll = float(self.loglike(x0)) if np.isfinite(lp) else -np.inf
        return ChainState(x=x0, logprior=lp, loglike_exact=ll)

    def add_mh_move(self, name: str, proposal) -> None:
        self.moves.append((name, proposal, False, None))

    def add_delayed_acceptance_move(self, name: str, proposal, fast_loglike: Callable[[Array], float]) -> None:
        self.moves.append((name, proposal, True, fast_loglike))

    def add_custom_move(self, name: str, move) -> None:
        """Add a move object with update(state, loglike, logprior, rng)."""
        self.moves.append((name, move, None, None))

    def step(self, state: ChainState, iteration: int = 0) -> ChainState:
        # Import here to avoid circular imports with kernels.
        from .kernels.mh import metropolis_step
        from .kernels.delayed_acceptance import delayed_acceptance_step

        for name, proposal, delayed, fast in self.moves:
            if hasattr(proposal, "set_iteration"):
                proposal.set_iteration(iteration)
            if delayed is None:
                result = proposal.update(state, self.loglike, self.logprior, self.rng)
            elif delayed:
                if fast is None:
                    raise RuntimeError("Delayed-acceptance move missing fast likelihood")
                result = delayed_acceptance_step(state, proposal, self.loglike, fast, self.logprior, self.rng)
            else:
                result = metropolis_step(state, proposal, self.loglike, self.logprior, self.rng)
            stat_name = result.move_name if result.move_name is not None else name
            self.stats.append(MoveStats(iteration, stat_name, result.accepted, result.stage))
            state = result.state
        return state

    def run(self, x0: Array, niter: int, observer=None, start_iter: int = 0) -> tuple[Array, Array, ChainState]:
        state = self.initial_state(x0)
        chain = np.empty((niter + 1, state.x.size))
        logp = np.empty(niter + 1)
        chain[0] = state.x
        logp[0] = state.logpost

        for local_it in range(1, niter + 1):
            it = start_iter + local_it
            state = self.step(state, it)
            chain[local_it] = state.x
            logp[local_it] = state.logpost
            if observer is not None:
                observer(local_it, it, state, chain[: local_it + 1], logp[: local_it + 1], self)
        return chain, logp, state
