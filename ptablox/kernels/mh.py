from __future__ import annotations
import numpy as np
from ptablox.sampler import ChainState, MoveResult

Array = np.ndarray

def metropolis_step(state: ChainState, proposal, loglike, logprior, rng: np.random.Generator) -> MoveResult:
    y = proposal.draw(state.x, rng)
    lp_y = float(logprior(y))
    if not np.isfinite(lp_y):
        return MoveResult(state=state, accepted=False, stage="prior")
    ll_y = float(loglike(y))
    if np.log(rng.uniform()) < (lp_y + ll_y - state.logpost):
        return MoveResult(state=ChainState(y, lp_y, ll_y), accepted=True, stage="exact")
    return MoveResult(state=state, accepted=False, stage="exact")
