from __future__ import annotations
import numpy as np
from ptablox.sampler import ChainState, MoveResult

Array = np.ndarray

def delayed_acceptance_step(state: ChainState, proposal, loglike_exact, loglike_fast, logprior, rng: np.random.Generator) -> MoveResult:
    """Two-stage delayed-acceptance MH for symmetric proposals.

    Stage 1 uses prior + fast likelihood. Stage 2 corrects with exact/fast
    likelihood ratio, preserving the exact posterior for symmetric proposals.
    """
    y = proposal.draw(state.x, rng)
    lp_y = float(logprior(y))
    if not np.isfinite(lp_y):
        return MoveResult(state=state, accepted=False, stage="prior")

    lf_x = state.loglike_fast if state.loglike_fast is not None else float(loglike_fast(state.x))
    lf_y = float(loglike_fast(y))

    if np.log(rng.uniform()) >= (lp_y + lf_y - state.logprior - lf_x):
        state.loglike_fast = lf_x
        return MoveResult(state=state, accepted=False, stage="stage1")

    ll_y = float(loglike_exact(y))
    correction = (ll_y + lf_x) - (state.loglike_exact + lf_y)
    if np.log(rng.uniform()) < correction:
        return MoveResult(state=ChainState(y, lp_y, ll_y, lf_y), accepted=True, stage="stage2")

    state.loglike_fast = lf_x
    return MoveResult(state=state, accepted=False, stage="stage2")
