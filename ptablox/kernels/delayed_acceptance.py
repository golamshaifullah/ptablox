from __future__ import annotations

import numpy as np

from ptablox.sampler import ChainState, MoveResult

Array = np.ndarray


def delayed_acceptance_step(
    state: ChainState,
    proposal,
    loglike_exact,
    loglike_fast,
    logprior,
    rng: np.random.Generator,
) -> MoveResult:
    """Exact two-stage delayed-acceptance Metropolis-Hastings.

    The implementation deliberately accepts only symmetric proposals. Stage one
    uses a fixed approximate target; stage two applies the exact correction, so
    no proposal can enter the chain without an exact likelihood evaluation.
    """
    if not bool(getattr(proposal, "symmetric", False)):
        raise ValueError("Delayed acceptance currently requires proposal.symmetric == True")

    y = proposal.draw(state.x, rng)
    lp_y = float(logprior(y))
    if not np.isfinite(lp_y):
        return MoveResult(state=state, accepted=False, stage="prior")

    cache_key = ("fast_loglike", id(loglike_fast))
    if cache_key in state.cache:
        lf_x = float(state.cache[cache_key])
    else:
        lf_x = float(loglike_fast(state.x))
        state.cache[cache_key] = lf_x
        state.loglike_fast = lf_x
    lf_y = float(loglike_fast(y))
    if not np.isfinite(lf_x) or not np.isfinite(lf_y):
        raise ValueError(f"Stage-one log likelihood must be finite; got current={lf_x}, proposed={lf_y}")

    log_alpha1 = (lp_y + lf_y) - (state.logprior + lf_x)
    if np.log(rng.uniform()) >= min(0.0, log_alpha1):
        return MoveResult(state=state, accepted=False, stage="stage1")

    ll_y = float(loglike_exact(y))
    if not np.isfinite(ll_y):
        return MoveResult(state=state, accepted=False, stage="stage2_nonfinite")
    log_alpha2 = (ll_y - state.loglike_exact) - (lf_y - lf_x)
    if np.log(rng.uniform()) < min(0.0, log_alpha2):
        new_cache = {cache_key: lf_y}
        return MoveResult(
            state=ChainState(y, lp_y, ll_y, lf_y, cache=new_cache),
            accepted=True,
            stage="stage2",
        )

    return MoveResult(state=state, accepted=False, stage="stage2")
