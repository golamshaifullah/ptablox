from __future__ import annotations
import numpy as np

Array = np.ndarray

class ComponentWiseSliceMove:
    """One-dimensional component-wise slice update for a block.

    This is implemented as a whole sampler move because slice sampling needs the
    log posterior, not just a proposal distribution.  It is useful for sharply
    bounded scalar noise parameters such as EFAC or log10_A.
    """
    def __init__(self, idx: int, width: float = 1.0, max_steps_out: int = 20, name: str | None = None):
        self.idx = int(idx)
        self.width = float(width)
        self.max_steps_out = int(max_steps_out)
        self.name = name or f"slice_{idx}"

    def update(self, state, loglike, logprior, rng: np.random.Generator):
        from ptablox.sampler import ChainState, MoveResult
        x0 = state.x.copy()
        lp0 = state.logpost
        y = lp0 + np.log(rng.uniform())
        u = rng.uniform()
        left = x0[self.idx] - u * self.width
        right = left + self.width

        # Limited stepping out.
        j = int(rng.integers(0, self.max_steps_out + 1))
        k = self.max_steps_out - j
        x = x0.copy()
        while j > 0:
            x[self.idx] = left
            lp = float(logprior(x))
            lpost = -np.inf if not np.isfinite(lp) else lp + float(loglike(x))
            if lpost <= y:
                break
            left -= self.width
            j -= 1
        while k > 0:
            x[self.idx] = right
            lp = float(logprior(x))
            lpost = -np.inf if not np.isfinite(lp) else lp + float(loglike(x))
            if lpost <= y:
                break
            right += self.width
            k -= 1

        # Shrinkage.
        for _ in range(200):
            x1 = x0.copy()
            x1[self.idx] = rng.uniform(left, right)
            lp1 = float(logprior(x1))
            if np.isfinite(lp1):
                ll1 = float(loglike(x1))
                if lp1 + ll1 >= y:
                    return MoveResult(ChainState(x1, lp1, ll1), True, "slice")
            if x1[self.idx] < x0[self.idx]:
                left = x1[self.idx]
            else:
                right = x1[self.idx]
        return MoveResult(state, False, "slice_shrink_fail")
