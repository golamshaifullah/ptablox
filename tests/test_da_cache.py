import numpy as np

from ptablox.proposals.gaussian import GaussianBlockProposal
from ptablox.sampler import BlockedMetropolisWithinGibbs


def test_multiple_fast_targets_do_not_share_cached_values():
    def exact(x):
        return float(-0.5 * np.dot(x, x))

    def prior(x):
        return 0.0

    calls = [0, 0]

    def fast0(x):
        calls[0] += 1
        return float(-0.5 * x[0] ** 2)

    def fast1(x):
        calls[1] += 1
        return float(-2.0 * x[1] ** 2 + 3.0)

    sampler = BlockedMetropolisWithinGibbs(exact, prior, rng=np.random.default_rng(5))
    sampler.add_delayed_acceptance_move("a", GaussianBlockProposal([0], np.eye(1), scale=0.2), fast0)
    sampler.add_delayed_acceptance_move("b", GaussianBlockProposal([1], np.eye(1), scale=0.2), fast1)
    sampler.run(np.zeros(2), 5)
    assert calls[0] > 0 and calls[1] > 0
