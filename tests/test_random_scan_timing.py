import numpy as np

from ptablox.kernels.random_scan import RandomScanTimingMove
from ptablox.proposals.gaussian import GaussianBlockProposal
from ptablox.sampler import BlockedMetropolisWithinGibbs


def test_random_scan_executes_one_timing_block_per_iteration():
    def exact(x):
        return float(-0.5 * np.dot(x, x))
    def fast(x):
        return float(-0.4 * np.dot(x, x))
    def prior(x):
        return 0.0

    proposals = {
        "spin": GaussianBlockProposal([0], np.eye(1), scale=0.1),
        "astrometry": GaussianBlockProposal([1], np.eye(1), scale=0.1),
        "jump": GaussianBlockProposal([2], np.eye(1), scale=0.1),
    }
    sampler = BlockedMetropolisWithinGibbs(exact, prior, rng=np.random.default_rng(9))
    sampler.add_custom_move(
        "timing_random_scan",
        RandomScanTimingMove(proposals, fast_loglike=fast),
    )
    sampler.run(np.zeros(3), 20)
    assert len(sampler.stats) == 20
    assert all(s.name.startswith("timing_da:") for s in sampler.stats)
    assert len({s.name for s in sampler.stats}) >= 2
