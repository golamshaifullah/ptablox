import numpy as np

from ptablox.proposals.gaussian import GaussianBlockProposal
from ptablox.sampler import BlockedMetropolisWithinGibbs


def test_delayed_acceptance_samples_exact_target_and_saves_calls():
    exact_calls = 0

    def exact(x):
        nonlocal exact_calls
        exact_calls += 1
        return float(-0.5 * x[0] ** 2)

    # Deliberately biased and narrower approximate target. It is only stage one.
    def fast(x):
        return float(-0.5 * ((x[0] - 0.5) / 0.8) ** 2)

    def prior(x):
        return 0.0 if abs(x[0]) <= 8.0 else -np.inf

    rng = np.random.default_rng(88291)
    sampler = BlockedMetropolisWithinGibbs(exact, prior, rng=rng)
    sampler.add_delayed_acceptance_move(
        "timing_da:spin",
        GaussianBlockProposal([0], np.eye(1), scale=1.2),
        fast,
    )
    chain, _, _ = sampler.run(np.array([0.0]), 60000)
    draws = chain[10000:, 0]
    assert abs(np.mean(draws)) < 0.07
    assert abs(np.var(draws) - 1.0) < 0.12
    assert exact_calls < 0.75 * 60000
    stages = [s.stage for s in sampler.stats]
    assert "stage1" in stages
    assert "stage2" in stages
