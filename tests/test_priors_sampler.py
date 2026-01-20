import numpy as np
from ptablox.priors import uniform_box_logprior
from ptablox.sampler import BlockedMetropolisWithinGibbs
from ptablox.proposals.gaussian import GaussianBlockProposal


def test_uniform_box_prior():
    lp = uniform_box_logprior(np.array([1.0, 2.0]))
    assert np.isfinite(lp(np.array([0.0, 0.0])))
    assert lp(np.array([2.0, 0.0])) == -np.inf


def test_sampler_runs_gaussian_target():
    def loglike(x):
        return -0.5 * float(np.dot(x, x))
    def logprior(x):
        return 0.0 if np.all(np.abs(x) < 10) else -np.inf
    sampler = BlockedMetropolisWithinGibbs(loglike, logprior, rng=np.random.default_rng(1))
    sampler.add_mh_move("x", GaussianBlockProposal([0, 1], np.eye(2), scale=0.1))
    chain, logp, state = sampler.run(np.zeros(2), 10)
    assert chain.shape == (11, 2)
    assert np.isfinite(logp).all()
    assert len(sampler.stats) == 10
