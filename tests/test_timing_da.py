import os
import numpy as np
import pytest

PAR = "/mnt/data/j0030/J0030+0451/J0030+0451.par"
TIM = "/mnt/data/j0030/J0030+0451/J0030+0451_all.tim"
pytestmark = pytest.mark.skipif(not os.path.exists(PAR), reason="J0030 sandbox data not present")


def test_timing_da_short_chain():
    from ptablox.backends.libstempo_backend import LibstempoBackend
    from ptablox.likelihood.timing_white_model import TimingWhiteModel
    from ptablox.priors import uniform_box_logprior
    from ptablox.proposals.timing import DerivativeTimingProposal
    from ptablox.sampler import BlockedMetropolisWithinGibbs

    b = LibstempoBackend(PAR, TIM, maxobs=5000)
    names = [p for p in ["F1", "DM"] if p in b.available_fit_parameters()]
    model = TimingWhiteModel.from_backend(b, names, eps=1e-3)
    prior = uniform_box_logprior(np.ones(len(names)) * 5.0)
    prop = DerivativeTimingProposal(range(len(names)), model.jacobian, model.inv_noise_diag(), scale=0.01)
    sampler = BlockedMetropolisWithinGibbs(model.exact_loglike, prior, rng=np.random.default_rng(4))
    sampler.add_delayed_acceptance_move("timing_da", prop, model.fast_loglike)
    chain, logp, state = sampler.run(np.zeros(len(names)), 5)
    assert chain.shape == (6, len(names))
    assert np.isfinite(logp).all()
    assert len(sampler.stats) == 5
