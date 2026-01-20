import os
import numpy as np
import pytest

PAR = "/mnt/data/j0030/J0030+0451/J0030+0451.par"
TIM = "/mnt/data/j0030/J0030+0451/J0030+0451_all.tim"
pytestmark = pytest.mark.skipif(not os.path.exists(PAR), reason="J0030 sandbox data not present")


def _build_small_model():
    import libstempo as T
    from ptablox.enterprise.components import spec
    from ptablox.enterprise.model_builder import build_component_pulsar_pta
    t2p = T.tempopulsar(parfile=PAR, timfile=TIM, maxobs=5000)
    comps = [
        spec("nonlinear_timing", tmparam_list=["F0", "F1"]),
        spec("white", vary=True, inc_ecorr=False, tnequad=False, select="backend"),
        spec("rn", components=3),
    ]
    return build_component_pulsar_pta(t2p, comps, label="test_nonlinear_timing")


def test_enterprise_vector_parameter_mapping_for_nonlinear_timing():
    from ptablox.parameters import parameter_vector_from_enterprise
    model = _build_small_model()
    pv = parameter_vector_from_enterprise(model.pta)
    assert any("timing model_tmparams_0" in n for n in pv.names)
    assert any("timing model_tmparams_1" in n for n in pv.names)
    d = pv.to_dict(pv.x0)
    base = [k for k in d if k.endswith("timing model_tmparams")]
    assert len(base) == 1
    assert np.asarray(d[base[0]]).shape == (2,)
    lp = model.pta.get_lnprior(d)
    ll1 = model.pta.get_lnlikelihood(d)
    ll2 = model.pta.get_lnlikelihood(d)
    assert np.isfinite(lp)
    assert np.isfinite(ll1)
    assert ll1 == ll2


def test_enterprise_nonlinear_timing_da_short_chain():
    from ptablox.parameters import parameter_vector_from_enterprise
    from ptablox.enterprise.vector import EnterpriseVectorLogPosterior
    from ptablox.likelihood.enterprise_fast import QuadraticBlockFastLogLike
    from ptablox.proposals.gaussian import GaussianBlockProposal
    from ptablox.sampler import BlockedMetropolisWithinGibbs

    model = _build_small_model()
    pv = parameter_vector_from_enterprise(model.pta)
    target = EnterpriseVectorLogPosterior(model.pta, pv)
    idx = pv.block_indices("timing")
    fast = QuadraticBlockFastLogLike.from_exact(target.loglike, pv.x0, idx, step=1e-3)
    prop = GaussianBlockProposal(idx, np.eye(len(idx)), scale=1e-3)
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=np.random.default_rng(123))
    sampler.add_delayed_acceptance_move("timing_da", prop, fast)
    chain, logpost, final = sampler.run(pv.x0, 3)
    assert chain.shape == (4, len(pv))
    assert np.isfinite(logpost).all()
    assert len(sampler.stats) == 3
    assert set(s.stage for s in sampler.stats) <= {"prior", "stage1", "stage2"}
