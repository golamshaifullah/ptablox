import numpy as np
from ptablox.parameters import tutorial_single_psr_parameter_vector


def test_tutorial_parameter_vector_prior_matches_enterprise_reference():
    pv = tutorial_single_psr_parameter_vector("J0030+0451")
    assert pv.names == [
        "J0030+0451_efac",
        "J0030+0451_red_noise_log10_A",
        "J0030+0451_red_noise_gamma",
        "J0030+0451_dm_gp_log10_A",
        "J0030+0451_dm_gp_gamma",
    ]
    assert np.isclose(pv.logprior(pv.x0), -9.63993858658688)
    assert set(pv.blocks()) == {"white", "red", "dm"}


def test_tutorial_parameter_vector_bounds_reject_bad_values():
    pv = tutorial_single_psr_parameter_vector("J0030+0451")
    x = pv.x0.copy()
    x[pv.index["J0030+0451_efac"]] = 99.0
    assert pv.logprior(x) == -np.inf
