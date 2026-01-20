import math
from ptablox.enterprise.model_builder import tutorial_single_psr_lnprior_reference, tutorial_single_psr_params


def test_tutorial_reference_lnprior_formula():
    assert math.isclose(tutorial_single_psr_lnprior_reference(), -9.63993858658688, rel_tol=0, abs_tol=1e-14)


def test_tutorial_params_names():
    params = tutorial_single_psr_params('J0030+0451')
    assert list(params) == [
        'J0030+0451_dm_gp_gamma',
        'J0030+0451_dm_gp_log10_A',
        'J0030+0451_efac',
        'J0030+0451_red_noise_gamma',
        'J0030+0451_red_noise_log10_A',
    ]
    assert params['J0030+0451_efac'] == 1.0
