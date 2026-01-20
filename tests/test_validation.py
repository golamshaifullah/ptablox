import os
import pytest

pytest.importorskip('libstempo')

PAR = '/mnt/data/j0030/J0030+0451/J0030+0451.par'
TIM = '/mnt/data/j0030/J0030+0451/J0030+0451_all.tim'


@pytest.mark.skipif(not os.path.exists(PAR), reason='sandbox J0030 assets unavailable')
def test_validation_matrix_required_subset_runs():
    import libstempo as T
    from ptablox.validation import validate_component_matrix

    t2p = T.tempopulsar(parfile=PAR, timfile=TIM, maxobs=5000)
    report = validate_component_matrix(
        t2p,
        nfreq=3,
        mcmc_niter=0,
        include_ecorr_cases=False,
        case_names=['white', 'rn', 'dm'],
    )
    assert report['ok'] is True
    assert report['n_cases'] == 3
    assert report['required_failed'] == []
    for case in report['cases']:
        assert case['ok'] is True
        assert case['finite'] is True
        assert case['deterministic'] is True
        assert case['n_params'] > 0
        assert case['loglike_repeat_absdiff'] == 0.0


@pytest.mark.skipif(not os.path.exists(PAR), reason='sandbox J0030 assets unavailable')
def test_validation_matrix_short_mcmc_runs():
    import libstempo as T
    from ptablox.validation import validate_component_matrix

    t2p = T.tempopulsar(parfile=PAR, timfile=TIM, maxobs=5000)
    report = validate_component_matrix(
        t2p,
        nfreq=2,
        mcmc_niter=1,
        include_ecorr_cases=False,
        case_names=['white'],
        seed=99,
    )
    assert report['ok'] is True
    case = report['cases'][0]
    assert 'mcmc' in case
    assert case['mcmc']['finite_logpost'] is True
