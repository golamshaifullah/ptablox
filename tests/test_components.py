import os
import pytest

pytest.importorskip('libstempo')


def _has_assets():
    return os.path.exists('/mnt/data/j0030/J0030+0451/J0030+0451.par')


@pytest.mark.skipif(not _has_assets(), reason='sandbox J0030 assets unavailable')
def test_real_j0030_reference_components_build():
    import libstempo as T
    from ptablox.enterprise.components import spec, glitch_timing_parameter_names
    from ptablox.enterprise.model_builder import build_component_pulsar_pta
    from ptablox.parameters import parameter_vector_from_enterprise

    t2p = T.tempopulsar(
        parfile='/mnt/data/j0030/J0030+0451/J0030+0451.par',
        timfile='/mnt/data/j0030/J0030+0451/J0030+0451_all.tim',
        maxobs=5000,
    )
    comps = [
        spec('timing', use_svd=False),
        spec('white', vary=True, inc_ecorr=False, gp_ecorr=True, tnequad=False, select='backend'),
        spec('rn', components=5),
        spec('dm', components=5),
        spec('scattering', components=5, gp_kernel='diag', idx=4, name='scattering'),
        spec('solar_wind', include_swgp=False),
        spec('expdip', tmin=54000, tmax=55000, idx=2, sign='negative', name='dmexp_test'),
    ]
    model = build_component_pulsar_pta(t2p, comps, label='test_full_reference_components')
    pv = parameter_vector_from_enterprise(model.pta)
    names = set(pv.names)
    assert any('red_noise' in n for n in names)
    assert any('dm_gp' in n for n in names)
    assert any('scattering_gp' in n for n in names)
    assert any('n_earth' in n for n in names)
    assert any('dmexp_test' in n for n in names)
    assert isinstance(glitch_timing_parameter_names(t2p), list)
    assert len(pv.x0) == len(model.pta.param_names)
    assert model.lnprior(pv.to_dict(pv.x0)) != float('-inf')
    assert model.loglike(pv.to_dict(pv.x0)) == model.loglike(pv.to_dict(pv.x0))


def test_glitch_component_declares_missing_reference_signal():
    from ptablox.enterprise.components import enterprise_signal_from_component, spec
    with pytest.raises(NotImplementedError):
        enterprise_signal_from_component(spec('glitch'))
