from ptablox.enterprise.components import full_timing_component_suite


def test_full_timing_component_suite_defaults():
    comps = full_timing_component_suite(timing_params=["F0", "F1"], nfreq=7)
    assert [c.kind for c in comps] == [
        "nonlinear_timing",
        "white",
        "rn",
        "dm",
        "scattering",
        "solar_wind",
        "expdip",
    ]
    assert comps[0].kwargs["tmparam_list"] == ["F0", "F1"]
    assert comps[2].kwargs["components"] == 7
    assert comps[3].kwargs["components"] == 7
    assert comps[4].kwargs["idx"] == 4
    assert comps[6].kwargs["tmin"] == 54000.0


def test_full_timing_component_suite_flags():
    comps = full_timing_component_suite(
        timing_params=["F0"],
        nfreq=3,
        include_ecorr=True,
        include_solar_wind_gp=True,
        include_expdip=False,
    )
    assert [c.kind for c in comps] == ["nonlinear_timing", "white", "rn", "dm", "scattering", "solar_wind"]
    assert comps[1].kwargs["inc_ecorr"] is True
    assert comps[5].kwargs["include_swgp"] is True
