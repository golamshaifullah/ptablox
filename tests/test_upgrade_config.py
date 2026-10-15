from ptablox.exact_da_cli import upgraded_exact_da_config


def test_upgrade_removes_invalid_fast_backend_and_enables_all_fit():
    cfg = {
        "run": {"name": "x", "outdir": "old"},
        "model": {
            "kind": "fast_single_pulsar_woodbury",
            "likelihood_backend": "fast_single_pulsar_woodbury",
            "components": {"nonlinear_timing": {"params": ["F0", "F1"]}},
        },
        "sampler": {
            "enterprise_delay_mode": "fd_jacobian",
            "enterprise_ndiag_mode": "calibrated_local",
        },
    }
    out = upgraded_exact_da_config(cfg, outdir="new")
    assert out["model"]["kind"] == "dr2_single_pulsar"
    assert "likelihood_backend" not in out["model"]
    assert out["model"]["components"]["nonlinear_timing"]["params"] == "all_fit"
    assert "enterprise_delay_mode" not in out["sampler"]
    assert out["sampler"]["timing_da"]["exact_stage_two_required"] is True
    assert out["run"]["outdir"] == "new"
