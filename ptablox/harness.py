from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import time
import traceback

import numpy as np

from .diagnostics import acceptance_by_move, stage_counts, da_efficiency_report, summarize_chain
from .io import write_chain_npz, write_json
from .proposals.gaussian import GaussianBlockProposal
from .sampler import BlockedMetropolisWithinGibbs


def _finite_normal_loglike(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(-0.5 * np.dot(x, x))


def _finite_box_logprior(x: np.ndarray, width: float = 10.0) -> float:
    x = np.asarray(x, dtype=float)
    return 0.0 if np.all(np.isfinite(x)) and np.all(np.abs(x) < width) else float("-inf")


def _check(name: str, fn) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        info = fn() or {}
        return {"name": name, "ok": True, "elapsed_seconds": time.perf_counter() - t0, **info}
    except Exception as exc:
        return {
            "name": name,
            "ok": False,
            "elapsed_seconds": time.perf_counter() - t0,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _make_sampler(seed: int = 123, scale: float = 0.25, delayed: bool = False) -> BlockedMetropolisWithinGibbs:
    sampler = BlockedMetropolisWithinGibbs(_finite_normal_loglike, _finite_box_logprior, rng=np.random.default_rng(seed))
    prop = GaussianBlockProposal([0, 1], np.eye(2), scale=scale)
    if delayed:
        sampler.add_delayed_acceptance_move("gaussian_da", prop, _finite_normal_loglike)
    else:
        sampler.add_mh_move("gaussian", prop)
    return sampler


def _synthetic_run_dir(outdir: Path) -> dict[str, Any]:
    outdir.mkdir(parents=True, exist_ok=True)
    sampler = _make_sampler(seed=44, scale=0.18, delayed=True)
    chain, logpost, final = sampler.run(np.zeros(2), 32)
    names = ["theta0", "theta1"]
    write_chain_npz(outdir / "chain.npz", chain, logpost, names)
    diagnostics = {
        "status": "synthetic selftest run",
        "niter_completed": int(chain.shape[0] - 1),
        "finite_logpost": bool(np.all(np.isfinite(logpost))),
        "sync_ok": bool(abs(final.loglike_exact - _finite_normal_loglike(final.x)) < 1e-12),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "stage_counts": stage_counts(sampler.stats),
        "summary": summarize_chain(chain, logpost),
        "metadata": {"names": names, "component_kinds": ["synthetic"]},
    }
    write_json(outdir / "diagnostics.json", diagnostics)
    return {"run_dir": str(outdir), "n_samples": int(chain.shape[0]), "n_dim": int(chain.shape[1])}


def run_selftest(*, outdir: str | Path | None = None, include_plots: bool = True) -> dict[str, Any]:
    """Run fast algorithmic and packaging sanity checks.

    These checks are deliberately CPU-light. They verify sampler mechanics,
    delayed-acceptance cache consistency, deterministic resume equivalence and
    plotting I/O on a synthetic target. They do not certify a real pulsar posterior.
    """
    from . import __version__

    root = Path(outdir) if outdir else Path.cwd() / "ptablox_selftest"
    root.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    def version_check():
        return {"version": __version__}

    def sampler_finite_check():
        sampler = _make_sampler(seed=1, scale=0.2, delayed=False)
        chain, logpost, final = sampler.run(np.zeros(2), 30)
        assert chain.shape == (31, 2)
        assert np.all(np.isfinite(logpost))
        assert abs(final.logpost - logpost[-1]) < 1e-12
        return {"chain_shape": list(chain.shape), "final_logpost": float(logpost[-1])}

    def da_cache_check():
        sampler = _make_sampler(seed=2, scale=0.25, delayed=True)
        state = sampler.initial_state(np.zeros(2))
        max_absdiff = 0.0
        for it in range(1, 40):
            state = sampler.step(state, it)
            diff = abs(float(state.loglike_exact) - _finite_normal_loglike(state.x))
            max_absdiff = max(max_absdiff, diff)
            assert diff < 1e-12
            if state.loglike_fast is not None:
                assert abs(float(state.loglike_fast) - _finite_normal_loglike(state.x)) < 1e-12
        return {"max_cached_exact_absdiff": max_absdiff, "acceptance_by_move": acceptance_by_move(sampler.stats), "stage_counts": stage_counts(sampler.stats)}

    def resume_equivalence_check():
        x0 = np.array([0.1, -0.2])
        full = _make_sampler(seed=55, scale=0.13, delayed=True)
        chain_full, logp_full, _ = full.run(x0, 20)

        part1 = _make_sampler(seed=55, scale=0.13, delayed=True)
        c1, lp1, _ = part1.run(x0, 10)
        rng_state = json.loads(json.dumps(part1.rng.bit_generator.state))
        part2 = _make_sampler(seed=999, scale=0.13, delayed=True)
        part2.rng.bit_generator.state = rng_state
        c2, lp2, _ = part2.run(c1[-1], 10, start_iter=10)
        chain_join = np.vstack([c1, c2[1:]])
        logp_join = np.concatenate([lp1, lp2[1:]])
        assert np.array_equal(chain_full, chain_join)
        assert np.array_equal(logp_full, logp_join)
        return {"niter": 20, "chain_identical": True, "logpost_identical": True}

    def hybrid_resume_equivalence_check():
        from .kernels.hybrid import HybridRandomScanMove
        from .proposals.hybrid import HybridBlockProposal

        def build(seed: int):
            sampler = BlockedMetropolisWithinGibbs(
                _finite_normal_loglike,
                _finite_box_logprior,
                rng=np.random.default_rng(seed),
            )
            proposals = {
                "pair": HybridBlockProposal(
                    np.array([0, 1]),
                    "pair",
                    scale=0.25,
                    warmup=30,
                    adapt_interval=5,
                    window=20,
                    weights={"adaptive": 0.5, "scam": 0.3, "fixed": 0.2, "de": 0.0},
                )
            }
            sampler.add_custom_move(
                "hybrid",
                HybridRandomScanMove(proposals, delayed_blocks=set()),
            )
            return sampler

        x0 = np.array([0.1, -0.2])
        full = build(77)
        chain_full, logp_full, _ = full.run(x0, 60)

        part1 = build(77)
        c1, lp1, _ = part1.run(x0, 30)
        rng_state = json.loads(json.dumps(part1.rng.bit_generator.state))
        sampler_state = json.loads(json.dumps(part1.moves[0][1].state_dict()))

        part2 = build(999)
        part2.rng.bit_generator.state = rng_state
        part2.moves[0][1].load_state_dict(sampler_state)
        c2, lp2, _ = part2.run(c1[-1], 30, start_iter=30)

        chain_join = np.vstack([c1, c2[1:]])
        logp_join = np.concatenate([lp1, lp2[1:]])
        assert np.array_equal(chain_full, chain_join)
        assert np.array_equal(logp_full, logp_join)
        return {
            "niter": 60,
            "chain_identical": True,
            "logpost_identical": True,
        }

    def hybrid_adaptation_scale_check():
        from .proposals.hybrid import HybridBlockProposal

        rng = np.random.default_rng(12345)
        proposal = HybridBlockProposal(
            np.array([0, 1]),
            "adaptation_test",
            scale=0.1,
            warmup=500,
            adapt_interval=20,
            window=100,
            weights={"adaptive": 1.0, "scam": 0.0, "fixed": 0.0, "de": 0.0},
        )
        x = np.zeros(2)
        for iteration in range(1, 121):
            proposal.set_iteration(iteration)
            proposal.draw(x, rng)
            # Feed a stable unit-scale cloud and deliberately high acceptance.
            x = rng.normal(size=2)
            proposal.observe(x, True)
        assert proposal.cov_ready
        assert proposal.scale > 1.0
        report = proposal.report()
        return {
            "covariance_ready": report["covariance_ready"],
            "adaptive_scale": report["scale"],
            "adapt_updates": report["adapt_updates"],
        }


    def hybrid_timing_label_and_exact_dm_check():
        from .hybrid_blocks import build_hybrid_blocks
        from .naming import parameter_output_names
        from .proposals.hybrid import HybridBlockProposal

        raw = [
            "J0030+0451_timing model_tmparams_0",
            "J0030+0451_timing model_tmparams_1",
            "J0030+0451_timing model_tmparams_2",
            "J0030+0451_timing model_tmparams_3",
            "J0030+0451_red_noise_gamma",
            "J0030+0451_red_noise_log10_A",
        ]
        # Production model builders provide these as NumPy arrays.  This is a
        # regression test for ndarray truth-value handling in the label layer.
        display, mapping = parameter_output_names(
            np.asarray(raw, dtype=object),
            np.asarray(["F0", "F1", "DM", "PX"], dtype=object),
            np.asarray([0, 1, 2, 3], dtype=int),
        )
        assert display[:4] == [
            "J0030+0451_F0",
            "J0030+0451_F1",
            "J0030+0451_DM",
            "J0030+0451_PX",
        ]
        blocks, delayed, _ = build_hybrid_blocks(
            raw,
            {"timing": np.array([0, 1, 2, 3]), "red": np.array([4, 5])},
            ["F0", "F1", "DM", "PX"],
            {
                "spin": np.array([0, 1]),
                "dispersion": np.array([2]),
                "astrometry": np.array([3]),
            },
            {
                "spin_red_bridge": True,
                "spin_dispersion_bridge": True,
                "exact_timing_blocks": ["dispersion"],
            },
        )
        assert "bridge:spin_dispersion" in blocks
        assert "timing:dispersion" not in delayed
        assert "timing:spin" in delayed

        proposal = HybridBlockProposal(
            np.array([0]),
            "wide_test",
            scale=0.1,
            warmup=0,
            weights={"adaptive": 0.0, "scam": 0.0, "fixed": 0.0, "wide": 1.0, "de": 0.0},
            wide_scale=6.0,
        )
        proposal.cov = np.array([[4.0]])
        proposal.cov_ready = True
        y = proposal.draw(np.array([0.0]), np.random.default_rng(9))
        assert proposal.last_kernel == "wide"
        assert np.isfinite(y[0]) and y[0] != 0.0
        return {
            "display_names": display[:4],
            "dm_raw_name": raw[2],
            "dm_display_name": mapping[raw[2]],
            "dispersion_uses_exact_mh": True,
            "spin_dispersion_bridge": blocks["bridge:spin_dispersion"].tolist(),
        }

    def synthetic_io_check():
        return _synthetic_run_dir(root / "synthetic_run")

    def timing_manifold_check():
        from .timing import ArrayResidualEngine
        from .likelihood.woodbury import WoodburyGPLikelihood
        from .likelihood.timing_manifold import TimingManifoldLikelihood
        rng = np.random.default_rng(909)
        n, d = 24, 2
        r0 = rng.normal(scale=1e-6, size=n)
        J = rng.normal(scale=1e-7, size=(n, d))
        engine = ArrayResidualEngine(r0, J, timing_params=["F0", "F1"])
        noise = WoodburyGPLikelihood.diagonal(np.full(n, 1e-12))
        like = TimingManifoldLikelihood(engine, noise)
        z = np.array([0.15, -0.05])
        exact = like.exact_loglike(z)
        local = like.local_loglike(z)
        terr = like.trust_region_error(z)
        prop_cov = like.proposal_covariance(scale=0.2)
        assert np.isfinite(exact) and np.isfinite(local)
        assert abs(exact - local) < 1e-9
        assert engine.fit_count == 0
        assert prop_cov.shape == (d, d) and np.all(np.isfinite(prop_cov))
        return {
            "timing_params": like.timing_params,
            "engine_fit_count": int(engine.fit_count),
            "exact_local_absdiff": float(abs(exact - local)),
            "max_abs_residual_error": terr["max_abs_residual_error"],
            "metric_condition": like.report()["metric_condition"],
        }

    checks.append(_check("version", version_check))
    checks.append(_check("sampler_finite", sampler_finite_check))
    checks.append(_check("delayed_acceptance_cache_integrity", da_cache_check))
    checks.append(_check("deterministic_resume_equivalence", resume_equivalence_check))
    checks.append(_check("hybrid_resume_equivalence", hybrid_resume_equivalence_check))
    checks.append(_check("hybrid_adaptation_scale", hybrid_adaptation_scale_check))
    checks.append(_check("hybrid_timing_labels_exact_dm_wide", hybrid_timing_label_and_exact_dm_check))
    checks.append(_check("synthetic_run_directory_io", synthetic_io_check))
    checks.append(_check("timing_manifold_no_fit", timing_manifold_check))

    if include_plots:
        def plotting_check():
            from .plotting import make_all_plots
            report = make_all_plots(root / "synthetic_run", outdir=root / "synthetic_run" / "figures", burn=0, thin=1, formats=("png",), max_corner_params=2)
            files = [p for plist in report.get("plots", {}).values() for p in plist]
            assert len(files) >= 6
            assert all(Path(p).exists() for p in files)
            return {"n_plot_files": len(files), "manifest": str(root / "synthetic_run" / "figures" / "figure_manifest.json")}
        checks.append(_check("plotting_synthetic_run", plotting_check))

    ok = all(c.get("ok", False) for c in checks)
    report = {
        "ok": bool(ok),
        "version": __version__,
        "scope": "fast algorithmic/package harness including timing-manifold no-fit checks; not a real-pulsar convergence certificate",
        "outdir": str(root),
        "checks": checks,
    }
    write_json(root / "selftest_report.json", report)
    return report


def benchmark_synthetic(*, nlike: int = 100, niter: int = 100, seed: int = 123) -> dict[str, Any]:
    x = np.zeros(2)
    t0 = time.perf_counter()
    vals = [_finite_normal_loglike(x) for _ in range(int(nlike))]
    like_elapsed = time.perf_counter() - t0

    sampler = _make_sampler(seed=seed, scale=0.2, delayed=True)
    t1 = time.perf_counter()
    chain, logpost, _ = sampler.run(x, int(niter))
    run_elapsed = time.perf_counter() - t1
    return {
        "mode": "synthetic",
        "nlike": int(nlike),
        "niter": int(niter),
        "likelihood_elapsed_seconds": float(like_elapsed),
        "likelihood_calls_per_second": float(nlike / like_elapsed) if like_elapsed > 0 else float("inf"),
        "run_elapsed_seconds": float(run_elapsed),
        "seconds_per_iteration": float(run_elapsed / max(1, int(niter))),
        "finite_logpost": bool(np.all(np.isfinite(logpost))),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "stage_counts": stage_counts(sampler.stats),
        "final_logpost": float(logpost[-1]),
    }


def benchmark_config(config_path: str | Path, *, nlike: int = 100, niter: int = 100) -> dict[str, Any]:
    from .config import load_config
    from .run import build_run

    cfg = load_config(config_path)
    t_build0 = time.perf_counter()
    built = build_run(cfg)
    build_elapsed = time.perf_counter() - t_build0
    x0 = built.pv.x0.copy()

    t0 = time.perf_counter()
    vals = [float(built.target.loglike(x0)) for _ in range(int(nlike))]
    like_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    chain, logpost, _ = built.sampler.run(x0, int(niter))
    run_elapsed = time.perf_counter() - t1

    return {
        "mode": "config",
        "config": str(config_path),
        "n_dim": int(x0.size),
        "model_build_seconds": float(build_elapsed),
        "nlike": int(nlike),
        "niter": int(niter),
        "likelihood_elapsed_seconds": float(like_elapsed),
        "likelihood_calls_per_second": float(nlike / like_elapsed) if like_elapsed > 0 else float("inf"),
        "run_elapsed_seconds": float(run_elapsed),
        "seconds_per_iteration": float(run_elapsed / max(1, int(niter))),
        "finite_likelihoods": bool(np.all(np.isfinite(vals))),
        "finite_logpost": bool(np.all(np.isfinite(logpost))),
        "acceptance_by_move": acceptance_by_move(built.sampler.stats),
        "stage_counts": stage_counts(built.sampler.stats),
        "metadata": built.metadata,
    }

# --- v0.8.0 benchmark improvements: progress and move-level summaries ---------

def _move_report(stats) -> dict[str, Any]:
    out: dict[str, Any] = {}
    names = sorted({s.name for s in stats})
    for name in names:
        ss = [s for s in stats if s.name == name]
        n = len(ss)
        accepted = sum(1 for s in ss if s.accepted)
        stages: dict[str, int] = {}
        for s in ss:
            stages[s.stage] = stages.get(s.stage, 0) + 1
        out[name] = {
            "n": int(n),
            "accepted": int(accepted),
            "acceptance": float(accepted / n) if n else None,
            "stages": stages,
            "stage1_fraction": float(stages.get("stage1", 0) / max(1, stages.get("stage1", 0) + stages.get("stage2", 0))) if (stages.get("stage1", 0) + stages.get("stage2", 0)) else None,
        }
    return out


def _run_sampler_loop(sampler, x0, niter: int, *, progress: bool = False, desc: str = "benchmark"):
    state = sampler.initial_state(np.asarray(x0, dtype=float))
    logpost = [state.logpost]
    iterator = range(1, int(niter) + 1)
    pbar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            pbar = tqdm(iterator, total=int(niter), unit="iter", desc=desc, dynamic_ncols=True)
            iterator = pbar
        except Exception:
            pbar = None
    for it in iterator:
        state = sampler.step(state, int(it))
        logpost.append(state.logpost)
        if pbar is not None:
            try:
                pbar.set_postfix(logpost=float(state.logpost))
            except Exception:
                pass
    return np.asarray(logpost, dtype=float), state


def benchmark_synthetic(*, nlike: int = 100, niter: int = 100, seed: int = 123, progress: bool = False) -> dict[str, Any]:
    x = np.zeros(2)
    t0 = time.perf_counter()
    vals = [_finite_normal_loglike(x) for _ in range(int(nlike))]
    like_elapsed = time.perf_counter() - t0

    sampler = _make_sampler(seed=seed, scale=0.2, delayed=True)
    t1 = time.perf_counter()
    logpost, state = _run_sampler_loop(sampler, x, int(niter), progress=progress, desc="PTABlox benchmark")
    run_elapsed = time.perf_counter() - t1
    return {
        "mode": "synthetic",
        "nlike": int(nlike),
        "niter": int(niter),
        "likelihood_elapsed_seconds": float(like_elapsed),
        "likelihood_calls_per_second": float(nlike / like_elapsed) if like_elapsed > 0 else float("inf"),
        "run_elapsed_seconds": float(run_elapsed),
        "seconds_per_iteration": float(run_elapsed / max(1, int(niter))),
        "finite_likelihoods": bool(np.all(np.isfinite(vals))),
        "finite_logpost": bool(np.all(np.isfinite(logpost))),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "stage_counts": stage_counts(sampler.stats),
        "da_efficiency": da_efficiency_report(stage_counts(sampler.stats)),
        "move_report": _move_report(sampler.stats),
        "final_logpost": float(logpost[-1]),
    }


def benchmark_config(config_path: str | Path, *, nlike: int = 100, niter: int = 100, progress: bool = False) -> dict[str, Any]:
    from .config import load_config
    from .run import build_run, proposal_scales

    cfg = load_config(config_path)
    t_build0 = time.perf_counter()
    built = build_run(cfg)
    build_elapsed = time.perf_counter() - t_build0
    x0 = built.pv.x0.copy()

    t0 = time.perf_counter()
    vals = [float(built.target.loglike(x0)) for _ in range(int(nlike))]
    like_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    logpost, state = _run_sampler_loop(built.sampler, x0, int(niter), progress=progress, desc="PTABlox benchmark")
    run_elapsed = time.perf_counter() - t1

    return {
        "mode": "config",
        "config": str(config_path),
        "n_dim": int(x0.size),
        "model_build_seconds": float(build_elapsed),
        "nlike": int(nlike),
        "niter": int(niter),
        "likelihood_elapsed_seconds": float(like_elapsed),
        "likelihood_calls_per_second": float(nlike / like_elapsed) if like_elapsed > 0 else float("inf"),
        "run_elapsed_seconds": float(run_elapsed),
        "seconds_per_iteration": float(run_elapsed / max(1, int(niter))),
        "finite_likelihoods": bool(np.all(np.isfinite(vals))),
        "finite_logpost": bool(np.all(np.isfinite(logpost))),
        "acceptance_by_move": acceptance_by_move(built.sampler.stats),
        "stage_counts": stage_counts(built.sampler.stats),
        "da_efficiency": da_efficiency_report(stage_counts(built.sampler.stats)),
        "move_report": _move_report(built.sampler.stats),
        "proposal_scales": proposal_scales(built.sampler),
        "metadata": built.metadata,
    }
