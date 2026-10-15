from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np

DEFAULT_PAR = "/mnt/data/j0030/J0030+0451/J0030+0451.par"
DEFAULT_TIM = "/mnt/data/j0030/J0030+0451/J0030+0451_all.tim"
DEFAULT_NOISE = "/mnt/data/J0030+0451_noise.json"
DEFAULT_TIMING_PARAMS = ["F0", "F1", "DM", "DM1", "DM2", "PMELONG", "PMELAT", "PX"]

def smoke_j0030(argv: list[str] | None = None) -> None:
    from .backends.libstempo_backend import LibstempoBackend
    from .likelihood.timing_white_model import TimingWhiteModel
    from .priors import uniform_box_logprior
    from .proposals.timing import DerivativeTimingProposal
    from .sampler import BlockedMetropolisWithinGibbs
    from .diagnostics import acceptance_by_move, stage_counts

    ap = argparse.ArgumentParser(description="Run a J0030+0451 nonlinear timing DA-MCMC smoke test")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--params", nargs="+", default=DEFAULT_TIMING_PARAMS)
    ap.add_argument("--niter", type=int, default=25)
    ap.add_argument("--fd-eps", type=float, default=1e-3)
    ap.add_argument("--scale", type=float, default=0.01)
    args = ap.parse_args(argv)

    backend = LibstempoBackend(args.par, args.tim, maxobs=5000)
    names = [p for p in args.params if p in backend.available_fit_parameters()]
    model = TimingWhiteModel.from_backend(backend, names, eps=args.fd_eps)
    prior = uniform_box_logprior(np.ones(len(names)) * 5.0)
    prop = DerivativeTimingProposal(range(len(names)), model.jacobian, model.inv_noise_diag(), prior_sigma=5.0, scale=args.scale)
    sampler = BlockedMetropolisWithinGibbs(model.exact_loglike, prior, rng=np.random.default_rng(1234))
    sampler.add_delayed_acceptance_move("timing_da", prop, model.fast_loglike)
    chain, logp, state = sampler.run(np.zeros(len(names)), args.niter)

    print("loaded", backend.name, "nobs", backend.base_residuals().size, "rms_s", backend.base_residuals().std())
    print("timing_params", names)
    print("jacobian_shape", model.jacobian.shape, "col_norms", np.linalg.norm(model.jacobian, axis=0))
    print("initial_loglike", model.exact_loglike(np.zeros(len(names))))
    print("final_logpost", logp[-1])
    print("final_z", chain[-1])
    print("acceptance_by_move", acceptance_by_move(sampler.stats))
    print("stage_counts", stage_counts(sampler.stats))

def check_enterprise_j0030(argv: list[str] | None = None) -> None:
    import libstempo as T
    from .enterprise.model_builder import (
        build_single_pulsar_rn_pta,
        build_tutorial_single_pulsar_pta,
        tutorial_single_psr_params,
        tutorial_single_psr_lnprior_reference,
    )

    ap = argparse.ArgumentParser(description="Check enterprise J0030 model reconstructions")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--noise", default=DEFAULT_NOISE)
    ap.add_argument("--nfreq", type=int, default=30)
    ap.add_argument("--model", choices=["epta-rn", "tutorial"], default="tutorial")
    ap.add_argument("--reference-loglike", type=float, default=16156.831760396697)
    ap.add_argument("--reference-lnprior", type=float, default=-9.63993858658688)
    args = ap.parse_args(argv)

    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=5000)
    if args.model == "tutorial":
        model = build_tutorial_single_pulsar_pta(
            t2p,
            nfreq=args.nfreq,
            timing_model=True,
            use_svd=False,
            reference_loglike=args.reference_loglike,
            reference_lnprior=args.reference_lnprior,
        )
        params = tutorial_single_psr_params(t2p.name)
        report = model.reference_report(params)
        report["analytic_tutorial_lnprior"] = tutorial_single_psr_lnprior_reference()
        report["note"] = (
            "This matches the uploaded tutorial notebook's five-parameter prior. "
            "A likelihood mismatch means the data realization is different from the notebook realization, "
            "or additional notebook state was not provided."
        )
    else:
        model = build_single_pulsar_rn_pta(
            t2p,
            args.noise,
            nfreq=args.nfreq,
            timing_model=True,
            use_svd=True,
            reference_loglike=args.reference_loglike,
            reference_lnprior=args.reference_lnprior,
        )
        report = model.reference_report({})
        report["note"] = "EPTA backend-selected EFAC+TNEquad+RN constants from noise JSON."
    print(json.dumps(report, indent=2, default=str))


SYNTH_PAR = "/mnt/data/j0030_synthetic/J0030+0451_synthetic_notebook_seed123456.par"
SYNTH_TIM = "/mnt/data/j0030_synthetic/J0030+0451_synthetic_notebook_seed123456.tim"
SYNTH_REF = "/mnt/data/j0030_synthetic/J0030+0451_synthetic_notebook_seed123456_likelihood.json"

def check_synthetic_j0030(argv: list[str] | None = None) -> None:
    """Check the stable synthetic tutorial-style J0030 likelihood."""
    import libstempo as T
    from .enterprise.model_builder import build_tutorial_single_pulsar_pta, tutorial_single_psr_params

    ap = argparse.ArgumentParser(description="Check synthetic tutorial-style J0030 likelihood")
    ap.add_argument("--par", default=SYNTH_PAR)
    ap.add_argument("--tim", default=SYNTH_TIM)
    ap.add_argument("--reference", default=SYNTH_REF)
    ap.add_argument("--nfreq", type=int, default=30)
    args = ap.parse_args(argv)

    ref = json.load(open(args.reference)) if Path(args.reference).exists() else {}
    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=10000)
    model = build_tutorial_single_pulsar_pta(
        t2p,
        nfreq=args.nfreq,
        timing_model=True,
        use_svd=False,
        reference_loglike=ref.get("loglike"),
        reference_lnprior=ref.get("lnprior"),
    )
    params = tutorial_single_psr_params(t2p.name)
    report = model.reference_report(params)
    report["data"] = {"par": args.par, "tim": args.tim, "nobs": int(len(t2p.toas()))}
    print(json.dumps(report, indent=2, default=str))


def run_tutorial_mcmc_j0030(argv: list[str] | None = None) -> None:
    """Run a small exact-enterprise blocked MCMC for the five tutorial parameters."""
    import libstempo as T
    from .enterprise.model_builder import build_tutorial_single_pulsar_pta
    from .enterprise.vector import EnterpriseVectorLogPosterior
    from .parameters import tutorial_single_psr_parameter_vector
    from .proposals.gaussian import GaussianBlockProposal
    from .proposals.slice import ComponentWiseSliceMove
    from .sampler import BlockedMetropolisWithinGibbs
    from .diagnostics import acceptance_by_move, stage_counts, summarize_chain

    ap = argparse.ArgumentParser(description="Run exact-enterprise blocked MCMC for synthetic tutorial J0030")
    ap.add_argument("--par", default=SYNTH_PAR)
    ap.add_argument("--tim", default=SYNTH_TIM)
    ap.add_argument("--reference", default=SYNTH_REF)
    ap.add_argument("--niter", type=int, default=100)
    ap.add_argument("--nfreq", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20260711)
    ap.add_argument("--out", default="/mnt/data/ptablox_dev/SYNTHETIC_TUTORIAL_CHAIN.npz")
    ap.add_argument("--summary", default="/mnt/data/ptablox_dev/SYNTHETIC_TUTORIAL_MCMC_SUMMARY.json")
    ap.add_argument("--use-slice", action="store_true", help="Use scalar slice moves instead of Gaussian block moves")
    args = ap.parse_args(argv)

    ref = json.load(open(args.reference)) if Path(args.reference).exists() else {}
    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=10000)
    model = build_tutorial_single_pulsar_pta(
        t2p,
        nfreq=args.nfreq,
        timing_model=True,
        use_svd=False,
        reference_loglike=ref.get("loglike"),
        reference_lnprior=ref.get("lnprior"),
    )
    pv = tutorial_single_psr_parameter_vector(t2p.name)
    target = EnterpriseVectorLogPosterior(model.pta, pv)
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=np.random.default_rng(args.seed))

    if args.use_slice:
        widths = {
            "white": 0.2,
            "red": 0.15,
            "dm": 0.15,
        }
        for block, idx in pv.blocks().items():
            for i in idx:
                sampler.add_custom_move(f"slice:{pv.names[int(i)]}", ComponentWiseSliceMove(int(i), width=widths.get(block, 0.1)))
    else:
        # Conservative scales for smoke testing rather than efficient production sampling.
        sampler.add_mh_move("white", GaussianBlockProposal(pv.block_indices("white"), np.eye(1), scale=0.03))
        sampler.add_mh_move("red", GaussianBlockProposal(pv.block_indices("red"), np.diag([0.04, 0.04]), scale=1.0))
        sampler.add_mh_move("dm", GaussianBlockProposal(pv.block_indices("dm"), np.diag([0.04, 0.04]), scale=1.0))

    chain, logpost, final = sampler.run(pv.x0, args.niter)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, chain=chain, logpost=logpost, names=np.array(pv.names, dtype=object))
    summary = summarize_chain(chain, logpost)
    summary.update({
        "model": "tutorial_synthetic_j0030",
        "par": args.par,
        "tim": args.tim,
        "niter": args.niter,
        "names": pv.names,
        "x_initial": pv.x0.tolist(),
        "x_final": final.x.tolist(),
        "loglike_initial": float(target.loglike(pv.x0)),
        "lnprior_initial": float(target.logprior(pv.x0)),
        "reference_loglike": ref.get("loglike"),
        "reference_lnprior": ref.get("lnprior"),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "stage_counts": stage_counts(sampler.stats),
        "chain_file": args.out,
    })
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def check_components_j0030(argv: list[str] | None = None) -> None:
    """Build and inspect enterprise-backed ECORR/RN/DM/scattering/SW/expdip components."""
    import libstempo as T
    from .enterprise.components import spec, classify_parameter_name, glitch_timing_parameter_names
    from .enterprise.model_builder import build_component_pulsar_pta
    from .parameters import parameter_vector_from_enterprise

    ap = argparse.ArgumentParser(description="Check enterprise-backed PTABlox component suite on real J0030")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--nfreq", type=int, default=5, help="Small default for smoke checks; use 30 for production")
    ap.add_argument("--include-solar-wind-gp", action="store_true")
    ap.add_argument("--include-ecorr", action="store_true", help="Force enterprise_extensions ECORR. For EPTA J0030 this is usually inactive/invalid because the reference helper targets NANOGrav channelized backends.")
    ap.add_argument("--expdip-tmin", type=float, default=54000.0)
    ap.add_argument("--expdip-tmax", type=float, default=55000.0)
    ap.add_argument("--out", default="/mnt/data/ptablox_dev/COMPONENT_CHECK_J0030.json")
    args = ap.parse_args(argv)

    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=5000)
    comps = [
        spec("timing", use_svd=False),
        spec("white", vary=True, inc_ecorr=bool(args.include_ecorr), gp_ecorr=True, tnequad=False, select="backend"),
        spec("rn", components=args.nfreq),
        spec("dm", components=args.nfreq),
        spec("scattering", components=args.nfreq, gp_kernel="diag", idx=4, name="scattering"),
        spec("solar_wind", include_swgp=bool(args.include_solar_wind_gp), swgp_basis="powerlaw"),
        spec("expdip", tmin=args.expdip_tmin, tmax=args.expdip_tmax, idx=2, sign="negative", name="dmexp_test"),
    ]
    model = build_component_pulsar_pta(t2p, comps, label="j0030_reference_component_suite")
    pv = parameter_vector_from_enterprise(model.pta)
    params0 = pv.to_dict(pv.x0)
    report = {
        "label": model.label,
        "par": args.par,
        "tim": args.tim,
        "nobs": int(len(t2p.toas())),
        "components": [c.kind for c in comps],
        "component_kwargs": [c.kwargs for c in comps],
        "param_names": pv.names,
        "blocks": {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()},
        "block_counts": {k: int(len(idx)) for k, idx in pv.blocks().items()},
        "classified_blocks": {name: classify_parameter_name(name) for name in pv.names},
        "glitch_timing_parameters_found": glitch_timing_parameter_names(t2p),
        "x0": params0,
        "lnprior_x0": model.lnprior(params0),
        "loglike_x0": model.loglike(params0),
        "notes": [
            "ECORR is supported through enterprise_extensions.blocks.white_noise_block. It is not enabled by default in this J0030 smoke check because the supplied EPTA data do not have the NANOGrav channelized backend masks expected by the reference ECORR helper. Use --include-ecorr on NANOGrav-style data.",
            "Glitch is not a standalone enterprise signal in the supplied versions; sample GLITCH-like TEMPO2 parameters via LibstempoBackend if they exist in the parfile.",
        ],
    }
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


def run_components_mcmc_j0030(argv: list[str] | None = None) -> None:
    """Run a short exact-enterprise blocked MCMC over the component-suite parameters."""
    import libstempo as T
    from .enterprise.components import spec
    from .enterprise.model_builder import build_component_pulsar_pta
    from .enterprise.vector import EnterpriseVectorLogPosterior
    from .parameters import parameter_vector_from_enterprise
    from .proposals.gaussian import GaussianBlockProposal
    from .sampler import BlockedMetropolisWithinGibbs
    from .diagnostics import acceptance_by_move, stage_counts, summarize_chain

    ap = argparse.ArgumentParser(description="Run blocked MCMC for enterprise-backed J0030 component suite")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--nfreq", type=int, default=5)
    ap.add_argument("--niter", type=int, default=10)
    ap.add_argument("--seed", type=int, default=314159)
    ap.add_argument("--include-solar-wind-gp", action="store_true")
    ap.add_argument("--include-ecorr", action="store_true")
    ap.add_argument("--out", default="/mnt/data/ptablox_dev/COMPONENT_CHAIN_J0030.npz")
    ap.add_argument("--summary", default="/mnt/data/ptablox_dev/COMPONENT_MCMC_SUMMARY_J0030.json")
    args = ap.parse_args(argv)

    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=5000)
    comps = [
        spec("timing", use_svd=False),
        spec("white", vary=True, inc_ecorr=bool(args.include_ecorr), gp_ecorr=True, tnequad=False, select="backend"),
        spec("rn", components=args.nfreq),
        spec("dm", components=args.nfreq),
        spec("scattering", components=args.nfreq, gp_kernel="diag", idx=4, name="scattering"),
        spec("solar_wind", include_swgp=bool(args.include_solar_wind_gp), swgp_basis="powerlaw"),
        spec("expdip", tmin=54000.0, tmax=55000.0, idx=2, sign="negative", name="dmexp_test"),
    ]
    model = build_component_pulsar_pta(t2p, comps, label="j0030_reference_component_suite_mcmc")
    pv = parameter_vector_from_enterprise(model.pta)
    target = EnterpriseVectorLogPosterior(model.pta, pv)
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=np.random.default_rng(args.seed))

    # Conservative scales: this is a smoke test, not a tuned production run.
    scales = {
        "white": 0.03,
        "ecorr": 0.03,
        "red": 0.08,
        "dm": 0.08,
        "scattering": 0.08,
        "solar_wind": 0.10,
        "expdip": 0.03,
        "other": 0.03,
    }
    for block, idx in pv.blocks().items():
        sampler.add_mh_move(block, GaussianBlockProposal(idx, np.eye(len(idx)), scale=scales.get(block, 0.03)))

    chain, logpost, final = sampler.run(pv.x0, args.niter)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, chain=chain, logpost=logpost, names=np.array(pv.names, dtype=object))
    summary = summarize_chain(chain, logpost)
    summary.update({
        "model": "j0030_reference_component_suite",
        "par": args.par,
        "tim": args.tim,
        "niter": args.niter,
        "nfreq": args.nfreq,
        "names": pv.names,
        "blocks": {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()},
        "x_initial": pv.x0.tolist(),
        "x_final": final.x.tolist(),
        "loglike_initial": float(target.loglike(pv.x0)),
        "lnprior_initial": float(target.logprior(pv.x0)),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "stage_counts": stage_counts(sampler.stats),
        "chain_file": args.out,
    })
    Path(args.summary).write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


def validate_components_j0030(argv: list[str] | None = None) -> None:
    """Run the enterprise-backed component validation matrix on J0030+0451."""
    import libstempo as T
    from .validation import validate_component_matrix, write_validation_report

    ap = argparse.ArgumentParser(description="Run PTABlox enterprise-backed component validation matrix on J0030")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--nfreq", type=int, default=5, help="Fourier modes for validation; use 30 for production-like checks")
    ap.add_argument("--mcmc-niter", type=int, default=3, help="Short MCMC iterations per finite case; set 0 to skip MCMC")
    ap.add_argument("--seed", type=int, default=98765)
    ap.add_argument("--no-ecorr-cases", action="store_true", help="Omit optional ECORR validation cases")
    ap.add_argument("--case", action="append", default=None, help="Restrict to named case; repeatable")
    ap.add_argument("--out", default="/mnt/data/ptablox_dev/VALIDATION_COMPONENT_MATRIX_J0030.json")
    args = ap.parse_args(argv)

    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=5000)
    report = validate_component_matrix(
        t2p,
        nfreq=args.nfreq,
        mcmc_niter=args.mcmc_niter,
        seed=args.seed,
        include_ecorr_cases=not bool(args.no_ecorr_cases),
        case_names=args.case,
    )
    report["par"] = args.par
    report["tim"] = args.tim
    write_validation_report(report, args.out)
    print(json.dumps(report, indent=2, default=str))


def check_nonlinear_timing_j0030(argv: list[str] | None = None) -> None:
    """Check enterprise-backed nonlinear TEMPO2 timing block on J0030."""
    import libstempo as T
    from .enterprise.components import spec
    from .enterprise.model_builder import build_component_pulsar_pta
    from .parameters import parameter_vector_from_enterprise

    ap = argparse.ArgumentParser(description="Check enterprise_extensions nonlinear timing block in PTABlox")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--params", nargs="+", default=["F0", "F1"])
    ap.add_argument("--nfreq", type=int, default=3)
    ap.add_argument("--out", default="/mnt/data/ptablox_dev/NONLINEAR_TIMING_CHECK_J0030.json")
    args = ap.parse_args(argv)

    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=5000)
    available = {str(p) for p in t2p.pars()}
    tmparams = [p for p in args.params if p in available]
    if not tmparams:
        raise SystemExit(f"None of requested timing params are available: {args.params}")
    comps = [
        spec("nonlinear_timing", tmparam_list=tmparams),
        spec("white", vary=True, inc_ecorr=False, tnequad=False, select="backend"),
        spec("rn", components=args.nfreq),
    ]
    model = build_component_pulsar_pta(t2p, comps, keep_t2pulsar=True, label="j0030_nonlinear_timing_check")
    pv = parameter_vector_from_enterprise(model.pta)
    params0 = pv.to_dict(pv.x0)
    ll1 = model.loglike(params0)
    ll2 = model.loglike(params0)
    report = {
        "label": model.label,
        "par": args.par,
        "tim": args.tim,
        "requested_timing_params": args.params,
        "used_timing_params": tmparams,
        "nobs": int(len(t2p.toas())),
        "param_names": pv.names,
        "blocks": {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()},
        "enterprise_params0": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in params0.items()},
        "lnprior_x0": model.lnprior(params0),
        "loglike_x0": ll1,
        "loglike_repeat": ll2,
        "repeat_abs_diff": abs(ll2 - ll1),
        "has_live_t2pulsar": bool(hasattr(model.pulsar, "t2pulsar")),
        "has_tmparams_orig": bool(hasattr(model.pulsar, "tmparams_orig")),
    }
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


def run_nonlinear_timing_da_j0030(argv: list[str] | None = None) -> None:
    """Run delayed-acceptance MCMC over nonlinear timing params in enterprise likelihood."""
    import libstempo as T
    from .enterprise.components import spec
    from .enterprise.model_builder import build_component_pulsar_pta
    from .enterprise.vector import EnterpriseVectorLogPosterior
    from .parameters import parameter_vector_from_enterprise
    from .likelihood.enterprise_fast import QuadraticBlockFastLogLike
    from .proposals.gaussian import GaussianBlockProposal
    from .sampler import BlockedMetropolisWithinGibbs
    from .diagnostics import acceptance_by_move, stage_counts, summarize_chain

    ap = argparse.ArgumentParser(description="Run enterprise-backed nonlinear timing delayed-acceptance MCMC")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--params", nargs="+", default=["F0", "F1"])
    ap.add_argument("--nfreq", type=int, default=3)
    ap.add_argument("--niter", type=int, default=10)
    ap.add_argument("--seed", type=int, default=271828)
    ap.add_argument("--scale", type=float, default=1.0e-3)
    ap.add_argument("--quad-step", type=float, default=1.0e-3)
    ap.add_argument("--out", default="/mnt/data/ptablox_dev/NONLINEAR_TIMING_DA_CHAIN_J0030.npz")
    ap.add_argument("--summary", default="/mnt/data/ptablox_dev/NONLINEAR_TIMING_DA_SUMMARY_J0030.json")
    args = ap.parse_args(argv)

    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=5000)
    available = {str(p) for p in t2p.pars()}
    tmparams = [p for p in args.params if p in available]
    if not tmparams:
        raise SystemExit(f"None of requested timing params are available: {args.params}")
    comps = [
        spec("nonlinear_timing", tmparam_list=tmparams),
        spec("white", vary=True, inc_ecorr=False, tnequad=False, select="backend"),
        spec("rn", components=args.nfreq),
    ]
    model = build_component_pulsar_pta(t2p, comps, keep_t2pulsar=True, label="j0030_nonlinear_timing_da")
    pv = parameter_vector_from_enterprise(model.pta)
    target = EnterpriseVectorLogPosterior(model.pta, pv)
    timing_idx = pv.block_indices("timing")
    fast = QuadraticBlockFastLogLike.from_exact(target.loglike, pv.x0, timing_idx, step=args.quad_step)
    proposal = GaussianBlockProposal(timing_idx, np.eye(len(timing_idx)), scale=args.scale)

    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=np.random.default_rng(args.seed))
    sampler.add_delayed_acceptance_move("timing_da", proposal, fast)
    chain, logpost, final = sampler.run(pv.x0, args.niter)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, chain=chain, logpost=logpost, names=np.array(pv.names, dtype=object))
    summary = summarize_chain(chain, logpost)
    summary.update({
        "model": model.label,
        "par": args.par,
        "tim": args.tim,
        "niter": args.niter,
        "nfreq": args.nfreq,
        "timing_params": tmparams,
        "timing_param_names": [pv.names[int(i)] for i in timing_idx],
        "names": pv.names,
        "blocks": {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()},
        "x_initial": pv.x0.tolist(),
        "x_final": final.x.tolist(),
        "loglike_initial": float(target.loglike(pv.x0)),
        "lnprior_initial": float(target.logprior(pv.x0)),
        "quadratic_fast": fast.report(),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "stage_counts": stage_counts(sampler.stats),
        "chain_file": args.out,
        "caveat": "Stage 1 is a local quadratic surrogate around x0; stage 2 is exact enterprise likelihood.",
    })
    Path(args.summary).write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


def run_full_timing_components_da_j0030(argv: list[str] | None = None) -> None:
    """Run nonlinear timing DA-MCMC with the full enterprise-backed component suite.

    This is the first science-facing run path: enterprise owns the exact
    likelihood; PTABlox owns blocking, delayed acceptance, and diagnostics.
    ECORR is off by default for the uploaded EPTA-style J0030 data bundle.
    """
    import libstempo as T
    from .enterprise.components import full_timing_component_suite
    from .enterprise.model_builder import build_component_pulsar_pta
    from .enterprise.vector import EnterpriseVectorLogPosterior
    from .parameters import parameter_vector_from_enterprise
    from .likelihood.enterprise_fast import QuadraticBlockFastLogLike
    from .proposals.gaussian import GaussianBlockProposal
    from .sampler import BlockedMetropolisWithinGibbs
    from .diagnostics import acceptance_by_move, stage_counts, summarize_chain

    ap = argparse.ArgumentParser(description="Run full PTABlox nonlinear-timing + enterprise-component DA-MCMC on J0030")
    ap.add_argument("--par", default=DEFAULT_PAR)
    ap.add_argument("--tim", default=DEFAULT_TIM)
    ap.add_argument("--params", nargs="+", default=["F0", "F1"], help="Nonlinear TEMPO2 timing parameters to sample")
    ap.add_argument("--nfreq", type=int, default=5, help="Fourier modes for RN/DM/scattering; use 30 for production")
    ap.add_argument("--niter", type=int, default=20)
    ap.add_argument("--seed", type=int, default=314159)
    ap.add_argument("--timing-scale", type=float, default=5.0e-4)
    ap.add_argument("--quad-step", type=float, default=1.0e-3)
    ap.add_argument("--include-ecorr", action="store_true", help="Enable ECORR; usually invalid for this EPTA-style J0030 bundle")
    ap.add_argument("--include-solar-wind-gp", action="store_true")
    ap.add_argument("--no-expdip", action="store_true")
    ap.add_argument("--expdip-tmin", type=float, default=54000.0)
    ap.add_argument("--expdip-tmax", type=float, default=55000.0)
    ap.add_argument("--out", default="/mnt/data/ptablox_dev/FULL_TIMING_COMPONENTS_DA_CHAIN_J0030.npz")
    ap.add_argument("--summary", default="/mnt/data/ptablox_dev/FULL_TIMING_COMPONENTS_DA_SUMMARY_J0030.json")
    args = ap.parse_args(argv)

    t2p = T.tempopulsar(parfile=args.par, timfile=args.tim, maxobs=5000)
    available = {str(p) for p in t2p.pars()}
    tmparams = [p for p in args.params if p in available]
    if not tmparams:
        raise SystemExit(f"None of requested timing params are available: {args.params}")

    comps = full_timing_component_suite(
        timing_params=tmparams,
        nfreq=args.nfreq,
        include_ecorr=bool(args.include_ecorr),
        include_solar_wind_gp=bool(args.include_solar_wind_gp),
        expdip_tmin=args.expdip_tmin,
        expdip_tmax=args.expdip_tmax,
        include_expdip=not bool(args.no_expdip),
    )
    model = build_component_pulsar_pta(t2p, comps, keep_t2pulsar=True, label="j0030_full_timing_component_suite_da")
    pv = parameter_vector_from_enterprise(model.pta)
    target = EnterpriseVectorLogPosterior(model.pta, pv)

    timing_idx = pv.block_indices("timing")
    fast = QuadraticBlockFastLogLike.from_exact(target.loglike, pv.x0, timing_idx, step=args.quad_step)
    timing_prop = GaussianBlockProposal(timing_idx, np.eye(len(timing_idx)), scale=args.timing_scale)

    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=np.random.default_rng(args.seed))
    sampler.add_delayed_acceptance_move("timing_da", timing_prop, fast)

    scales = {
        "white": 0.02,
        "ecorr": 0.02,
        "red": 0.05,
        "dm": 0.05,
        "scattering": 0.05,
        "solar_wind": 0.05,
        "expdip": 0.02,
        "glitch": 5.0e-4,
        "other": 0.02,
    }
    for block, idx in pv.blocks().items():
        if block == "timing" or len(idx) == 0:
            continue
        sampler.add_mh_move(block, GaussianBlockProposal(idx, np.eye(len(idx)), scale=scales.get(block, 0.02)))

    x0 = pv.x0
    lp0 = float(target.logprior(x0))
    ll0 = float(target.loglike(x0)) if np.isfinite(lp0) else float("-inf")
    ll0_repeat = float(target.loglike(x0)) if np.isfinite(lp0) else float("-inf")
    chain, logpost, final = sampler.run(x0, args.niter)

    # Explicit synchronization checks: these catch stale enterprise/libstempo
    # state and stale cached exact likelihoods after mixed DA/MH moves.
    final_lp_recomputed = float(target.logprior(final.x))
    final_ll_recomputed = float(target.loglike(final.x)) if np.isfinite(final_lp_recomputed) else float("-inf")
    final_ll_repeat = float(target.loglike(final.x)) if np.isfinite(final_lp_recomputed) else float("-inf")
    final_cached_ll = float(final.loglike_exact)
    desync_absdiff = abs(final_ll_recomputed - final_cached_ll) if np.isfinite(final_ll_recomputed) and np.isfinite(final_cached_ll) else float("inf")
    repeat_absdiff = abs(final_ll_repeat - final_ll_recomputed) if np.isfinite(final_ll_recomputed) and np.isfinite(final_ll_repeat) else float("inf")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, chain=chain, logpost=logpost, names=np.array(pv.names, dtype=object))
    summary = summarize_chain(chain, logpost)
    summary.update({
        "model": model.label,
        "par": args.par,
        "tim": args.tim,
        "nobs": int(len(t2p.toas())),
        "niter": int(args.niter),
        "nfreq": int(args.nfreq),
        "timing_params": tmparams,
        "include_ecorr": bool(args.include_ecorr),
        "include_solar_wind_gp": bool(args.include_solar_wind_gp),
        "include_expdip": not bool(args.no_expdip),
        "component_kinds": [c.kind for c in comps],
        "component_kwargs": [c.kwargs for c in comps],
        "names": pv.names,
        "blocks": {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()},
        "block_counts": {k: int(len(idx)) for k, idx in pv.blocks().items()},
        "x_initial": x0.tolist(),
        "x_final": final.x.tolist(),
        "initial_lnprior": lp0,
        "initial_loglike": ll0,
        "initial_loglike_repeat": ll0_repeat,
        "initial_repeat_absdiff": abs(ll0_repeat - ll0) if np.isfinite(ll0) and np.isfinite(ll0_repeat) else float("inf"),
        "final_cached_loglike": final_cached_ll,
        "final_recomputed_lnprior": final_lp_recomputed,
        "final_recomputed_loglike": final_ll_recomputed,
        "final_repeat_loglike": final_ll_repeat,
        "final_cached_vs_recomputed_absdiff": desync_absdiff,
        "final_repeat_absdiff": repeat_absdiff,
        "sync_ok": bool(desync_absdiff <= 1.0e-9 and repeat_absdiff <= 1.0e-9),
        "finite_logpost": bool(np.all(np.isfinite(logpost))),
        "quadratic_fast": fast.report(),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "stage_counts": stage_counts(sampler.stats),
        "chain_file": args.out,
        "caveats": [
            "Exact likelihood is enterprise-backed. PTABlox is sampling blocks, not replacing enterprise's likelihood.",
            "Default nfreq=5 is a development/science-smoke setting. Use --nfreq 30 for production-like single-pulsar noise runs.",
            "ECORR is disabled by default for the uploaded EPTA-style J0030 data because enterprise_extensions ECORR expects channelized backend masks.",
            "The timing DA stage-1 surrogate is local around x0; stage 2 is exact enterprise likelihood.",
        ],
    })
    Path(args.summary).write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


def write_default_config(argv: list[str] | None = None) -> None:
    from .config import write_default_j0030_config
    ap = argparse.ArgumentParser(description="Write a default PTABlox J0030 config")
    ap.add_argument("path", nargs="?", default="ptablox_j0030_config.json")
    args = ap.parse_args(argv)
    write_default_j0030_config(args.path)
    print(args.path)


def run_config(argv: list[str] | None = None) -> None:
    import contextlib, io
    from .run import run_config as _run_config
    from .config import write_default_j0030_config
    ap = argparse.ArgumentParser(description="Run PTABlox from a JSON/YAML config")
    ap.add_argument("config", nargs="?", help="Config file. Use --write-default to create one.")
    ap.add_argument("--write-default", action="store_true", help="Write a default J0030 config and exit")
    ap.add_argument("--default-path", default="ptablox_j0030_config.json")
    args = ap.parse_args(argv)
    if args.write_default:
        write_default_j0030_config(args.default_path)
        print(args.default_path)
        return
    if not args.config:
        raise SystemExit("config path is required unless --write-default is used")
    report, captured_out, captured_err = _capture_process_fds(lambda: _run_config(args.config))
    if captured_out:
        report.setdefault('captured_stdout', captured_out)
    if captured_err:
        report.setdefault('captured_stderr', captured_err)
    print(json.dumps(report, indent=2, default=str))


def resume_config(argv: list[str] | None = None) -> None:
    import contextlib, io
    from .run import run_config as _run_config
    ap = argparse.ArgumentParser(description="Resume PTABlox from a checkpoint")
    ap.add_argument("config", help="Original/resolved config file")
    ap.add_argument("checkpoint", help="checkpoint_latest.npz or numbered checkpoint")
    args = ap.parse_args(argv)
    report, captured_out, captured_err = _capture_process_fds(lambda: _run_config(args.config, resume_checkpoint=args.checkpoint))
    if captured_out:
        report.setdefault('captured_stdout', captured_out)
    if captured_err:
        report.setdefault('captured_stderr', captured_err)
    print(json.dumps(report, indent=2, default=str))


def summarize_run(argv: list[str] | None = None) -> None:
    from .run import summarize_run_dir
    ap = argparse.ArgumentParser(description="Summarize a PTABlox run directory")
    ap.add_argument("run_dir")
    ap.add_argument("--burn", type=int, default=None)
    ap.add_argument("--thin", type=int, default=1)
    args = ap.parse_args(argv)
    report = summarize_run_dir(args.run_dir, burn=args.burn, thin=args.thin)
    print(json.dumps(report, indent=2, default=str))


def compare_run(argv: list[str] | None = None) -> None:
    from .run import compare_run_to_baseline
    ap = argparse.ArgumentParser(description="Compare a PTABlox posterior summary to a baseline summary JSON")
    ap.add_argument("run_dir")
    ap.add_argument("baseline")
    ap.add_argument("--tolerance-sigma", type=float, default=0.5)
    args = ap.parse_args(argv)
    report = compare_run_to_baseline(args.run_dir, args.baseline, tolerance_sigma=args.tolerance_sigma)
    print(json.dumps(report, indent=2, default=str))




def _capture_process_fds(func):
    """Capture Python and C/C++ writes to stdout/stderr while func runs."""
    import contextlib
    import io
    import os
    import tempfile
    py_out = io.StringIO(); py_err = io.StringIO()
    with tempfile.TemporaryFile(mode='w+b') as fout, tempfile.TemporaryFile(mode='w+b') as ferr:
        old1 = os.dup(1); old2 = os.dup(2)
        try:
            os.dup2(fout.fileno(), 1)
            os.dup2(ferr.fileno(), 2)
            with contextlib.redirect_stdout(py_out), contextlib.redirect_stderr(py_err):
                result = func()
            try:
                os.fsync(1); os.fsync(2)
            except Exception:
                pass
        finally:
            os.dup2(old1, 1); os.dup2(old2, 2)
            os.close(old1); os.close(old2)
        fout.seek(0); ferr.seek(0)
        c_out = fout.read().decode(errors='replace')
        c_err = ferr.read().decode(errors='replace')
    out = (py_out.getvalue() + c_out).strip()
    err = (py_err.getvalue() + c_err).strip()
    return result, out, err

def _json_status(ok: bool, checks: list[dict], **extra):
    return {"ok": bool(ok), "checks": checks, **extra}


def doctor(argv: list[str] | None = None) -> None:
    """Check PTABlox runtime dependencies and, optionally, one config file."""
    import importlib
    import os
    import sys
    import traceback
    import contextlib
    import io

    from . import __version__

    ap = argparse.ArgumentParser(description="Check PTABlox runtime and optional config/model health")
    ap.add_argument("config", nargs="?", default=None, help="Optional PTABlox config to inspect")
    ap.add_argument("--build-model", action="store_true", help="Build the enterprise model and evaluate x0")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    checks: list[dict] = []

    def add(name: str, ok: bool, **info):
        checks.append({"name": name, "ok": bool(ok), **info})

    add("python", True, version=sys.version)
    add("ptablox", True, version=__version__)

    for modname in ["numpy", "scipy", "enterprise", "enterprise_extensions", "libstempo"]:
        buf = io.StringIO(); err = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                mod = importlib.import_module(modname)
            info = {"file": getattr(mod, "__file__", None), "version": getattr(mod, "__version__", None)}
            if buf.getvalue().strip():
                info["captured_stdout"] = buf.getvalue().strip()
            if err.getvalue().strip():
                info["captured_stderr"] = err.getvalue().strip()
            add(f"import:{modname}", True, **info)
        except Exception as exc:
            add(f"import:{modname}", False, error=f"{type(exc).__name__}: {exc}", captured_stdout=buf.getvalue().strip(), captured_stderr=err.getvalue().strip())

    tempo2 = os.environ.get("TEMPO2")
    add("env:TEMPO2", bool(tempo2), value=tempo2)
    if tempo2:
        pp = Path(tempo2)
        add("path:TEMPO2", pp.exists(), path=str(pp))

    if args.config:
        try:
            from .config import load_config
            cfg = load_config(args.config)
            data = cfg.get("data", {})
            model = cfg.get("model", {})
            run = cfg.get("run", {})
            add("config:load", True, path=args.config)
            for key in ["par", "tim", "noise_json", "freqbins_json"]:
                val = data.get(key)
                if val is None and key == "freqbins_json":
                    add(f"config:data:{key}", True, value=None, note="optional")
                else:
                    add(f"config:data:{key}", bool(val) and Path(str(val)).exists(), value=val)
            add("config:model_kind", bool(model.get("kind")), value=model.get("kind"))
            add("config:outdir", bool(run.get("outdir")), value=run.get("outdir"))
        except Exception as exc:
            add("config:load", False, error=f"{type(exc).__name__}: {exc}")

    if args.config and args.build_model:
        try:
            from .config import load_config
            from .run import build_run
            cfg = load_config(args.config)
            built = build_run(cfg)
            lp = float(built.target.logprior(built.pv.x0))
            ll1 = float(built.target.loglike(built.pv.x0))
            ll2 = float(built.target.loglike(built.pv.x0))
            add("model:build", True, n_dim=len(built.pv.x0), n_params=len(built.pv.names), metadata=built.metadata)
            add("model:x0_logprior_finite", bool(np.isfinite(lp)), value=lp)
            add("model:x0_loglike_finite", bool(np.isfinite(ll1)), value=ll1)
            add("model:loglike_repeat", abs(ll2 - ll1) < 1e-9, first=ll1, second=ll2, absdiff=abs(ll2 - ll1))
        except Exception as exc:
            add("model:build", False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())

    ok = all(c.get("ok", False) for c in checks)
    report = _json_status(ok, checks)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if not ok:
        raise SystemExit(1)


def validate_config(argv: list[str] | None = None) -> None:
    """Build a config, evaluate x0, optionally run a tiny smoke chain."""
    import traceback
    import contextlib
    import io
    from .config import load_config
    from .run import build_run
    from .diagnostics import acceptance_by_move, stage_counts

    ap = argparse.ArgumentParser(description="Validate a PTABlox config without making science claims")
    ap.add_argument("config", help="PTABlox config JSON/YAML")
    ap.add_argument("--smoke-niter", type=int, default=0, help="Run this many sampler iterations after model validation")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    checks: list[dict] = []
    def add(name: str, ok: bool, **info):
        checks.append({"name": name, "ok": bool(ok), **info})

    captured_out = ''; captured_err = ''
    try:
        def _do_validate():
            cfg = load_config(args.config)
            built = build_run(cfg)
            lp = float(built.target.logprior(built.pv.x0))
            ll1 = float(built.target.loglike(built.pv.x0))
            ll2 = float(built.target.loglike(built.pv.x0))
            smoke_payload = None
            if args.smoke_niter > 0:
                chain, logpost, state = built.sampler.run(built.pv.x0, int(args.smoke_niter))
                smoke_payload = (chain, logpost)
            return cfg, built, lp, ll1, ll2, smoke_payload
        (cfg, built, lp, ll1, ll2, smoke_payload), captured_out, captured_err = _capture_process_fds(_do_validate)
        add("config:load", True, path=args.config)
        add("model:build", True, n_dim=len(built.pv.x0), names=built.pv.names, metadata=built.metadata)
        add("x0:logprior_finite", bool(np.isfinite(lp)), value=lp)
        add("x0:loglike_finite", bool(np.isfinite(ll1)), value=ll1)
        add("x0:loglike_repeat", abs(ll2 - ll1) < 1e-9, first=ll1, second=ll2, absdiff=abs(ll2 - ll1))
        if smoke_payload is not None:
            chain, logpost = smoke_payload
            add("smoke:finite_logpost", bool(np.all(np.isfinite(logpost))), niter=int(args.smoke_niter), initial=float(logpost[0]), final=float(logpost[-1]))
            add("smoke:chain_shape", True, shape=list(chain.shape))
            add("smoke:acceptance", True, acceptance_by_move=acceptance_by_move(built.sampler.stats), stage_counts=stage_counts(built.sampler.stats))
        if captured_out:
            add("captured_stdout", True, text=captured_out)
        if captured_err:
            add("captured_stderr", True, text=captured_err)
    except Exception as exc:
        add("exception", False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(), captured_stdout=captured_out, captured_stderr=captured_err)

    ok = all(c.get("ok", False) for c in checks)
    report = _json_status(ok, checks)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if not ok:
        raise SystemExit(1)

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ptablox", description="PTABlox single-pulsar blocked MCMC beta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("write-default-config")
    sub.add_parser("make-config")
    sub.add_parser("doctor")
    sub.add_parser("validate")
    sub.add_parser("run")
    sub.add_parser("resume")
    sub.add_parser("summarize")
    sub.add_parser("compare")
    ns, rest = ap.parse_known_args(argv)
    if ns.cmd == "write-default-config":
        write_default_config(rest)
    elif ns.cmd == "make-config":
        make_config(rest)
    elif ns.cmd == "doctor":
        doctor(rest)
    elif ns.cmd == "validate":
        validate_config(rest)
    elif ns.cmd == "run":
        run_config(rest)
    elif ns.cmd == "resume":
        resume_config(rest)
    elif ns.cmd == "summarize":
        summarize_run(rest)
    elif ns.cmd == "compare":
        compare_run(rest)
    else:
        raise SystemExit(f"unknown command {ns.cmd}")


def _lookup_pulsar_dict_value(path: str | None, pulsar: str):
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    # Support either {"J0030+0451": 10} or {"red_dict": {"J0030+0451": 10}} etc.
    if pulsar in data:
        return data[pulsar]
    for key in ("red_dict", "dm_dict", "chrom_dict"):
        if isinstance(data.get(key), dict) and pulsar in data[key]:
            return data[key][pulsar]
    return None


def make_config(argv: list[str] | None = None) -> None:
    """Write a generic single-pulsar config from par/tim/noise/frequency-bin files."""
    from .config import make_single_pulsar_config, write_config

    ap = argparse.ArgumentParser(description="Create a generic PTABlox single-pulsar config")
    ap.add_argument("--pulsar", required=True, help="Pulsar name, e.g. J0030+0451")
    ap.add_argument("--par", required=True, help="Path to .par file")
    ap.add_argument("--tim", required=True, help="Path to .tim file")
    ap.add_argument("--noise-json", required=True, help="Noise parameter JSON")
    ap.add_argument("--freqbins-json", default=None, help="Combined JSON with red_dict/dm_dict/chrom_dict, or flat {red,dm,chrom}")
    ap.add_argument("--red-dict-json", default=None, help="Separate DR2 red_dict JSON, e.g. {pulsar: nfreq}")
    ap.add_argument("--dm-dict-json", default=None, help="Separate DR2 dm_dict JSON, e.g. {pulsar: nfreq or null}")
    ap.add_argument("--chrom-dict-json", default=None, help="Separate DR2 chrom_dict JSON, e.g. {pulsar: nfreq or null}")
    ap.add_argument("--red", default=None, help="Override red-noise Fourier bins; use 'none' to disable")
    ap.add_argument("--dm", default=None, help="Override DM-GP Fourier bins; use 'none' to disable")
    ap.add_argument("--chrom", default=None, help="Override chromatic/scattering Fourier bins; use 'none' to disable")
    ap.add_argument("--timing-params", nargs="+", default=["F0", "F1"], help="Nonlinear timing params, or one automatic mode: all-fit, all-set, all-with-error")
    ap.add_argument("--niter", type=int, default=10000)
    ap.add_argument("--burn", type=int, default=2000)
    ap.add_argument("--checkpoint-interval", type=int, default=500)
    ap.add_argument("--seed", type=int, default=314159)
    ap.add_argument("--outdir", default=None, help="Run output directory encoded into config")
    ap.add_argument("--out", default="ptablox_single_pulsar.json", help="Config path to write")
    args = ap.parse_args(argv)

    red_value = args.red if args.red is not None else _lookup_pulsar_dict_value(args.red_dict_json, args.pulsar)
    dm_value = args.dm if args.dm is not None else _lookup_pulsar_dict_value(args.dm_dict_json, args.pulsar)
    chrom_value = args.chrom if args.chrom is not None else _lookup_pulsar_dict_value(args.chrom_dict_json, args.pulsar)

    cfg = make_single_pulsar_config(
        pulsar=args.pulsar,
        par=args.par,
        tim=args.tim,
        noise_json=args.noise_json,
        freqbins_json=args.freqbins_json,
        red_nfreq=red_value,
        dm_nfreq=dm_value,
        chrom_nfreq=chrom_value,
        outdir=args.outdir,
        timing_params=args.timing_params,
        niter=args.niter,
        burn=args.burn,
        checkpoint_interval=args.checkpoint_interval,
        seed=args.seed,
    )
    write_config(cfg, args.out)
    print(args.out)


# --- v0.6 generic workflow additions -------------------------------------------------

def _config_component_plan(cfg: dict) -> dict:
    """Return a lightweight, pulsar-agnostic model plan without building enterprise."""
    data = cfg.get("data", {})
    model = cfg.get("model", {})
    comps = model.get("components", {})
    pulsar = data.get("pulsar") or model.get("pulsar") or model.get("label") or "unknown"
    enabled = {}
    for name, val in comps.items():
        if isinstance(val, dict):
            enabled[name] = bool(val.get("enabled", False))
        else:
            enabled[name] = bool(val)
    return {
        "pulsar": pulsar,
        "model_kind": model.get("kind"),
        "label": model.get("label"),
        "frequency_bins": model.get("frequency_bins", {}),
        "enabled_components": enabled,
        "timing_params": (comps.get("nonlinear_timing", {}) or {}).get("params", model.get("timing_params", [])),
    }


def audit_config(argv: list[str] | None = None) -> None:
    """Audit a config and, optionally, the enterprise model it builds.

    This is intentionally lightweight.  It checks file paths, noisefile keys,
    frequency-bin interpretation, component switches, and optionally one exact
    likelihood repeatability check.  It is not a convergence or science-validity
    test.
    """
    import traceback
    from .config import load_config

    ap = argparse.ArgumentParser(description="Audit a PTABlox config and noisefile/frequency-bin interpretation")
    ap.add_argument("config", help="PTABlox config JSON/YAML")
    ap.add_argument("--build-model", action="store_true", help="Also build the enterprise model and evaluate x0 twice")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    checks: list[dict] = []
    def add(name: str, ok: bool, **info):
        checks.append({"name": name, "ok": bool(ok), **info})

    report_extra: dict = {}
    try:
        cfg = load_config(args.config)
        add("config:load", True, path=args.config)
        data = cfg.get("data", {})
        model = cfg.get("model", {})
        plan = _config_component_plan(cfg)
        report_extra["plan"] = plan
        pulsar = str(data.get("pulsar") or model.get("pulsar") or plan.get("pulsar") or "")
        add("config:pulsar_present", bool(pulsar), value=pulsar)
        for key in ["par", "tim", "noise_json"]:
            val = data.get(key)
            add(f"path:{key}", bool(val) and Path(str(val)).exists(), value=val)
        fj = data.get("freqbins_json")
        add("path:freqbins_json", True if not fj else Path(str(fj)).exists(), value=fj, optional=True)

        # Noise key interpretation.
        noise_json = data.get("noise_json")
        if noise_json and Path(str(noise_json)).exists():
            noise = json.loads(Path(str(noise_json)).read_text())
            prefix = f"{pulsar}_" if pulsar else ""
            matching = sorted(k for k in noise if k.startswith(prefix)) if prefix else []
            rn_alias = [k for k in matching if k.endswith("_rn_log10_A") or k.endswith("_rn_gamma")]
            dm_alias = [k for k in matching if "dm" in k.lower()]
            add("noise:load", True, n_keys=len(noise), n_matching_pulsar_keys=len(matching), rn_alias_keys=sorted(rn_alias), dm_like_keys=sorted(dm_alias)[:20])
            add("noise:pulsar_keys_present", len(matching) > 0, pulsar=pulsar)
        else:
            add("noise:load", False, error="noise_json missing or path does not exist")

        # Frequency-bin interpretation from config; make-config already resolves it here.
        fb = model.get("frequency_bins", {})
        add("freqbins:resolved", isinstance(fb, dict), frequency_bins=fb)
        comps = model.get("components", {})
        for c in ["red", "dm", "scattering"]:
            cv = comps.get(c, {}) if isinstance(comps.get(c, {}), dict) else {}
            add(f"component:{c}", True, enabled=bool(cv.get("enabled", False)), nfreq=cv.get("nfreq"))
        add("component:white", True, enabled=bool((comps.get("white", {}) or {}).get("enabled", False)))
        add("component:nonlinear_timing", True, enabled=bool((comps.get("nonlinear_timing", {}) or {}).get("enabled", False)), params=(comps.get("nonlinear_timing", {}) or {}).get("params"))

        if args.build_model:
            try:
                from .run import build_run
                built = build_run(cfg)
                lp = float(built.target.logprior(built.pv.x0))
                ll1 = float(built.target.loglike(built.pv.x0))
                ll2 = float(built.target.loglike(built.pv.x0))
                add("model:build", True, n_dim=len(built.pv.x0), n_params=len(built.pv.names), metadata=built.metadata)
                add("model:x0_logprior_finite", bool(np.isfinite(lp)), value=lp)
                add("model:x0_loglike_finite", bool(np.isfinite(ll1)), value=ll1)
                add("model:loglike_repeat", abs(ll2 - ll1) < 1e-9, first=ll1, second=ll2, absdiff=abs(ll2 - ll1))
            except Exception as exc:
                add("model:build", False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    except Exception as exc:
        add("exception", False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())

    ok = all(c.get("ok", False) for c in checks)
    report = _json_status(ok, checks)
    report.update(report_extra)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if not ok:
        raise SystemExit(1)


# Override the earlier main with the v0.6 command surface.
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ptablox", description="PTABlox single-pulsar blocked MCMC beta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in [
        "write-default-config", "make-config", "doctor", "audit", "validate",
        "run", "resume", "summarize", "compare"
    ]:
        sub.add_parser(cmd)
    ns, rest = ap.parse_known_args(argv)
    if ns.cmd == "write-default-config":
        write_default_config(rest)
    elif ns.cmd == "make-config":
        make_config(rest)
    elif ns.cmd == "doctor":
        doctor(rest)
    elif ns.cmd == "audit":
        audit_config(rest)
    elif ns.cmd == "validate":
        validate_config(rest)
    elif ns.cmd == "run":
        run_config(rest)
    elif ns.cmd == "resume":
        resume_config(rest)
    elif ns.cmd == "summarize":
        summarize_run(rest)
    elif ns.cmd == "compare":
        compare_run(rest)
    else:
        raise SystemExit(f"unknown command {ns.cmd}")

# --- v0.6.1 plotting command -------------------------------------------------------

def plot_run(argv: list[str] | None = None) -> None:
    """Generate monitoring and paper-draft figures from a PTABlox run directory."""
    from .plotting import make_all_plots

    ap = argparse.ArgumentParser(description="Generate PTABlox monitoring and paper-draft plots")
    ap.add_argument("run_dir", help="PTABlox run directory containing chain.npz")
    ap.add_argument("--outdir", default=None, help="Figure output directory; default: RUN_DIR/figures")
    ap.add_argument("--burn", type=int, default=0)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--params", nargs="*", default=None, help="Exact names, substrings, or regexes to select parameters")
    ap.add_argument("--max-trace-params", type=int, default=12)
    ap.add_argument("--max-marginal-params", type=int, default=16)
    ap.add_argument("--max-corner-params", type=int, default=6)
    ap.add_argument("--format", dest="formats", action="append", default=None, help="Output format; repeatable. Default: png and pdf")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args(argv)

    formats = args.formats if args.formats else ["png", "pdf"]
    report = make_all_plots(
        args.run_dir,
        outdir=args.outdir,
        burn=args.burn,
        thin=args.thin,
        params=args.params,
        max_trace_params=args.max_trace_params,
        max_marginal_params=args.max_marginal_params,
        max_corner_params=args.max_corner_params,
        formats=formats,
        dpi=args.dpi,
    )
    print(json.dumps(report, indent=2, default=str))


# Override command surface with v0.6.1 plotting.
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ptablox", description="PTABlox single-pulsar blocked MCMC beta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in [
        "write-default-config", "make-config", "doctor", "audit", "validate",
        "run", "resume", "summarize", "compare", "plot"
    ]:
        sub.add_parser(cmd)
    ns, rest = ap.parse_known_args(argv)
    if ns.cmd == "write-default-config":
        write_default_config(rest)
    elif ns.cmd == "make-config":
        make_config(rest)
    elif ns.cmd == "doctor":
        doctor(rest)
    elif ns.cmd == "audit":
        audit_config(rest)
    elif ns.cmd == "validate":
        validate_config(rest)
    elif ns.cmd == "run":
        run_config(rest)
    elif ns.cmd == "resume":
        resume_config(rest)
    elif ns.cmd == "summarize":
        summarize_run(rest)
    elif ns.cmd == "compare":
        compare_run(rest)
    elif ns.cmd == "plot":
        plot_run(rest)
    else:
        raise SystemExit(f"unknown command {ns.cmd}")

# Override again so subcommand-specific --help is handled by the subcommand parser.
def main(argv: list[str] | None = None) -> None:
    import sys
    if argv is None:
        argv = sys.argv[1:]
    commands = {
        "write-default-config": write_default_config,
        "make-config": make_config,
        "doctor": doctor,
        "audit": audit_config,
        "validate": validate_config,
        "run": run_config,
        "resume": resume_config,
        "summarize": summarize_run,
        "compare": compare_run,
        "plot": plot_run,
    }
    if not argv or argv[0] in {"-h", "--help"}:
        print("PTABlox commands:")
        for name in commands:
            print(f"  {name}")
        print("\nUse `ptablox COMMAND --help` for command-specific help.")
        return
    cmd, rest = argv[0], argv[1:]
    if cmd not in commands:
        raise SystemExit(f"unknown command {cmd!r}. Use `ptablox --help`.")
    commands[cmd](rest)

# --- v0.7.0 harness, benchmark, live monitor, and progress-aware run commands ------

def run_config(argv: list[str] | None = None) -> None:
    from .run import run_config as _run_config
    from .config import write_default_j0030_config
    ap = argparse.ArgumentParser(description="Run PTABlox from a JSON/YAML config")
    ap.add_argument("config", nargs="?", help="Config file. Use --write-default to create one.")
    ap.add_argument("--write-default", action="store_true", help="Write a default J0030 config and exit")
    ap.add_argument("--default-path", default="ptablox_j0030_config.json")
    ap.add_argument("--no-progress", action="store_true", help="Disable live tqdm progress bar")
    ap.add_argument("--capture", action="store_true", help="Capture C/Python stdout/stderr into the final JSON report")
    args = ap.parse_args(argv)
    if args.write_default:
        write_default_j0030_config(args.default_path)
        print(args.default_path)
        return
    if not args.config:
        raise SystemExit("config path is required unless --write-default is used")
    if args.capture:
        report, captured_out, captured_err = _capture_process_fds(lambda: _run_config(args.config, progress=not args.no_progress))
        if captured_out:
            report.setdefault('captured_stdout', captured_out)
        if captured_err:
            report.setdefault('captured_stderr', captured_err)
    else:
        report = _run_config(args.config, progress=not args.no_progress)
    print(json.dumps(report, indent=2, default=str))


def resume_config(argv: list[str] | None = None) -> None:
    from .run import run_config as _run_config
    ap = argparse.ArgumentParser(description="Resume PTABlox from a checkpoint")
    ap.add_argument("config", help="Original/resolved config file")
    ap.add_argument("checkpoint", help="checkpoint_latest.npz or numbered checkpoint")
    ap.add_argument("--no-progress", action="store_true", help="Disable live tqdm progress bar")
    ap.add_argument("--capture", action="store_true", help="Capture C/Python stdout/stderr into the final JSON report")
    args = ap.parse_args(argv)
    if args.capture:
        report, captured_out, captured_err = _capture_process_fds(lambda: _run_config(args.config, resume_checkpoint=args.checkpoint, progress=not args.no_progress))
        if captured_out:
            report.setdefault('captured_stdout', captured_out)
        if captured_err:
            report.setdefault('captured_stderr', captured_err)
    else:
        report = _run_config(args.config, resume_checkpoint=args.checkpoint, progress=not args.no_progress)
    print(json.dumps(report, indent=2, default=str))


def selftest_cmd(argv: list[str] | None = None) -> None:
    from .harness import run_selftest
    ap = argparse.ArgumentParser(description="Run fast PTABlox algorithmic/package self-tests")
    ap.add_argument("--outdir", default="ptablox_selftest", help="Directory for selftest artifacts")
    ap.add_argument("--no-plots", action="store_true", help="Skip plotting smoke test")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)
    report = run_selftest(outdir=args.outdir, include_plots=not args.no_plots)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if not report.get("ok", False):
        raise SystemExit(1)


def benchmark_cmd(argv: list[str] | None = None) -> None:
    from .harness import benchmark_config, benchmark_synthetic
    ap = argparse.ArgumentParser(description="Benchmark PTABlox likelihood and sampler cost")
    ap.add_argument("config", nargs="?", default=None, help="Optional config. Omit for synthetic benchmark.")
    ap.add_argument("--nlike", type=int, default=100)
    ap.add_argument("--niter", type=int, default=100)
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)
    if args.config:
        report = benchmark_config(args.config, nlike=args.nlike, niter=args.niter)
    else:
        report = benchmark_synthetic(nlike=args.nlike, niter=args.niter)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


def monitor_run(argv: list[str] | None = None) -> None:
    from .monitoring import monitor_loop
    ap = argparse.ArgumentParser(description="Generate live monitoring plots from chain.npz or checkpoint_latest.npz")
    ap.add_argument("run_dir")
    ap.add_argument("--outdir", default=None, help="Default: RUN_DIR/live_figures")
    ap.add_argument("--interval", type=float, default=60.0, help="Refresh interval in seconds")
    ap.add_argument("--once", action="store_true", help="Generate one live snapshot and exit")
    ap.add_argument("--stop-when-chain-exists", action="store_true", help="Exit after a completed chain.npz is present")
    ap.add_argument("--burn", type=int, default=0)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--params", nargs="*", default=None)
    ap.add_argument("--format", dest="formats", action="append", default=None)
    ap.add_argument("--dpi", type=int, default=140)
    args = ap.parse_args(argv)
    report = monitor_loop(
        args.run_dir,
        interval=args.interval,
        once=args.once,
        stop_when_chain_exists=args.stop_when_chain_exists,
        outdir=args.outdir,
        burn=args.burn,
        thin=args.thin,
        params=args.params,
        formats=args.formats if args.formats else ("png",),
        dpi=args.dpi,
    )
    print(json.dumps(report, indent=2, default=str))


# Final v0.7.0 command surface.
def main(argv: list[str] | None = None) -> None:
    import sys
    if argv is None:
        argv = sys.argv[1:]
    commands = {
        "write-default-config": write_default_config,
        "make-config": make_config,
        "doctor": doctor,
        "audit": audit_config,
        "validate": validate_config,
        "run": run_config,
        "resume": resume_config,
        "summarize": summarize_run,
        "compare": compare_run,
        "plot": plot_run,
        "monitor": monitor_run,
        "selftest": selftest_cmd,
        "benchmark": benchmark_cmd,
    }
    if not argv or argv[0] in {"-h", "--help"}:
        print("PTABlox commands:")
        for name in commands:
            print(f"  {name}")
        print("\nUse `ptablox COMMAND --help` for command-specific help.")
        return
    cmd, rest = argv[0], argv[1:]
    if cmd not in commands:
        raise SystemExit(f"unknown command {cmd!r}. Use `ptablox --help`.")
    commands[cmd](rest)

# --- v0.8.0 consolidated command fixes -----------------------------------------

def audit_config(argv: list[str] | None = None) -> None:
    """Fail-fast audit with clear path/JSON errors before enterprise build."""
    import traceback
    from .config import load_config

    ap = argparse.ArgumentParser(description="Audit a PTABlox config and noisefile/frequency-bin interpretation")
    ap.add_argument("config", help="PTABlox config JSON/YAML; compact configs are accepted in v0.8")
    ap.add_argument("--build-model", action="store_true", help="Also build the enterprise model and evaluate x0 twice")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    checks: list[dict] = []
    def add(name: str, ok: bool, **info):
        checks.append({"name": name, "ok": bool(ok), **info})

    report_extra: dict = {}
    cfg = None
    fatal = False
    try:
        cfg = load_config(args.config)
        add("config:load", True, path=args.config)
        data = cfg.get("data", {})
        model = cfg.get("model", {})
        plan = _config_component_plan(cfg)
        report_extra["plan"] = plan
        pulsar = str(data.get("pulsar") or model.get("pulsar") or plan.get("pulsar") or "")
        add("config:pulsar_present", bool(pulsar), value=pulsar)
        if not pulsar:
            fatal = True
        for key in ["par", "tim", "noise_json"]:
            val = data.get(key)
            ok = bool(val) and Path(str(val)).exists()
            add(f"path:{key}", ok, value=val)
            if not ok:
                fatal = True
        fj = data.get("freqbins_json")
        ok_fj = True if not fj else Path(str(fj)).exists()
        add("path:freqbins_json", ok_fj, value=fj, optional=True)
        if not ok_fj:
            fatal = True

        noise_json = data.get("noise_json")
        if not fatal and noise_json:
            try:
                noise_text = Path(str(noise_json)).read_text()
                noise = json.loads(noise_text)
                if not isinstance(noise, dict):
                    raise ValueError("noise JSON root is not an object")
                prefix = f"{pulsar}_" if pulsar else ""
                matching = sorted(k for k in noise if str(k).startswith(prefix)) if prefix else []
                rn_alias = [k for k in matching if str(k).endswith("_rn_log10_A") or str(k).endswith("_rn_gamma")]
                dm_alias = [k for k in matching if "dm" in str(k).lower()]
                add("noise:load", True, n_keys=len(noise), n_matching_pulsar_keys=len(matching), rn_alias_keys=sorted(rn_alias), dm_like_keys=sorted(dm_alias)[:20])
                add("noise:pulsar_keys_present", len(matching) > 0, pulsar=pulsar)
            except Exception as exc:
                add("noise:load", False, path=noise_json, error=f"{type(exc).__name__}: {exc}")
                fatal = True

        fb = model.get("frequency_bins", {})
        add("freqbins:resolved", isinstance(fb, dict), frequency_bins=fb)
        comps = model.get("components", {})
        for c in ["red", "dm", "scattering"]:
            cv = comps.get(c, {}) if isinstance(comps.get(c, {}), dict) else {}
            add(f"component:{c}", True, enabled=bool(cv.get("enabled", False)), nfreq=cv.get("nfreq"))
        add("component:white", True, enabled=bool((comps.get("white", {}) or {}).get("enabled", False)))
        add("component:nonlinear_timing", True, enabled=bool((comps.get("nonlinear_timing", {}) or {}).get("enabled", False)), params=(comps.get("nonlinear_timing", {}) or {}).get("params"))

        if fatal:
            add("audit:fail_fast", False, reason="Required path/config/noise checks failed; skipped model build.")
        elif args.build_model:
            try:
                from .run import build_run
                built = build_run(cfg)
                lp = float(built.target.logprior(built.pv.x0))
                ll1 = float(built.target.loglike(built.pv.x0))
                ll2 = float(built.target.loglike(built.pv.x0))
                add("model:build", True, n_dim=len(built.pv.x0), n_params=len(built.pv.names), metadata=built.metadata)
                add("model:x0_logprior_finite", bool(np.isfinite(lp)), value=lp)
                add("model:x0_loglike_finite", bool(np.isfinite(ll1)), value=ll1)
                add("model:loglike_repeat", abs(ll2 - ll1) < 1e-9, first=ll1, second=ll2, absdiff=abs(ll2 - ll1))
            except Exception as exc:
                add("model:build", False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    except Exception as exc:
        add("config:load", False, path=args.config, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())

    ok = all(c.get("ok", False) for c in checks)
    report = _json_status(ok, checks)
    report.update(report_extra)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if not ok:
        raise SystemExit(1)


def run_config(argv: list[str] | None = None) -> None:
    from .run import run_config as _run_config
    from .config import write_default_j0030_config
    ap = argparse.ArgumentParser(description="Run PTABlox from a JSON/YAML config")
    ap.add_argument("config", nargs="?", help="Config file. Use --write-default to create one.")
    ap.add_argument("--write-default", action="store_true", help="Write a default J0030 config and exit")
    ap.add_argument("--default-path", default="ptablox_j0030_config.json")
    ap.add_argument("--no-progress", action="store_true", help="Disable live tqdm progress bar")
    ap.add_argument("--capture", action="store_true", help="Capture C/Python stdout/stderr into the final JSON report")
    args = ap.parse_args(argv)
    if args.write_default:
        write_default_j0030_config(args.default_path)
        print(args.default_path)
        return
    if not args.config:
        raise SystemExit("config path is required unless --write-default is used")
    fn = lambda: _run_config(args.config, progress=not args.no_progress)
    if args.capture:
        report, captured_out, captured_err = _capture_process_fds(fn)
        if captured_out:
            report.setdefault("captured_stdout", captured_out)
        if captured_err:
            report.setdefault("captured_stderr", captured_err)
    else:
        report = fn()
    print(json.dumps(report, indent=2, default=str))


def resume_config(argv: list[str] | None = None) -> None:
    from .run import run_config as _run_config
    ap = argparse.ArgumentParser(description="Resume PTABlox from a checkpoint")
    ap.add_argument("config", help="Original/resolved config file")
    ap.add_argument("checkpoint", help="checkpoint_latest.npz or numbered checkpoint")
    ap.add_argument("--extra", type=int, default=None, help="Run this many additional iterations beyond the checkpoint")
    ap.add_argument("--target-niter", type=int, default=None, help="Resume until this absolute total iteration count")
    ap.add_argument("--no-progress", action="store_true", help="Disable live tqdm progress bar")
    ap.add_argument("--capture", action="store_true", help="Capture C/Python stdout/stderr into the final JSON report")
    args = ap.parse_args(argv)
    if args.extra is not None and args.target_niter is not None:
        raise SystemExit("Use only one of --extra or --target-niter")
    fn = lambda: _run_config(args.config, resume_checkpoint=args.checkpoint, progress=not args.no_progress, extra_niter=args.extra, target_niter=args.target_niter)
    if args.capture:
        report, captured_out, captured_err = _capture_process_fds(fn)
        if captured_out:
            report.setdefault("captured_stdout", captured_out)
        if captured_err:
            report.setdefault("captured_stderr", captured_err)
    else:
        report = fn()
    if report.get("no_op_resume"):
        report.setdefault("message", "Checkpoint already reached the requested target niter. Use --extra N or --target-niter M to continue.")
    print(json.dumps(report, indent=2, default=str))


def benchmark_cmd(argv: list[str] | None = None) -> None:
    from .harness import benchmark_config, benchmark_synthetic
    import sys
    ap = argparse.ArgumentParser(description="Benchmark PTABlox likelihood and sampler cost")
    ap.add_argument("config", nargs="?", default=None, help="Optional config. Omit for synthetic benchmark.")
    ap.add_argument("--nlike", type=int, default=100)
    ap.add_argument("--niter", type=int, default=100)
    ap.add_argument("--no-progress", action="store_true", help="Disable tqdm progress during sampler benchmark")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)
    progress = (not args.no_progress) and bool(getattr(sys.stderr, "isatty", lambda: False)())
    if args.config:
        report = benchmark_config(args.config, nlike=args.nlike, niter=args.niter, progress=progress)
    else:
        report = benchmark_synthetic(nlike=args.nlike, niter=args.niter, progress=progress)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


def plot_run(argv: list[str] | None = None) -> None:
    from .plotting import make_all_plots
    ap = argparse.ArgumentParser(description="Generate PTABlox monitoring and paper-draft plots from a run directory")
    ap.add_argument("run_dir")
    ap.add_argument("--outdir", default=None, help="Default: RUN_DIR/figures")
    ap.add_argument("--burn", type=int, default=0)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--params", nargs="*", default=None, help="Exact names, display aliases, block names, regexes, or substrings. Examples: F0 F1 red timing")
    ap.add_argument("--format", dest="formats", action="append", default=None, help="png/pdf/svg. Repeatable.")
    ap.add_argument("--max-trace-params", type=int, default=12)
    ap.add_argument("--max-marginal-params", type=int, default=16)
    ap.add_argument("--max-corner-params", type=int, default=6)
    ap.add_argument("--no-all-trace-pages", action="store_true", help="Do not emit all-parameter trace pages")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args(argv)
    report = make_all_plots(
        args.run_dir,
        outdir=args.outdir,
        burn=args.burn,
        thin=args.thin,
        params=args.params,
        max_trace_params=args.max_trace_params,
        max_marginal_params=args.max_marginal_params,
        max_corner_params=args.max_corner_params,
        formats=args.formats if args.formats else ("png", "pdf"),
        dpi=args.dpi,
        all_trace_pages=not args.no_all_trace_pages,
    )
    print(json.dumps(report, indent=2, default=str))


def diagnose_cmd(argv: list[str] | None = None) -> None:
    from .diagnose import diagnose_run_dir
    ap = argparse.ArgumentParser(description="Diagnose a completed PTABlox run for burn-in, ESS, acceptance, DA filtering, and metadata problems")
    ap.add_argument("run_dir")
    ap.add_argument("--burn", type=int, default=None)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--ess-warn", type=float, default=100.0)
    ap.add_argument("--ess-fail", type=float, default=50.0)
    ap.add_argument("--out", default=None, help="Default: RUN_DIR/diagnose.json")
    args = ap.parse_args(argv)
    report = diagnose_run_dir(args.run_dir, burn=args.burn, thin=args.thin, ess_warn=args.ess_warn, ess_fail=args.ess_fail)
    out = Path(args.out) if args.out else Path(args.run_dir) / "diagnose.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if report.get("status") == "fail":
        raise SystemExit(2)


def monitor_run(argv: list[str] | None = None) -> None:
    from .monitoring import monitor_loop
    ap = argparse.ArgumentParser(description="Generate live monitoring plots from chain.npz or checkpoint_latest.npz")
    ap.add_argument("run_dir")
    ap.add_argument("--outdir", default=None, help="Default: RUN_DIR/live_figures")
    ap.add_argument("--interval", type=float, default=60.0, help="Refresh interval in seconds")
    ap.add_argument("--once", action="store_true", help="Generate one live snapshot and exit")
    ap.add_argument("--stop-when-chain-exists", action="store_true", help="Exit after a completed chain.npz is present")
    ap.add_argument("--burn", type=int, default=0)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--params", nargs="*", default=None)
    ap.add_argument("--format", dest="formats", action="append", default=None)
    ap.add_argument("--dpi", type=int, default=140)
    args = ap.parse_args(argv)
    report = monitor_loop(
        args.run_dir,
        interval=args.interval,
        once=args.once,
        stop_when_chain_exists=args.stop_when_chain_exists,
        outdir=args.outdir,
        burn=args.burn,
        thin=args.thin,
        params=args.params,
        formats=args.formats if args.formats else ("png",),
        dpi=args.dpi,
    )
    print(json.dumps(report, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    import sys
    if argv is None:
        argv = sys.argv[1:]
    commands = {
        "write-default-config": write_default_config,
        "make-config": make_config,
        "doctor": doctor,
        "audit": audit_config,
        "validate": validate_config,
        "run": run_config,
        "resume": resume_config,
        "summarize": summarize_run,
        "compare": compare_run,
        "plot": plot_run,
        "monitor": monitor_run,
        "diagnose": diagnose_cmd,
        "tune": tune_config,
        "prepare-run": prepare_run_cmd,
        "selftest": selftest_cmd,
        "benchmark": benchmark_cmd,
    }
    if not argv or argv[0] in {"-h", "--help"}:
        print("PTABlox commands:")
        for name in commands:
            print(f"  {name}")
        print("\nUse `ptablox COMMAND --help` for command-specific help.")
        return
    cmd, rest = argv[0], argv[1:]
    if cmd not in commands:
        raise SystemExit(f"unknown command {cmd!r}. Use `ptablox --help`.")
    commands[cmd](rest)


# --- v0.9.2 timing-manifold numerical-stability helpers -----------------------

def _parse_param_scales(items: list[str] | None) -> dict[str, float]:
    """Parse NAME=SCALE CLI entries for timing-manifold scaled coordinates."""
    out: dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"invalid --param-scale {item!r}; expected NAME=SCALE")
        name, value = item.split("=", 1)
        name = name.strip()
        if not name:
            raise SystemExit(f"invalid --param-scale {item!r}; empty name")
        try:
            val = float(value)
        except Exception as exc:
            raise SystemExit(f"invalid --param-scale {item!r}; scale is not numeric") from exc
        if not np.isfinite(val) or val == 0.0:
            raise SystemExit(f"invalid --param-scale {item!r}; scale must be finite and nonzero")
        out[name] = abs(val)
    return out


def _parse_param_eps(items: list[str] | None) -> dict[str, float]:
    """Parse NAME=EPS CLI entries for timing-manifold finite differences."""
    out: dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"invalid --param-eps {item!r}; expected NAME=EPS")
        name, value = item.split("=", 1)
        name = name.strip()
        if not name:
            raise SystemExit(f"invalid --param-eps {item!r}; empty name")
        try:
            val = float(value)
        except Exception as exc:
            raise SystemExit(f"invalid --param-eps {item!r}; eps is not numeric") from exc
        if not np.isfinite(val) or val <= 0.0:
            raise SystemExit(f"invalid --param-eps {item!r}; eps must be finite and positive")
        out[name] = val
    return out



def _parse_float_list(value: str | None, *, default: list[float]) -> list[float]:
    if value is None:
        return list(default)
    out: list[float] = []
    for part in str(value).replace(",", " ").split():
        try:
            x = float(part)
        except Exception as exc:
            raise SystemExit(f"invalid float list entry {part!r}") from exc
        if not np.isfinite(x) or x <= 0.0:
            raise SystemExit(f"invalid trust-region step {part!r}; steps must be finite and positive")
        out.append(float(x))
    if not out:
        raise SystemExit("trust-region step list may not be empty")
    return sorted(set(out))

# --- v0.9.2 timing-manifold backend command surface --------------------------

def timing_manifold_check(argv: list[str] | None = None) -> None:
    """Check the no-fit timing-manifold likelihood on synthetic or libstempo data."""
    import sys
    from . import __version__
    from .timing import ArrayResidualEngine, LibstempoResidualEngine
    from .likelihood.woodbury import WoodburyGPLikelihood
    from .likelihood.timing_manifold import TimingManifoldLikelihood

    ap = argparse.ArgumentParser(description="Check PTABlox timing-manifold likelihood. Synthetic by default; libstempo when --par/--tim are supplied.")
    ap.add_argument("--par", default=None, help="Optional par file for a libstempo no-fit residual check")
    ap.add_argument("--tim", default=None, help="Optional tim file for a libstempo no-fit residual check")
    ap.add_argument("--params", nargs="+", default=["F0", "F1"], help="Timing parameters to use")
    ap.add_argument("--param-scale", action="append", default=[], metavar="NAME=SCALE", help="Override timing coordinate scale, e.g. --param-scale F0=1e-10 --param-scale F1=1e-18")
    ap.add_argument("--param-eps", action="append", default=[], metavar="NAME=EPS", help="Override finite-difference step in scaled coordinates for one parameter, e.g. --param-eps F0=1e-2")
    ap.add_argument("--auto-eps", action="store_true", help="Calibrate per-parameter finite-difference eps until residual changes are numerically visible")
    ap.add_argument("--auto-eps-min-rms", type=float, default=1e-11, help="Minimum RMS residual delta used by --auto-eps")
    ap.add_argument("--auto-eps-max", type=float, default=1.0, help="Maximum scaled finite-difference eps used by --auto-eps")
    ap.add_argument("--auto-eps-growth", type=float, default=10.0, help="Multiplicative eps growth factor used by --auto-eps")
    ap.add_argument("--maxobs", type=int, default=5000)
    ap.add_argument("--eps", type=float, default=None, help="Global finite-difference step in scaled coordinates; by default PTABlox uses parameter-specific registry values")
    ap.add_argument("--test-step", type=float, default=None, help="Manual trust-region test offset in scaled coordinates. If omitted with --strict, PTABlox calibrates the trust region automatically.")
    ap.add_argument("--auto-trust-region", action="store_true", help="Calibrate the largest local timing step whose local-vs-exact log-likelihood error is below threshold")
    ap.add_argument("--trust-steps", default="1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,5e-2", help="Comma/space-separated scaled trust-region step ladder used by --auto-trust-region")
    ap.add_argument("--rank-rtol", type=float, default=1e-12, help="Relative tolerance for timing-metric rank diagnostics")
    ap.add_argument("--max-condition", type=float, default=1e12, help="Maximum condition number used for regularized metric inverse")
    ap.add_argument("--metric-jitter", type=float, default=1e-24, help="Minimum eigenvalue floor for regularized timing metric")
    ap.add_argument("--max-local-loglike-error", type=float, default=1.0, help="Warn/fail threshold for local-vs-exact trust-region log-likelihood error")
    ap.add_argument("--strict", action="store_true", help="Exit nonzero if metric is rank-deficient or trust-region error exceeds threshold")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args(argv)

    if bool(args.par) != bool(args.tim):
        raise SystemExit("Use both --par and --tim, or neither for the synthetic check")

    scale_overrides = _parse_param_scales(args.param_scale)
    eps_overrides = _parse_param_eps(args.param_eps)
    jac_eps = eps_overrides if eps_overrides else args.eps

    if args.par and args.tim:
        engine = LibstempoResidualEngine(args.par, args.tim, args.params, maxobs=args.maxobs, scales=scale_overrides)
        r0 = engine.reference_residuals()
        # This is a backend mechanics check, not a real noise model.  Use a unit
        # diagonal variance scaled from the residual RMS so the metric is finite
        # if the timing columns are numerically identifiable.
        var = max(float(np.var(r0)), 1e-24)
        noise = WoodburyGPLikelihood.diagonal(np.full(r0.size, var))
        mode = "libstempo_no_fit"
    else:
        rng = np.random.default_rng(9090)
        n, d = 32, len(args.params)
        r0 = rng.normal(scale=1e-6, size=n)
        # Use different column norms so rank/conditioning diagnostics are tested
        # even in synthetic mode.
        J = rng.normal(scale=1e-7, size=(n, d))
        engine = ArrayResidualEngine(r0, J, timing_params=list(args.params))
        noise = WoodburyGPLikelihood.diagonal(np.full(n, 1e-12))
        mode = "synthetic"

    auto_eps_report = None
    if args.auto_eps:
        if not hasattr(engine, "calibrate_eps"):
            raise SystemExit("--auto-eps requires an engine with calibrate_eps support")
        jac_eps, auto_eps_report = engine.calibrate_eps(
            initial_eps=jac_eps,
            min_rms_delta_residual=args.auto_eps_min_rms,
            max_eps=args.auto_eps_max,
            growth=args.auto_eps_growth,
        )

    like = TimingManifoldLikelihood(
        engine,
        noise,
        jac_eps=jac_eps,
        rank_rtol=args.rank_rtol,
        max_condition=args.max_condition,
        metric_jitter=args.metric_jitter,
    )
    z0 = np.zeros(like.ndim)
    exact0 = like.exact_loglike(z0)
    local0 = like.local_loglike(z0)

    manual_test_step = args.test_step is not None
    auto_trust = bool(args.auto_trust_region or (args.strict and not manual_test_step))
    trust_region = None
    trust_steps = _parse_float_list(args.trust_steps, default=[1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 5.0e-2])
    if auto_trust:
        trust_region = like.calibrate_trust_region(
            steps=trust_steps,
            max_local_loglike_error=args.max_local_loglike_error,
        )
        if manual_test_step:
            test_step_used = float(args.test_step)
        elif trust_region.get("accepted"):
            test_step_used = float(trust_region["max_step"])
        else:
            test_step_used = float(trust_steps[0])
    else:
        test_step_used = float(args.test_step if args.test_step is not None else 0.05)

    ztest = np.full(like.ndim, float(test_step_used))
    terr = like.trust_region_error(ztest)
    manifold = like.report()
    warnings = []
    if manifold.get("metric_rank_deficient"):
        warnings.append("timing metric is rank-deficient; use parameter scales, fewer parameters, or stronger regularization before metric proposals")
    if float(terr.get("abs_loglike_error", np.inf)) > float(args.max_local_loglike_error):
        warnings.append("local timing approximation exceeds max-local-loglike-error threshold")
    if auto_trust and trust_region is not None and not trust_region.get("accepted"):
        warnings.append("auto trust-region calibration found no accepted local step")
    scale_report = engine.parameter_scale_report() if hasattr(engine, "parameter_scale_report") else None
    ok = bool(np.isfinite(exact0) and np.isfinite(local0))
    if args.strict and warnings:
        ok = False
    report = {
        "ok": ok,
        "version_target": __version__,
        "mode": mode,
        "scope": "timing-manifold/no-fit likelihood mechanics; not a posterior convergence certificate",
        "exact_loglike_anchor": float(exact0),
        "local_loglike_anchor": float(local0),
        "anchor_absdiff": float(abs(exact0 - local0)),
        "trust_region_test": terr,
        "manifold": manifold,
        "parameter_scales": scale_report,
        "settings": {
            "eps": None if args.eps is None else float(args.eps),
            "param_eps": eps_overrides,
            "jac_eps_used": jac_eps,
            "auto_eps": bool(args.auto_eps),
            "auto_eps_min_rms": float(args.auto_eps_min_rms),
            "auto_eps_max": float(args.auto_eps_max),
            "auto_eps_growth": float(args.auto_eps_growth),
            "test_step": None if args.test_step is None else float(args.test_step),
            "test_step_used": float(test_step_used),
            "auto_trust_region": bool(auto_trust),
            "trust_steps": trust_steps,
            "rank_rtol": float(args.rank_rtol),
            "max_condition": float(args.max_condition),
            "metric_jitter": float(args.metric_jitter),
            "max_local_loglike_error": float(args.max_local_loglike_error),
            "strict": bool(args.strict),
        },
        "auto_eps_report": auto_eps_report,
        "trust_region": trust_region,
        "warnings": warnings,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(1)



def tune_config(argv: list[str] | None = None) -> None:
    """Tune proposal scales from diagnostics or short pilot rounds."""
    from .tuning import tune_from_diagnostics_file, tune_with_pilots
    ap = argparse.ArgumentParser(description="Tune PTABlox proposal scales from a failed/short pilot or by running short pilot rounds")
    ap.add_argument("config", help="Input PTABlox config")
    ap.add_argument("--from-diagnostics", default=None, help="Existing diagnostics/diagnose JSON to use without running pilots")
    ap.add_argument("--rounds", type=int, default=2, help="Pilot rounds when --from-diagnostics is omitted")
    ap.add_argument("--niter", type=int, default=1000, help="Iterations per pilot round")
    ap.add_argument("--out", required=True, help="Tuned config path to write")
    ap.add_argument("--report", default=None, help="Tuning JSON report path")
    ap.add_argument("--outdir-root", default=None, help="Directory root for pilot tuning rounds")
    ap.add_argument("--target-low", type=float, default=0.20)
    ap.add_argument("--target-high", type=float, default=0.60)
    ap.add_argument("--min-scale", type=float, default=1e-8)
    ap.add_argument("--max-scale", type=float, default=2.0)
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args(argv)
    if args.from_diagnostics:
        report = tune_from_diagnostics_file(
            args.config,
            args.from_diagnostics,
            out_config=args.out,
            out_report=args.report,
            target_low=args.target_low,
            target_high=args.target_high,
            min_scale=args.min_scale,
            max_scale=args.max_scale,
        )
    else:
        report = tune_with_pilots(
            args.config,
            rounds=args.rounds,
            niter=args.niter,
            out_config=args.out,
            out_report=args.report,
            outdir_root=args.outdir_root,
            target_low=args.target_low,
            target_high=args.target_high,
            min_scale=args.min_scale,
            max_scale=args.max_scale,
            progress=not args.no_progress,
        )
    print(json.dumps(report, indent=2, default=str))



def prepare_run_cmd(argv: list[str] | None = None) -> None:
    """Self-tune proposal mechanics with short pilots and write a ready config."""
    from .tuning import prepare_run_with_pilots
    ap = argparse.ArgumentParser(description="Prepare a PTABlox run by self-tuning proposal scales with short pilot rounds")
    ap.add_argument("config", help="Input PTABlox config")
    ap.add_argument("--out", required=True, help="Prepared/tuned config path to write")
    ap.add_argument("--report", default=None, help="Self-tuning JSON report path")
    ap.add_argument("--rounds", type=int, default=5, help="Maximum pilot tuning rounds")
    ap.add_argument("--pilot-niter", type=int, default=1000, help="Iterations per pilot round")
    ap.add_argument("--outdir-root", default=None, help="Directory root for pilot tuning round outputs")
    ap.add_argument("--final-outdir", default=None, help="Run directory to put into the prepared config")
    ap.add_argument("--final-name", default=None, help="Run name to put into the prepared config")
    ap.add_argument("--final-niter", type=int, default=None, help="Production niter to put into the prepared config")
    ap.add_argument("--final-burn", type=int, default=None, help="Production burn to put into the prepared config")
    ap.add_argument("--target-low", type=float, default=0.20, help="Lower acceptable move acceptance for pilot mechanics")
    ap.add_argument("--target-high", type=float, default=0.60, help="Upper acceptable move acceptance for pilot mechanics")
    ap.add_argument("--target-stage1-min", type=float, default=0.10, help="Minimum delayed-acceptance stage-1 rejection fraction when DA is active")
    ap.add_argument("--min-scale", type=float, default=1e-8)
    ap.add_argument("--max-scale", type=float, default=2.0)
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--no-stop-when-ready", action="store_true", help="Run all rounds even if acceptance targets are reached early")
    ap.add_argument("--clean-round-dirs", action="store_true", help="Delete stale pilot round directories before running each round")
    args = ap.parse_args(argv)
    report = prepare_run_with_pilots(
        args.config,
        rounds=args.rounds,
        pilot_niter=args.pilot_niter,
        out_config=args.out,
        out_report=args.report,
        outdir_root=args.outdir_root,
        final_outdir=args.final_outdir,
        final_name=args.final_name,
        final_niter=args.final_niter,
        final_burn=args.final_burn,
        target_low=args.target_low,
        target_high=args.target_high,
        target_stage1_min=args.target_stage1_min,
        min_scale=args.min_scale,
        max_scale=args.max_scale,
        progress=not args.no_progress,
        stop_when_ready=not args.no_stop_when_ready,
        clean_round_dirs=args.clean_round_dirs,
    )
    print(json.dumps(report, indent=2, default=str))
    if not report.get("accepted"):
        raise SystemExit(2)



def custom_backend_benchmark_cmd(argv: list[str] | None = None) -> None:
    """Benchmark the custom Woodbury/timing-manifold backend on synthetic PTA-sized data."""
    from .custom_backend import synthetic_backend_benchmark
    ap = argparse.ArgumentParser(description="Benchmark custom PTABlox Woodbury/timing-manifold backend on synthetic PTA-sized data")
    ap.add_argument("--nobs", type=int, default=3347)
    ap.add_argument("--nfreq", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    report = synthetic_backend_benchmark(nobs=args.nobs, nfreq=args.nfreq, n_eval=args.n_eval, seed=args.seed, out=args.out)
    print(json.dumps(report, indent=2, default=str))


def woodbury_check_cmd(argv: list[str] | None = None) -> None:
    """Check custom Woodbury likelihood against a dense covariance calculation."""
    from .custom_backend import woodbury_parity_check
    ap = argparse.ArgumentParser(description="Check PTABlox Woodbury likelihood against dense Gaussian covariance math")
    ap.add_argument("--nobs", type=int, default=128)
    ap.add_argument("--ncoeff", type=int, default=12)
    ap.add_argument("--seed", type=int, default=5678)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    report = woodbury_parity_check(nobs=args.nobs, ncoeff=args.ncoeff, seed=args.seed, out=args.out)
    print(json.dumps(report, indent=2, default=str))
    if not report.get("ok"):
        raise SystemExit(1)


def evidence_laplace_cmd(argv: list[str] | None = None) -> None:
    """Approximate evidence from an existing run directory via Laplace's method."""
    from .evidence import laplace_evidence_from_run
    ap = argparse.ArgumentParser(description="Approximate log evidence from an existing PTABlox chain using Laplace's method")
    ap.add_argument("run_dir")
    ap.add_argument("--burn", type=int, default=None)
    ap.add_argument("--thin", type=int, default=1)
    ap.add_argument("--max-params", type=int, default=None, help="Optional highest-variance parameter subset for a cheap diagnostic")
    ap.add_argument("--jitter", type=float, default=1e-12)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    report = laplace_evidence_from_run(args.run_dir, burn=args.burn, thin=args.thin, max_params=args.max_params, jitter=args.jitter, out=args.out)
    print(json.dumps(report, indent=2, default=str))


def evidence_ti_cmd(argv: list[str] | None = None) -> None:
    """Estimate evidence with thermodynamic integration over tempered chains."""
    from .evidence import thermodynamic_integration_config, beta_grid
    ap = argparse.ArgumentParser(description="Estimate log evidence with thermodynamic integration using exact PTABlox model evaluations")
    ap.add_argument("config")
    ap.add_argument("--n-beta", type=int, default=12)
    ap.add_argument("--beta-grid", choices=["geometric", "linear", "sqrt"], default="geometric")
    ap.add_argument("--betas", default=None, help="Comma-separated beta list; 0 and 1 are added if absent")
    ap.add_argument("--niter", type=int, default=2000)
    ap.add_argument("--burn", type=int, default=None)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default="evidence_ti.json")
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args(argv)
    betas = None
    if args.betas:
        betas = [float(x) for x in str(args.betas).replace(";", ",").split(",") if x.strip()]
    report = thermodynamic_integration_config(
        args.config,
        betas=betas,
        n_beta=args.n_beta,
        beta_grid_kind=args.beta_grid,
        niter=args.niter,
        burn=args.burn,
        seed=args.seed,
        out=args.out,
        progress=args.progress,
    )
    print(json.dumps(report, indent=2, default=str))


def evidence_check_cmd(argv: list[str] | None = None) -> None:
    """Run a deterministic synthetic smoke check for evidence utilities."""
    from .evidence import synthetic_evidence_check
    ap = argparse.ArgumentParser(description="Run a synthetic smoke check of PTABlox evidence utilities")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    report = synthetic_evidence_check(out=args.out)
    print(json.dumps(report, indent=2, default=str))
    if not report.get("ok"):
        raise SystemExit(1)


def fast_backend_check_cmd(argv: list[str] | None = None) -> None:
    """Run a synthetic smoke check of the v0.11 fast sampler backend."""
    from .custom_backend import fast_backend_synthetic_check
    ap = argparse.ArgumentParser(description="Smoke-check the v0.11 fast single-pulsar Woodbury sampler backend on synthetic data")
    ap.add_argument("--nobs", type=int, default=256)
    ap.add_argument("--nfreq", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    report = fast_backend_synthetic_check(nobs=args.nobs, nfreq=args.nfreq, seed=args.seed, out=args.out)
    print(json.dumps(report, indent=2, default=str))
    if not report.get("ok"):
        raise SystemExit(1)


def fast_backend_parity_cmd(argv: list[str] | None = None) -> None:
    """Compare fast backend log likelihood to enterprise for a config."""
    from .custom_backend import fast_backend_parity_config
    ap = argparse.ArgumentParser(description="Compare v0.11 fast single-pulsar backend against enterprise log likelihood for a supported config")
    ap.add_argument("config")
    ap.add_argument("--n-draws", type=int, default=0, help="Additional local prior draws to compare after x0")
    ap.add_argument("--seed", type=int, default=202611)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-fail", action="store_true", help="Write report without nonzero exit on parity failure")
    args = ap.parse_args(argv)
    report = fast_backend_parity_config(args.config, n_draws=args.n_draws, seed=args.seed, out=args.out)
    print(json.dumps(report, indent=2, default=str))
    if not report.get("ok") and not args.allow_fail:
        raise SystemExit(1)


def fast_backend_debug_parity_cmd(argv: list[str] | None = None) -> None:
    """Layer-by-layer debug report for fast-vs-enterprise parity failures."""
    from .custom_backend import fast_backend_debug_parity_config
    ap = argparse.ArgumentParser(description="Debug v0.11 fast single-pulsar backend parity layer by layer")
    ap.add_argument("config")
    ap.add_argument("--n-draws", type=int, default=3, help="Additional random local draws after targeted one-parameter perturbations")
    ap.add_argument("--seed", type=int, default=202611)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-fail", action="store_true", help="Write report without nonzero exit on debug parity failure")
    args = ap.parse_args(argv)
    report = fast_backend_debug_parity_config(args.config, n_draws=args.n_draws, seed=args.seed, out=args.out)
    print(json.dumps(report, indent=2, default=str))
    if not report.get("ok") and not args.allow_fail:
        raise SystemExit(1)

# Final v0.11.1 command surface.
def main(argv: list[str] | None = None) -> None:
    import sys
    if argv is None:
        argv = sys.argv[1:]
    commands = {
        "write-default-config": write_default_config,
        "make-config": make_config,
        "doctor": doctor,
        "audit": audit_config,
        "validate": validate_config,
        "run": run_config,
        "resume": resume_config,
        "summarize": summarize_run,
        "compare": compare_run,
        "plot": plot_run,
        "monitor": monitor_run,
        "diagnose": diagnose_cmd,
        "tune": tune_config,
        "prepare-run": prepare_run_cmd,
        "selftest": selftest_cmd,
        "benchmark": benchmark_cmd,
        "timing-manifold-check": timing_manifold_check,
        "custom-backend-benchmark": custom_backend_benchmark_cmd,
        "fast-backend-check": fast_backend_check_cmd,
        "fast-backend-parity": fast_backend_parity_cmd,
        "fast-backend-debug-parity": fast_backend_debug_parity_cmd,
        "woodbury-check": woodbury_check_cmd,
        "evidence-laplace": evidence_laplace_cmd,
        "evidence-ti": evidence_ti_cmd,
        "evidence-check": evidence_check_cmd,
    }
    if not argv or argv[0] in {"-h", "--help"}:
        print("PTABlox commands:")
        for name in commands:
            print(f"  {name}")
        print("\nUse `ptablox COMMAND --help` for command-specific help.")
        return
    cmd, rest = argv[0], argv[1:]
    if cmd not in commands:
        raise SystemExit(f"unknown command {cmd!r}. Use `ptablox --help`.")
    commands[cmd](rest)


if __name__ == "__main__":
    main()
