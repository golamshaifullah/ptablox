from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json
import math
import time

import numpy as np

from .enterprise.components import ComponentSpec, spec, classify_parameter_name, glitch_timing_parameter_names
from .enterprise.model_builder import build_component_pulsar_pta
from .enterprise.vector import EnterpriseVectorLogPosterior
from .parameters import parameter_vector_from_enterprise
from .proposals.gaussian import GaussianBlockProposal
from .sampler import BlockedMetropolisWithinGibbs
from .diagnostics import acceptance_by_move, stage_counts, summarize_chain


@dataclass(frozen=True)
class ValidationCase:
    """One enterprise-backed component-validation case."""

    name: str
    components: tuple[ComponentSpec, ...]
    required: bool = True
    description: str = ""


def default_validation_cases(*, nfreq: int = 5, include_ecorr_cases: bool = True) -> list[ValidationCase]:
    """Return the standard J0030 single-pulsar validation matrix.

    The cases are intentionally small (`nfreq=5` by default) so they test wiring
    and sampler mechanics quickly. Production runs should rebuild the same cases
    with `nfreq=30` or the intended analysis settings.
    """
    timing = spec("timing", use_svd=False)
    white = spec("white", vary=True, inc_ecorr=False, gp_ecorr=True, tnequad=False, select="backend")
    white_ecorr = spec("white", vary=True, inc_ecorr=True, gp_ecorr=True, tnequad=False, select="backend")
    rn = spec("rn", components=nfreq)
    dm = spec("dm", components=nfreq)
    scattering = spec("scattering", components=nfreq, gp_kernel="diag", idx=4, name="scattering")
    solar = spec("solar_wind", include_swgp=False)
    solar_gp = spec("solar_wind", include_swgp=True, swgp_basis="powerlaw")
    expdip = spec("expdip", tmin=54000.0, tmax=55000.0, idx=2, sign="negative", name="dmexp_test")

    cases = [
        ValidationCase("white", (timing, white), True, "Timing model plus backend-selected EFAC/EQUAD-style white-noise terms."),
        ValidationCase("rn", (timing, white, rn), True, "White noise plus achromatic red-noise GP."),
        ValidationCase("dm", (timing, white, dm), True, "White noise plus chromatic DM GP."),
        ValidationCase("scattering", (timing, white, scattering), True, "White noise plus chromatic/scattering GP with idx=4."),
        ValidationCase("solar_wind", (timing, white, solar), True, "White noise plus deterministic solar-wind parameter."),
        ValidationCase("solar_wind_gp", (timing, white, solar_gp), True, "White noise plus deterministic solar wind and solar-wind GP."),
        ValidationCase("expdip", (timing, white, expdip), True, "White noise plus deterministic exponential chromatic dip."),
        ValidationCase("combined", (timing, white, rn, dm, scattering, solar, expdip), True, "Combined no-ECORR component suite."),
    ]
    if include_ecorr_cases:
        # ECORR is data-layout dependent. Keep it in the matrix, but do not make
        # the J0030 EPTA-style validation fail if the reference helper cannot
        # find appropriate channelized backend masks.
        cases.insert(1, ValidationCase("ecorr", (timing, white_ecorr), False, "White noise plus ECORR/gp_ecorr. Optional for this J0030 data bundle."))
        cases.append(ValidationCase("combined_ecorr", (timing, white_ecorr, rn, dm, scattering, solar, expdip), False, "Combined suite with ECORR enabled. Optional for this J0030 data bundle."))
    return cases


def _component_summary(components: Iterable[ComponentSpec]) -> list[dict[str, Any]]:
    return [{"kind": c.kind, "kwargs": dict(c.kwargs)} for c in components]


def _is_close(a: float, b: float, *, atol: float = 1.0e-9, rtol: float = 1.0e-12) -> bool:
    if not (math.isfinite(float(a)) and math.isfinite(float(b))):
        return False
    return abs(float(a) - float(b)) <= max(atol, rtol * max(abs(float(a)), abs(float(b))))


def _run_short_mcmc(model, pv, *, niter: int, seed: int, case_name: str) -> dict[str, Any]:
    target = EnterpriseVectorLogPosterior(model.pta, pv)
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=np.random.default_rng(seed))
    scales = {
        "white": 0.03,
        "ecorr": 0.03,
        "red": 0.06,
        "dm": 0.06,
        "scattering": 0.06,
        "solar_wind": 0.08,
        "expdip": 0.03,
        "other": 0.03,
    }
    for block, idx in pv.blocks().items():
        if len(idx) == 0:
            continue
        sampler.add_mh_move(f"{case_name}:{block}", GaussianBlockProposal(idx, np.eye(len(idx)), scale=scales.get(block, 0.03)))
    chain, logpost, final = sampler.run(pv.x0, niter)
    summary = summarize_chain(chain, logpost)
    summary.update(
        {
            "acceptance_by_move": acceptance_by_move(sampler.stats),
            "stage_counts": stage_counts(sampler.stats),
            "x_final": final.x.tolist(),
            "finite_logpost": bool(np.all(np.isfinite(logpost))),
        }
    )
    return summary


def validate_component_case(
    t2pulsar,
    case: ValidationCase,
    *,
    mcmc_niter: int = 0,
    seed: int = 12345,
    deterministic_atol: float = 1.0e-9,
) -> dict[str, Any]:
    """Build/evaluate one validation case and return a serializable report."""
    started = time.perf_counter()
    out: dict[str, Any] = {
        "case": case.name,
        "required": bool(case.required),
        "description": case.description,
        "components": _component_summary(case.components),
        "status": "unknown",
        "ok": False,
    }
    try:
        model = build_component_pulsar_pta(t2pulsar, case.components, label=f"validation:{case.name}")
        pv = parameter_vector_from_enterprise(model.pta)
        params0 = pv.to_dict(pv.x0)
        lnprior1 = model.lnprior(params0)
        loglike1 = model.loglike(params0)
        loglike2 = model.loglike(params0)
        deterministic = _is_close(loglike1, loglike2, atol=deterministic_atol)
        finite = bool(np.isfinite(lnprior1) and np.isfinite(loglike1) and np.isfinite(loglike2))
        blocks = {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()}
        out.update(
            {
                "status": "passed" if (finite and deterministic) else "failed",
                "ok": bool(finite and deterministic),
                "n_params": int(len(pv)),
                "param_names": pv.names,
                "blocks": blocks,
                "block_counts": {k: int(len(v)) for k, v in blocks.items()},
                "classified_blocks": {name: classify_parameter_name(name) for name in pv.names},
                "x0": params0,
                "lnprior_x0": float(lnprior1),
                "loglike_x0": float(loglike1),
                "loglike_repeat_x0": float(loglike2),
                "loglike_repeat_absdiff": float(abs(loglike1 - loglike2)),
                "finite": finite,
                "deterministic": deterministic,
            }
        )
        if mcmc_niter > 0 and finite:
            out["mcmc"] = _run_short_mcmc(model, pv, niter=mcmc_niter, seed=seed, case_name=case.name)
            if not out["mcmc"]["finite_logpost"]:
                out["status"] = "failed"
                out["ok"] = False
    except Exception as exc:  # noqa: BLE001 - validation should report failures, not crash the whole suite.
        out.update(
            {
                "status": "failed" if case.required else "skipped_or_failed_optional",
                "ok": False if case.required else True,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
    finally:
        out["runtime_sec"] = float(time.perf_counter() - started)
    return out


def validate_component_matrix(
    t2pulsar,
    *,
    nfreq: int = 5,
    mcmc_niter: int = 0,
    seed: int = 12345,
    include_ecorr_cases: bool = True,
    case_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run the standard component-validation matrix on a libstempo pulsar."""
    cases = default_validation_cases(nfreq=nfreq, include_ecorr_cases=include_ecorr_cases)
    if case_names:
        wanted = set(case_names)
        cases = [c for c in cases if c.name in wanted]
    started = time.perf_counter()
    case_reports = [validate_component_case(t2pulsar, c, mcmc_niter=mcmc_niter, seed=seed + i) for i, c in enumerate(cases)]
    required = [r for r in case_reports if r.get("required")]
    optional = [r for r in case_reports if not r.get("required")]
    required_failed = [r["case"] for r in required if not r.get("ok")]
    optional_failed = [r["case"] for r in optional if not r.get("ok")]
    return {
        "validation": "enterprise_component_matrix",
        "pulsar": str(getattr(t2pulsar, "name", "unknown")),
        "nobs": int(len(t2pulsar.toas())) if hasattr(t2pulsar, "toas") else None,
        "nfreq": int(nfreq),
        "mcmc_niter": int(mcmc_niter),
        "seed": int(seed),
        "glitch_timing_parameters_found": glitch_timing_parameter_names(t2pulsar),
        "n_cases": len(case_reports),
        "n_required": len(required),
        "n_optional": len(optional),
        "required_failed": required_failed,
        "optional_failed": optional_failed,
        "ok": len(required_failed) == 0,
        "runtime_sec": float(time.perf_counter() - started),
        "cases": case_reports,
    }


def write_validation_report(report: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str))
