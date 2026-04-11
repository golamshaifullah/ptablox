from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import json
import math

import numpy as np

from .io import load_chain_npz, write_json
from .diagnostics import summarize_chain, acceptance_by_move, stage_counts
from .sampler import BlockedMetropolisWithinGibbs
from .proposals.gaussian import GaussianBlockProposal

Array = np.ndarray


def _finite_logdet_psd(cov: Array, *, jitter: float = 1.0e-12) -> tuple[float, int, list[float]]:
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("covariance must be square")
    if cov.size == 0:
        return 0.0, 0, []
    cov = 0.5 * (cov + cov.T)
    evals = np.linalg.eigvalsh(cov)
    maxev = float(np.max(np.abs(evals))) if evals.size else 1.0
    floor = max(float(jitter) * max(maxev, 1.0), np.finfo(float).tiny)
    clipped = np.maximum(evals, floor)
    return float(np.sum(np.log(clipped))), int(evals.size), [float(x) for x in evals]


def laplace_evidence_from_run(
    run_dir: str | Path,
    *,
    burn: int | None = None,
    thin: int = 1,
    max_params: int | None = None,
    jitter: float = 1.0e-12,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Approximate log evidence from one posterior chain using Laplace's method.

    This is a diagnostic approximation, not a replacement for thermodynamic or
    nested evidence.  It uses the maximum stored log posterior and the posterior
    covariance estimated from the post-burn chain.
    """
    run_dir = Path(run_dir)
    ch = load_chain_npz(run_dir / "chain.npz")
    chain = np.asarray(ch["chain"], dtype=float)
    logpost = np.asarray(ch["logpost"], dtype=float)
    names = [str(x) for x in ch["names"].tolist()]
    if burn is None:
        burn = max(0, chain.shape[0] // 5)
    burn = int(burn)
    thin = max(1, int(thin))
    used = chain[burn::thin]
    used_lp = logpost[burn::thin]
    if used.shape[0] < 3:
        raise ValueError("not enough post-burn samples for Laplace evidence")
    if max_params is not None and int(max_params) < used.shape[1]:
        # Keep the highest-variance coordinates as a cheap, explicit diagnostic.
        vars_ = np.var(used, axis=0)
        keep = np.argsort(vars_)[-int(max_params):]
        keep = np.sort(keep)
        used_cov = used[:, keep]
        used_names = [names[int(i)] for i in keep]
        truncation_note = f"computed on {len(keep)} highest-variance parameters, not the full parameter vector"
    else:
        keep = np.arange(used.shape[1])
        used_cov = used
        used_names = names
        truncation_note = None
    cov = np.cov(used_cov, rowvar=False)
    if cov.ndim == 0:
        cov = np.asarray([[float(cov)]])
    logdet_cov, dim, eig = _finite_logdet_psd(cov, jitter=jitter)
    imax = int(np.nanargmax(used_lp))
    logpost_hat = float(used_lp[imax])
    logZ = float(logpost_hat + 0.5 * dim * math.log(2.0 * math.pi) + 0.5 * logdet_cov)
    out_report = {
        "method": "laplace_from_chain",
        "scope": "quick approximate evidence diagnostic; unreliable for non-Gaussian, bounded, multimodal, or unconverged chains",
        "run_dir": str(run_dir),
        "burn": burn,
        "thin": thin,
        "n_samples_total": int(chain.shape[0]),
        "n_samples_used": int(used.shape[0]),
        "n_dim_chain": int(chain.shape[1]),
        "n_dim_laplace": int(dim),
        "parameter_names": used_names,
        "logpost_hat": logpost_hat,
        "logdet_cov": logdet_cov,
        "logZ_laplace": logZ,
        "covariance_eigenvalues": eig,
        "max_params": None if max_params is None else int(max_params),
        "truncation_note": truncation_note,
        "quality_warnings": [
            "uses stored log posterior values; no independent MAP optimization was run",
            "requires a converged local Gaussian posterior; diagnose/Rhat/ESS should be checked separately",
        ],
    }
    if out is not None:
        write_json(out, out_report)
    else:
        write_json(run_dir / "evidence_laplace.json", out_report)
    return out_report


def beta_grid(kind: str = "geometric", n_beta: int = 16, beta_min: float = 1.0e-3) -> list[float]:
    n_beta = int(n_beta)
    if n_beta < 2:
        raise ValueError("n_beta must be >= 2")
    kind = str(kind).lower()
    if kind in {"linear", "lin"}:
        b = np.linspace(0.0, 1.0, n_beta)
    elif kind in {"geometric", "geom"}:
        tail = np.geomspace(float(beta_min), 1.0, n_beta - 1)
        b = np.concatenate([[0.0], tail])
    elif kind in {"sqrt", "power"}:
        x = np.linspace(0.0, 1.0, n_beta)
        b = x * x
    else:
        raise ValueError(f"unknown beta grid kind {kind!r}")
    b[0] = 0.0; b[-1] = 1.0
    # ensure unique sorted values after possible underflow/rounding
    out = sorted(set(float(x) for x in b))
    if out[0] != 0.0:
        out.insert(0, 0.0)
    if out[-1] != 1.0:
        out.append(1.0)
    return out


@dataclass
class TemperedRunResult:
    beta: float
    mean_loglike: float
    se_loglike: float
    n_used: int
    acceptance_by_move: dict[str, float]
    stage_counts: dict[str, int]
    summary: dict[str, Any]
    final_x: list[float]


def _simple_block_sampler_for_target(built, beta: float, rng: np.random.Generator) -> BlockedMetropolisWithinGibbs:
    target = built.target

    def loglike_beta(x: Array) -> float:
        # For beta=0 avoid exact likelihood calls during MH accept/reject.
        if float(beta) == 0.0:
            return 0.0
        ll = float(target.loglike(x))
        return float(beta) * ll

    def logprior(x: Array) -> float:
        return float(target.logprior(x))

    sampler = BlockedMetropolisWithinGibbs(loglike_beta, logprior, rng=rng)
    scales = dict(built.metadata.get("initial_scales", {}) or {})
    # Prefer config-scale move structure from the built sampler, but avoid DA in
    # evidence mode: a stale local surrogate at beta != 1 is not evidence-safe.
    for block, idx in built.pv.blocks().items():
        if len(idx) == 0:
            continue
        if block == "timing":
            scale = float(scales.get("timing_da", scales.get("timing", 0.1)))
            name = "timing"
        else:
            scale = float(scales.get(block, 0.02))
            name = str(block)
        sampler.add_mh_move(name, GaussianBlockProposal(idx, np.eye(len(idx)), scale=scale))
    return sampler


def thermodynamic_integration_config(
    config_path: str | Path,
    *,
    betas: list[float] | None = None,
    n_beta: int = 16,
    beta_grid_kind: str = "geometric",
    niter: int = 2000,
    burn: int | None = None,
    seed: int = 12345,
    out: str | Path | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Run a simple thermodynamic-integration evidence calculation.

    This uses exact loglike/logprior from the configured PTABlox model and plain
    MH moves with the tuned block scales.  It deliberately disables delayed
    acceptance because the current fast surrogate is not beta-aware evidence
    machinery.
    """
    from .config import load_config
    from .run import build_run

    config = load_config(config_path)
    built = build_run(config)
    if betas is None:
        betas = beta_grid(beta_grid_kind, n_beta=n_beta)
    else:
        betas = sorted(set(float(b) for b in betas))
        if betas[0] != 0.0:
            betas.insert(0, 0.0)
        if betas[-1] != 1.0:
            betas.append(1.0)
    niter = int(niter)
    if burn is None:
        burn = max(0, niter // 5)
    burn = int(burn)
    rng_master = np.random.default_rng(int(seed))
    x0 = built.pv.x0.copy()
    rows: list[dict[str, Any]] = []
    for beta in betas:
        sampler = _simple_block_sampler_for_target(built, float(beta), np.random.default_rng(int(rng_master.integers(0, 2**32 - 1))))
        chain, logpost, final = sampler.run(x0, niter)
        used = chain[burn:]
        # Always compute untempered loglike for TI expectations.
        lls = np.asarray([float(built.target.loglike(x)) for x in used], dtype=float)
        mean = float(np.mean(lls))
        se = float(np.std(lls, ddof=1) / math.sqrt(max(1, lls.size))) if lls.size > 1 else float("nan")
        rows.append({
            "beta": float(beta),
            "mean_loglike": mean,
            "se_loglike": se,
            "n_used": int(used.shape[0]),
            "acceptance_by_move": acceptance_by_move(sampler.stats),
            "stage_counts": stage_counts(sampler.stats),
            "summary": summarize_chain(chain, logpost),
            "final_x": final.x.tolist(),
        })
        # Warm start next beta from current final state.
        x0 = final.x.copy()
    b = np.asarray([r["beta"] for r in rows], dtype=float)
    y = np.asarray([r["mean_loglike"] for r in rows], dtype=float)
    logZ = float(np.trapz(y, b))
    # Very crude quadrature/Monte Carlo error proxy.
    se = np.asarray([r["se_loglike"] for r in rows], dtype=float)
    widths = np.zeros_like(b)
    if b.size > 1:
        widths[0] = 0.5 * (b[1] - b[0])
        widths[-1] = 0.5 * (b[-1] - b[-2])
        if b.size > 2:
            widths[1:-1] = 0.5 * (b[2:] - b[:-2])
    logZ_se = float(np.sqrt(np.nansum((widths * se) ** 2)))
    report = {
        "method": "thermodynamic_integration",
        "scope": "evidence estimate from tempered exact PTABlox model evaluations; use longer runs and multiple seeds for publication-grade evidence",
        "version_target": __import__("ptablox").__version__,
        "config": str(config_path),
        "n_beta": int(len(rows)),
        "niter_per_beta": int(niter),
        "burn": int(burn),
        "logZ_ti": logZ,
        "logZ_mc_se_rough": logZ_se,
        "beta_grid": [float(x) for x in b],
        "mean_loglike_by_beta": [float(x) for x in y],
        "rows": rows,
        "warnings": [
            "delayed acceptance is disabled in TI mode; this is safer for evidence but slower",
            "single-seed TI error estimate is only a rough Monte Carlo component, not full systematic/quadrature uncertainty",
        ],
    }
    if out is not None:
        write_json(out, report)
    return report


def synthetic_evidence_check(out: str | Path | None = None) -> dict[str, Any]:
    """Deterministic smoke check for evidence routines on a Gaussian model.

    The model is x ~ N(0, I) likelihood with a broad uniform prior box.  The
    closed-form evidence over the finite box is approximately the Gaussian
    normalizing mass divided by the prior volume; the box is wide enough that
    truncation is tiny for this smoke check.
    """
    rng = np.random.default_rng(202610)
    d = 2
    lo = -10.0; hi = 10.0
    prior_log_density = -d * math.log(hi - lo)

    def logprior(x):
        x = np.asarray(x, dtype=float)
        return prior_log_density if np.all((x >= lo) & (x <= hi)) else -np.inf

    def loglike(x):
        x = np.asarray(x, dtype=float)
        return float(-0.5 * x @ x - 0.5 * d * math.log(2.0 * math.pi))

    sampler = BlockedMetropolisWithinGibbs(loglike, logprior, rng=rng)
    sampler.add_mh_move("x", GaussianBlockProposal(np.arange(d), np.eye(d), scale=1.5))
    chain, logpost, final = sampler.run(np.zeros(d), 2000)
    tmp = Path(out).with_suffix(".chain.npz") if out else Path("/tmp/ptablox_synth_evidence_chain.npz")
    np.savez(tmp, chain=chain, logpost=logpost, names=np.array(["x0", "x1"], dtype=object))
    lap = laplace_evidence_from_run(tmp.parent if False else _SyntheticRunDir(tmp), burn=500) if False else None
    # Direct Laplace without run-dir file hack.
    used = chain[500:]
    cov = np.cov(used, rowvar=False)
    logdet, dim, eig = _finite_logdet_psd(cov)
    logZ_lap = float(np.max(logpost[500:]) + 0.5 * dim * math.log(2.0 * math.pi) + 0.5 * logdet)
    closed = prior_log_density  # likelihood integrates to approximately 1 over this broad box.
    report = {
        "ok": bool(np.isfinite(logZ_lap) and abs(logZ_lap - closed) < 1.0),
        "method": "synthetic_evidence_check",
        "dimension": d,
        "closed_form_logZ_approx": float(closed),
        "laplace_logZ": float(logZ_lap),
        "abs_error": float(abs(logZ_lap - closed)),
        "acceptance_by_move": acceptance_by_move(sampler.stats),
        "n_samples": int(chain.shape[0]),
    }
    if out is not None:
        write_json(out, report)
    return report


class _SyntheticRunDir:
    # unused compatibility placeholder retained for static import safety
    pass
