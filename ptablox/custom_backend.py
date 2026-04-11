from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import math

import numpy as np

from .likelihood.woodbury import WoodburyGPLikelihood
from .timing.residual_engine import ArrayResidualEngine
from .likelihood.timing_manifold import TimingManifoldLikelihood
from .io import write_json


def synthetic_backend_benchmark(*, nobs: int = 3347, nfreq: int = 10, n_eval: int = 1000, seed: int = 1234, out: str | Path | None = None) -> dict[str, Any]:
    """Benchmark the custom Woodbury/timing-manifold path on synthetic PTA-sized data."""
    import time

    rng = np.random.default_rng(int(seed))
    nobs = int(nobs); nfreq = int(nfreq); n_eval = int(n_eval)
    toas = np.linspace(0.0, 10.0 * 365.25 * 86400.0, nobs)
    freqs = np.arange(1, nfreq + 1, dtype=float) / (np.ptp(toas) if np.ptp(toas) > 0 else 1.0)
    Fcols = []
    for f in freqs:
        phase = 2.0 * np.pi * f * (toas - toas.min())
        Fcols.extend([np.sin(phase), np.cos(phase)])
    F = np.asarray(Fcols, dtype=float).T
    ndiag = np.full(nobs, (1.0e-6) ** 2)
    phi = np.full(F.shape[1], (3.0e-7) ** 2)
    noise = WoodburyGPLikelihood(ndiag=ndiag, F=F, phi_diag=phi)
    r0 = rng.normal(scale=1.0e-6, size=nobs)
    # dimensionless timing coordinates with F0/F1-like residual columns
    J = np.column_stack([
        2.0e-6 * np.linspace(-1.0, 1.0, nobs),
        4.0e-6 * (np.linspace(-1.0, 1.0, nobs) ** 2 - 1.0 / 3.0),
    ])
    engine = ArrayResidualEngine(r0, J, timing_params=["F0", "F1"])
    like = TimingManifoldLikelihood(engine, noise)
    z = np.array([0.01, -0.02])
    t0 = time.perf_counter()
    s = 0.0
    for _ in range(n_eval):
        s += like.local_loglike(z)
    local_elapsed = time.perf_counter() - t0
    t0 = time.perf_counter()
    e = 0.0
    for _ in range(n_eval):
        e += like.exact_loglike(z)
    exact_elapsed = time.perf_counter() - t0
    report = {
        "ok": True,
        "mode": "synthetic_custom_backend_benchmark",
        "scope": "benchmarks custom Woodbury/timing-manifold math only; not enterprise/libstempo parity",
        "nobs": nobs,
        "nfreq": nfreq,
        "ncoeff": int(F.shape[1]),
        "n_eval": n_eval,
        "local_evals_per_second": float(n_eval / local_elapsed) if local_elapsed > 0 else float("inf"),
        "exact_evals_per_second": float(n_eval / exact_elapsed) if exact_elapsed > 0 else float("inf"),
        "local_elapsed_seconds": float(local_elapsed),
        "exact_elapsed_seconds": float(exact_elapsed),
        "local_exact_absdiff": float(abs((s / n_eval) - (e / n_eval))),
        "manifold": like.report(),
        "notes": [
            "The production enterprise-backed sampler is still the reference path in 0.10.0.",
            "This benchmark isolates the custom backend speed ceiling before enterprise parity is enforced.",
        ],
    }
    if out is not None:
        write_json(out, report)
    return report


def woodbury_parity_check(*, nobs: int = 128, ncoeff: int = 12, seed: int = 5678, out: str | Path | None = None) -> dict[str, Any]:
    """Check Woodbury likelihood against a dense covariance calculation."""
    rng = np.random.default_rng(int(seed))
    ndiag = np.exp(rng.normal(-27.0, 0.2, size=int(nobs)))
    F = rng.normal(size=(int(nobs), int(ncoeff))) / math.sqrt(max(1, int(nobs)))
    phi = np.exp(rng.normal(-14.0, 0.5, size=int(ncoeff)))
    r = rng.normal(scale=1.0e-6, size=int(nobs))
    wb = WoodburyGPLikelihood(ndiag=ndiag, F=F, phi_diag=phi)
    ll_wb = wb.loglike(r)
    C = wb.dense_covariance()
    sign, logdet = np.linalg.slogdet(C)
    sol = np.linalg.solve(C, r)
    ll_dense = float(-0.5 * (r @ sol + logdet + int(nobs) * math.log(2.0 * math.pi))) if sign > 0 else float("nan")
    report = {
        "ok": bool(np.isfinite(ll_wb) and np.isfinite(ll_dense) and abs(ll_wb - ll_dense) < 1.0e-7),
        "mode": "woodbury_dense_parity",
        "nobs": int(nobs),
        "ncoeff": int(ncoeff),
        "loglike_woodbury": float(ll_wb),
        "loglike_dense": float(ll_dense),
        "absdiff": float(abs(ll_wb - ll_dense)),
    }
    if out is not None:
        write_json(out, report)
    return report
