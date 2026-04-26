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
            "The production sampler can use the fast backend for supported single-pulsar white+RN+timing configs in 0.11.0; enterprise remains the reference/parity backend.",
            "This benchmark isolates the custom backend speed ceiling; run fast-backend-parity on real configs before scientific use.",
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


# ---- v0.11.0 fast single-pulsar Woodbury backend ----
from dataclasses import dataclass as _dataclass_v011
from .parameters import ParameterSpec, ParameterVector
from .timing.residual_engine import LibstempoResidualEngine

Array = np.ndarray
YR_SEC = 365.25 * 86400.0
FYR = 1.0 / YR_SEC


@_dataclass_v011
class TimToaTable:
    mjd: Array
    freq_mhz: Array
    err_us: Array
    backend: np.ndarray

    @property
    def nobs(self) -> int:
        return int(self.mjd.size)


def _parse_tim_flags(tokens: list[str]) -> dict[str, str | bool]:
    flags: dict[str, str | bool] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("-"):
            i += 1
            continue
        key = tok[1:]
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
            flags[key] = tokens[i + 1]
            i += 2
        else:
            flags[key] = True
            i += 1
    return flags


def read_tim_toa_table(timfile: str | Path, *, sort_toas: bool = True) -> TimToaTable:
    """Parse FORMAT 1 tim files, following INCLUDE lines, for fast white-noise masks.

    This parser is intentionally narrow: it extracts TOA MJD, radio frequency,
    uncertainty, and a backend selection label from EPTA/NANOGrav-style FORMAT 1
    lines.  The preferred backend label is ``-group`` when present, then
    ``-sys``, then observatory.  This matches the J0030 DR2 white-noise grouping
    used by the current PTABlox configs.
    """
    root = Path(timfile).expanduser().resolve()
    rows: list[tuple[float, float, float, str, int]] = []
    seen: set[Path] = set()
    serial = 0

    def visit(path: Path) -> None:
        nonlocal serial
        path = path.expanduser().resolve()
        if path in seen:
            return
        seen.add(path)
        base = path.parent
        for raw in path.read_text(errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.upper().startswith("C "):
                continue
            parts = line.split()
            cmd = parts[0].upper()
            if cmd in {"FORMAT", "MODE"}:
                continue
            if cmd == "INCLUDE":
                if len(parts) < 2:
                    raise ValueError(f"Malformed INCLUDE in {path}: {raw!r}")
                visit((base / parts[1]).resolve())
                continue
            if cmd in {"EFAC", "EQUAD", "JUMP", "TIME", "PHASE", "INFO"}:
                continue
            if len(parts) < 5:
                continue
            try:
                freq = float(parts[1])
                mjd = float(parts[2])
                err = float(parts[3])
            except Exception:
                continue
            obs = parts[4]
            flags = _parse_tim_flags(parts[5:])
            backend = str(flags.get("group") or flags.get("sys") or obs)
            rows.append((mjd, freq, err, backend, serial))
            serial += 1

    visit(root)
    if not rows:
        raise ValueError(f"No FORMAT 1 TOAs parsed from {timfile}")
    arr = np.array([(r[0], r[1], r[2], r[4]) for r in rows], dtype=float)
    backend = np.array([r[3] for r in rows], dtype=object)
    if sort_toas:
        order = np.lexsort((arr[:, 3], arr[:, 0]))
        arr = arr[order]
        backend = backend[order]
    return TimToaTable(mjd=arr[:, 0], freq_mhz=arr[:, 1], err_us=arr[:, 2], backend=backend)


def fourier_design_red(toas_seconds: Array, nmodes: int, *, Tspan: float | None = None) -> tuple[Array, Array]:
    toas = np.asarray(toas_seconds, dtype=float).reshape(-1)
    T = float(Tspan) if Tspan is not None else float(np.max(toas) - np.min(toas))
    if not np.isfinite(T) or T <= 0.0:
        raise ValueError("invalid Tspan for Fourier design matrix")
    f = np.arange(1, int(nmodes) + 1, dtype=float) / T
    F = np.empty((toas.size, 2 * int(nmodes)), dtype=float)
    phase = 2.0 * np.pi * toas[:, None] * f[None, :]
    F[:, ::2] = np.sin(phase)
    F[:, 1::2] = np.cos(phase)
    return F, np.repeat(f, 2)


def enterprise_powerlaw_phi(freqs: Array, *, log10_A: float, gamma: float, components: int = 2) -> Array:
    """enterprise.signals.gp_priors.powerlaw convention."""
    f = np.asarray(freqs, dtype=float).reshape(-1)
    df = np.diff(np.concatenate((np.array([0.0]), f[:: int(components)])))
    return (10.0 ** float(log10_A)) ** 2 / (12.0 * np.pi ** 2) * FYR ** (float(gamma) - 3.0) * f ** (-float(gamma)) * np.repeat(df, int(components))


def _noise_lookup(noise: dict[str, Any], key: str, default: float) -> float:
    aliases = [key]
    aliases.append(key.replace("_log10_t2equad", "_log10_tnequad"))
    aliases.append(key.replace("_log10_tnequad", "_log10_t2equad"))
    aliases.append(key.replace("_red_noise_", "_rn_"))
    aliases.append(key.replace("_rn_", "_red_noise_"))
    for k in aliases:
        if k in noise:
            return float(noise[k])
    return float(default)


def _timing_scalar_name(pulsar: str, i: int) -> str:
    return f"{pulsar}_timing model_tmparams_{i}"


class FastSinglePulsarWoodburyTarget:
    """Fast single-pulsar white+RN+nonlinear-timing target.

    Supported model class is deliberately narrow: backend EFAC+T2EQUAD, one
    red-noise power law with Fourier-basis design matrix, and scaled nonlinear
    timing coordinates supplied by ``LibstempoResidualEngine``.  No enterprise
    likelihood is called inside ``loglike``.
    """

    backend_name = "fast_single_pulsar_woodbury"

    def __init__(
        self,
        *,
        pv: ParameterVector,
        engine: LibstempoResidualEngine,
        toa_table: TimToaTable,
        pulsar: str,
        nfreq: int,
        timing_params: list[str],
    ):
        self.pv = pv
        self.engine = engine
        self.toa_table = toa_table
        self.pulsar = str(pulsar)
        self.nfreq = int(nfreq)
        self.timing_params = list(timing_params)
        if toa_table.nobs != engine.reference_residuals().size:
            raise ValueError(f"tim parser/libstempo TOA mismatch: {toa_table.nobs} vs {engine.reference_residuals().size}")
        toas_mjd = np.asarray(getattr(engine, "t2pulsar").toas(), dtype=float)[getattr(engine, "_order")]
        self.toas_seconds = (toas_mjd - np.min(toas_mjd)) * 86400.0
        self.F, self.Ffreqs = fourier_design_red(self.toas_seconds, self.nfreq)
        self.backend_labels = sorted(set(str(x) for x in toa_table.backend))
        self.backend_masks = {b: (toa_table.backend.astype(str) == b) for b in self.backend_labels}
        self.err_sec = np.asarray(toa_table.err_us, dtype=float) * 1.0e-6
        self._idx = {name: i for i, name in enumerate(pv.names)}
        self._timing_indices = [self._idx[_timing_scalar_name(self.pulsar, i)] for i in range(len(self.timing_params))]
        self._last_timing_z: Array | None = None
        self._last_residual: Array | None = None
        self.loglike_calls = 0
        self.residual_cache_hits = 0

    @classmethod
    def from_files(
        cls,
        *,
        par: str | Path,
        tim: str | Path,
        noise_json: str | Path | None,
        pulsar: str = "J0030+0451",
        nfreq: int = 10,
        timing_params: list[str] | None = None,
        maxobs: int | None = None,
        scales: dict[str, float] | None = None,
    ) -> "FastSinglePulsarWoodburyTarget":
        timing_params = list(timing_params or ["F0", "F1"])
        noise = json.loads(Path(noise_json).read_text()) if noise_json else {}
        table = read_tim_toa_table(tim)
        engine = LibstempoResidualEngine(par, tim, timing_params, maxobs=maxobs, scales=scales)
        pv = make_fast_single_pulsar_parameter_vector(pulsar, table.backend, noise, timing_params=timing_params)
        return cls(pv=pv, engine=engine, toa_table=table, pulsar=pulsar, nfreq=nfreq, timing_params=timing_params)

    @property
    def names(self) -> list[str]:
        return self.pv.names

    def logprior(self, x: Array) -> float:
        return self.pv.logprior(x)

    def _timing_z(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        return x[np.asarray(self._timing_indices, dtype=int)]

    def _residuals(self, z: Array) -> Array:
        z = np.asarray(z, dtype=float).reshape(-1)
        if self._last_timing_z is not None and np.array_equal(z, self._last_timing_z):
            self.residual_cache_hits += 1
            return np.asarray(self._last_residual, dtype=float)
        r = self.engine.residual_at(z)
        self._last_timing_z = z.copy()
        self._last_residual = r.copy()
        return r

    def _white_ndiag(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        ndiag = np.empty_like(self.err_sec)
        for b, mask in self.backend_masks.items():
            efac_name = f"{self.pulsar}_{b}_efac"
            equad_name = f"{self.pulsar}_{b}_log10_t2equad"
            efac = float(x[self._idx[efac_name]]) if efac_name in self._idx else 1.0
            logeq = float(x[self._idx[equad_name]]) if equad_name in self._idx else -30.0
            equad = 10.0 ** logeq
            ndiag[mask] = (efac * self.err_sec[mask]) ** 2 + equad ** 2
        return ndiag

    def _red_phi(self, x: Array) -> Array:
        gamma = float(x[self._idx.get(f"{self.pulsar}_red_noise_gamma", self._idx.get(f"{self.pulsar}_rn_gamma"))])
        logA = float(x[self._idx.get(f"{self.pulsar}_red_noise_log10_A", self._idx.get(f"{self.pulsar}_rn_log10_A"))])
        return enterprise_powerlaw_phi(self.Ffreqs, log10_A=logA, gamma=gamma, components=2)

    def noise_likelihood(self, x: Array) -> WoodburyGPLikelihood:
        return WoodburyGPLikelihood(ndiag=self._white_ndiag(x), F=self.F, phi_diag=self._red_phi(x))

    def loglike(self, x: Array) -> float:
        self.loglike_calls += 1
        x = np.asarray(x, dtype=float)
        try:
            r = self._residuals(self._timing_z(x))
            return self.noise_likelihood(x).loglike(r)
        except Exception:
            return -np.inf

    def report(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "pulsar": self.pulsar,
            "nobs": int(self.toa_table.nobs),
            "nfreq": int(self.nfreq),
            "ncoeff": int(self.F.shape[1]),
            "timing_params": list(self.timing_params),
            "backend_labels": list(self.backend_labels),
            "parameter_names": list(self.pv.names),
            "loglike_calls": int(self.loglike_calls),
            "engine_residual_calls": int(getattr(self.engine, "residual_calls", 0)),
            "residual_cache_hits": int(self.residual_cache_hits),
            "engine_fit_count": int(getattr(self.engine, "fit_count", 0)),
            "scope": "single-pulsar EFAC+T2EQUAD+RN+scaled timing offsets; no ECORR/DM/chrom/GWB",
        }


def make_fast_single_pulsar_parameter_vector(
    pulsar: str,
    backends: Array,
    noise: dict[str, Any] | None = None,
    *,
    timing_params: list[str] | None = None,
) -> ParameterVector:
    noise = {} if noise is None else dict(noise)
    specs: list[ParameterSpec] = []
    labels = sorted(set(str(x) for x in np.asarray(backends).astype(str)))
    for b in labels:
        efac_name = f"{pulsar}_{b}_efac"
        equad_name = f"{pulsar}_{b}_log10_t2equad"
        specs.append(ParameterSpec(efac_name, 0.01, 10.0, _noise_lookup(noise, efac_name, 1.0), block="white"))
        specs.append(ParameterSpec(equad_name, -10.0, -4.0, _noise_lookup(noise, equad_name, -7.0), block="white"))
    specs.append(ParameterSpec(f"{pulsar}_red_noise_gamma", 0.0, 7.0, _noise_lookup(noise, f"{pulsar}_red_noise_gamma", 3.0), block="red"))
    specs.append(ParameterSpec(f"{pulsar}_red_noise_log10_A", -20.0, -11.0, _noise_lookup(noise, f"{pulsar}_red_noise_log10_A", -15.0), block="red"))
    for i, _p in enumerate(timing_params or ["F0", "F1"]):
        specs.append(ParameterSpec(_timing_scalar_name(pulsar, i), -5.0, 5.0, 0.0, block="timing"))
    return ParameterVector(specs)


def fast_backend_synthetic_check(*, nobs: int = 256, nfreq: int = 4, seed: int = 123, out: str | Path | None = None) -> dict[str, Any]:
    from .timing.residual_engine import ArrayResidualEngine
    from .sampler import BlockedMetropolisWithinGibbs
    from .proposals.gaussian import GaussianBlockProposal
    rng = np.random.default_rng(int(seed))
    # synthetic table: two backends, white+RN, two timing coordinates
    mjd = np.linspace(55000.0, 56000.0, int(nobs))
    backend = np.array(["B0" if i < nobs // 2 else "B1" for i in range(nobs)], dtype=object)
    table = TimToaTable(mjd=mjd, freq_mhz=np.full(nobs, 1400.0), err_us=np.full(nobs, 1.0), backend=backend)
    noise = {"JTEST_B0_efac": 1.0, "JTEST_B0_log10_t2equad": -7.0, "JTEST_B1_efac": 1.2, "JTEST_B1_log10_t2equad": -7.2, "JTEST_red_noise_gamma": 3.0, "JTEST_red_noise_log10_A": -15.0}
    pv = make_fast_single_pulsar_parameter_vector("JTEST", backend, noise, timing_params=["F0", "F1"])
    t = (mjd - mjd.min()) / (mjd.max() - mjd.min())
    r0 = rng.normal(scale=1e-6, size=nobs)
    J = np.column_stack([2e-6 * (t - 0.5), 4e-6 * ((t - 0.5) ** 2 - 1/12)])
    engine = ArrayResidualEngine(r0, J, timing_params=["F0", "F1"])
    # Fake object attributes expected by target; no libstempo dependency.
    class _FakeT2:
        def toas(self): return mjd
    engine.t2pulsar = _FakeT2()
    engine._order = np.arange(nobs)
    target = FastSinglePulsarWoodburyTarget(pv=pv, engine=engine, toa_table=table, pulsar="JTEST", nfreq=nfreq, timing_params=["F0", "F1"])
    ll0 = target.loglike(pv.x0)
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=rng)
    for block, idx in pv.blocks().items():
        scale = {"white": 0.02, "red": 0.05, "timing": 0.05}.get(block, 0.02)
        sampler.add_mh_move(block, GaussianBlockProposal(idx, np.eye(len(idx)), scale=scale))
    chain, logpost, final = sampler.run(pv.x0, 25)
    report = {
        "ok": bool(np.isfinite(ll0) and np.all(np.isfinite(logpost))),
        "mode": "fast_single_pulsar_synthetic_check",
        "loglike_x0": float(ll0),
        "niter": 25,
        "summary": {"n_samples": int(chain.shape[0]), "n_dim": int(chain.shape[1]), "logpost_final": float(logpost[-1])},
        "target": target.report(),
    }
    if out is not None:
        write_json(out, report)
    return report


def build_fast_target_from_config(config: dict[str, Any]) -> FastSinglePulsarWoodburyTarget:
    data = config.get("data", {})
    model_cfg = config.get("model", {})
    comps = model_cfg.get("components", {}) if isinstance(model_cfg.get("components", {}), dict) else {}
    red_cfg = comps.get("red", {}) if isinstance(comps.get("red", {}), dict) else {}
    nl_cfg = comps.get("nonlinear_timing", {}) if isinstance(comps.get("nonlinear_timing", {}), dict) else {}
    nfreq = red_cfg.get("nfreq", red_cfg.get("components", None))
    if nfreq is None:
        fb = model_cfg.get("frequency_bins", {}) if isinstance(model_cfg.get("frequency_bins", {}), dict) else {}
        nfreq = fb.get("red", model_cfg.get("nfreq", 10))
    timing_params = list(nl_cfg.get("params", model_cfg.get("timing_params", ["F0", "F1"])))
    return FastSinglePulsarWoodburyTarget.from_files(
        par=data.get("par") or data.get("parfile"),
        tim=data.get("tim") or data.get("timfile"),
        noise_json=data.get("noise_json") or data.get("noise"),
        pulsar=str(data.get("pulsar") or model_cfg.get("pulsar") or "J0030+0451"),
        nfreq=int(nfreq),
        timing_params=timing_params,
        maxobs=data.get("maxobs", None),
    )


def fast_backend_parity_config(config_path: str | Path, *, n_draws: int = 0, seed: int = 202611, out: str | Path | None = None) -> dict[str, Any]:
    """Compare fast backend logL to enterprise for a supported config.

    This is the required gate before using the fast backend scientifically.  It
    builds the ordinary enterprise-backed PTABlox target once, builds the fast
    single-pulsar target, and compares log likelihoods at x0 and optional random
    prior draws.  A constant offset is reported separately from residual scatter;
    parameter-dependent differences are failures.
    """
    from .config import load_config
    from .run import build_component_config_run

    cfg = load_config(config_path)
    enterprise_cfg = json.loads(json.dumps(cfg, default=str))
    enterprise_cfg.setdefault("model", {})["kind"] = "dr2_single_pulsar"
    fast = build_fast_target_from_config(cfg)
    built = build_component_config_run(enterprise_cfg)
    enterprise_names = list(built.pv.names)
    fast_names = list(fast.pv.names)
    missing_in_fast = [n for n in enterprise_names if n not in set(fast_names)]
    extra_fast = [n for n in fast_names if n not in set(enterprise_names)]
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))
    def compare(label: str, x_enterprise: Array) -> None:
        # Same scalar names/order are required for this narrow backend.
        xf = np.array([x_enterprise[enterprise_names.index(n)] for n in fast_names], dtype=float)
        le = float(built.target.loglike(x_enterprise))
        lf = float(fast.loglike(xf))
        rows.append({"label": label, "enterprise_loglike": le, "fast_loglike": lf, "difference_fast_minus_enterprise": float(lf - le), "absdiff": float(abs(lf - le))})
    if not missing_in_fast and not extra_fast:
        compare("x0", built.pv.x0)
        for k in range(int(n_draws)):
            vals = []
            for spec in built.pv.specs:
                lo, hi = float(spec.lower), float(spec.upper)
                # Draw locally around initial values for timing/nonlinear safety.
                width = min(0.10 * (hi - lo), max(1e-6, abs(float(spec.initial)) * 0.05 + 0.01))
                vals.append(float(np.clip(float(spec.initial) + rng.normal(scale=width), lo, hi)))
            compare(f"draw_{k+1}", np.asarray(vals, dtype=float))
    diffs = np.array([r["difference_fast_minus_enterprise"] for r in rows], dtype=float) if rows else np.array([])
    centered = diffs - diffs[0] if diffs.size else diffs
    max_centered_abs = float(np.max(np.abs(centered))) if centered.size else float("inf")
    report = {
        "ok": bool((not missing_in_fast) and (not extra_fast) and rows and max_centered_abs < 1e-4),
        "mode": "fast_backend_enterprise_parity",
        "scope": "single-pulsar white+RN+F0/F1 parity; constant likelihood offsets are separated from parameter-dependent drift",
        "config": str(config_path),
        "n_rows": len(rows),
        "missing_in_fast": missing_in_fast,
        "extra_fast": extra_fast,
        "constant_offset_fast_minus_enterprise_at_x0": float(diffs[0]) if diffs.size else None,
        "max_parameter_dependent_absdiff_after_offset": max_centered_abs,
        "rows": rows,
        "fast_backend_report": fast.report(),
        "enterprise_metadata": getattr(built, "metadata", {}),
    }
    if out is not None:
        write_json(out, report)
    return report
