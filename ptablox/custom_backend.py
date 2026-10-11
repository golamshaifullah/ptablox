from __future__ import annotations

from pathlib import Path
from typing import Any
from collections import OrderedDict
import json
import math

import numpy as np

from .likelihood.woodbury import WoodburyGPLikelihood
from .timing.residual_engine import ArrayResidualEngine
from .likelihood.timing_manifold import TimingManifoldLikelihood
from .io import write_json
from .libstempo_utils import compare_loader_reports, libstempo_kwargs_from_config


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
        self.pulsar = str(pulsar)
        self.nfreq = int(nfreq)
        self.timing_params = list(timing_params)
        if toa_table.nobs != engine.reference_residuals().size:
            raise ValueError(f"tim parser/libstempo TOA mismatch: {toa_table.nobs} vs {engine.reference_residuals().size}")
        # Keep the fast white-noise arrays in the same TOA order used by
        # libstempo/enterprise.  The raw FORMAT-1 tim rows are in input order;
        # LibstempoResidualEngine._order is the stable order applied to
        # residuals and enterprise basis matrices.  Sorting the parsed tim table
        # independently can permute duplicated/near-duplicated TOAs and break
        # ndiag parity even when the multiset of values is correct.
        order = np.asarray(getattr(engine, "_order", np.arange(toa_table.nobs)), dtype=int)
        self.toa_table = TimToaTable(
            mjd=np.asarray(toa_table.mjd, dtype=float)[order],
            freq_mhz=np.asarray(toa_table.freq_mhz, dtype=float)[order],
            err_us=np.asarray(toa_table.err_us, dtype=float)[order],
            backend=np.asarray(toa_table.backend, dtype=object)[order],
        )
        toas_mjd = np.asarray(getattr(engine, "t2pulsar").toas(), dtype=float)[order]
        self.toas_seconds = toas_mjd * 86400.0
        self.Tspan_seconds = float((np.max(toas_mjd) - np.min(toas_mjd)) * 86400.0)
        self.F, self.Ffreqs = fourier_design_red(self.toas_seconds, self.nfreq, Tspan=self.Tspan_seconds)
        self.backend_labels = sorted(set(str(x) for x in self.toa_table.backend))
        self.backend_masks = {b: (self.toa_table.backend.astype(str) == b) for b in self.backend_labels}
        self.err_sec = np.asarray(self.toa_table.err_us, dtype=float) * 1.0e-6
        self._toa_order_source = "libstempo_order_applied_to_unsorted_tim_rows"
        self._idx = {name: i for i, name in enumerate(pv.names)}
        self._timing_indices = [self._idx[_timing_scalar_name(self.pulsar, i)] for i in range(len(self.timing_params))]
        timing_index_set = set(int(i) for i in self._timing_indices)
        self._white_indices = [
            i for name, i in self._idx.items()
            if ("_efac" in name or "equad" in name.lower() or "ecorr" in name.lower())
        ]
        self._red_indices = [
            i for name, i in self._idx.items()
            if ("red_noise" in name or "_rn_" in name)
        ]
        self._noise_indices = sorted(set(int(i) for i in (self._white_indices + self._red_indices)))
        self._non_timing_indices = [i for i in range(len(self.pv.names)) if i not in timing_index_set]
        if not self._noise_indices:
            self._noise_indices = list(self._non_timing_indices)
        self._last_timing_z: Array | None = None
        self._last_residual: Array | None = None
        # Optional v0.11.7 enterprise timing-delay calibration.  enterprise
        # SignalCollection likelihoods use residuals = _residuals - get_delay(params).
        # The previous fast backend mutated libstempo timing parameters and used
        # raw residuals; that matched raw residual candidates but not enterprise
        # TNr.  When calibrated, use raw reference residuals minus a linearized
        # enterprise get_delay(z) surrogate instead.
        self._enterprise_delay_offset: Array | None = None
        self._enterprise_delay_jacobian: Array | None = None
        self._enterprise_delay_hessian: Array | None = None
        self._enterprise_delay_poly_exponents: list[tuple[int, ...]] | None = None
        self._enterprise_delay_poly_coefficients: Array | None = None
        self._enterprise_delay_poly_degree: int | None = None
        # v0.12.7: deterministic timing-basis delay.  For ordinary timing-model
        # offsets, TEMPO2's design matrix provides the first-order deterministic
        # residual response.  For the J0030 F0/F1 timing block this should cover
        # almost all timing proposals while avoiding any TEMPO2 residual
        # recomputation in loglike().
        self._enterprise_delay_design_matrix: Array | None = None
        self._enterprise_delay_design_sign: float | None = None
        self._enterprise_delay_design_columns: list[int] | None = None
        self._enterprise_delay_design_validation: dict[str, Any] = {"available": False}
        self._enterprise_delay_design_calls = 0
        self._enterprise_delay_reference_z: Array | None = None
        self._enterprise_delay_calibration_report: dict[str, Any] = {"available": False, "mode": "uncalibrated_raw_libstempo_residuals"}
        # Optional v0.11.8 exact enterprise deterministic timing delay bridge.
        # This is slower than the affine surrogate but is the correct parity gate:
        # all red/white custom linear algebra is still fast, while the timing
        # deterministic delay is evaluated with the same SignalCollection method
        # enterprise uses internally.
        self._enterprise_delay_exact_signal_collection: Any | None = None
        self._enterprise_delay_exact_pv: ParameterVector | None = None
        self._enterprise_delay_exact_x0: Array | None = None
        self._enterprise_delay_exact_name_to_i: dict[str, int] | None = None
        # v0.12.6: direct libstempo timing-delay bridge.  This computes the
        # enterprise_extensions.timing.tm_delay expression with the live
        # enterprise Pulsar.t2pulsar object, bypassing SignalCollection.get_delay
        # and its parameter-dict/signal-dispatch overhead while preserving exact
        # residual semantics when validation succeeds.
        self._enterprise_delay_direct_t2pulsar: Any | None = None
        self._enterprise_delay_direct_keys: list[str] | None = None
        self._enterprise_delay_direct_orig_values: Array | None = None
        self._enterprise_delay_direct_orig_errors: Array | None = None
        self._enterprise_delay_direct_isort: Array | None = None
        self._enterprise_delay_direct_new_order: str = "sorted"
        self._enterprise_delay_direct_base: Array | None = None
        self._enterprise_delay_direct_calls = 0
        self._enterprise_delay_direct_validation: dict[str, Any] = {"available": False}
        # Separate setup-only bridge for white-noise calibration/guards.  This
        # may be populated even when the timing delay itself is a local affine
        # surrogate, so production fast mode can keep enterprise out of loglike().
        self._enterprise_ndiag_signal_collection: Any | None = None
        self._enterprise_ndiag_pv: ParameterVector | None = None
        self._enterprise_ndiag_x0: Array | None = None
        self._enterprise_ndiag_name_to_i: dict[str, int] | None = None
        self._enterprise_reference_residuals: Array | None = None
        self._enterprise_reference_residual_source: str = "libstempo_reference_residuals"
        self._enterprise_use_exact_ndiag: bool = False
        self._enterprise_ndiag_mode: str = "local_formula"
        self._enterprise_calibrated_toaerr2: Array | None = None
        self._enterprise_ndiag_calibration_report: dict[str, Any] = {"available": False, "mode": "local_formula"}
        self._enterprise_ndiag_guard_report: dict[str, Any] = {"available": False}
        self._enterprise_exact_ndiag_calls = 0
        self._enterprise_exact_ndiag_cache_hits = 0
        self._enterprise_local_ndiag_calls = 0
        self._enterprise_ndiag_guard_failures = 0
        self._last_white_key: Array | None = None
        self._last_ndiag: Array | None = None
        self._last_noise_key: Array | None = None
        self._last_noise_likelihood: WoodburyGPLikelihood | None = None
        self.noise_likelihood_cache_hits = 0
        self._enterprise_omit_gaussian_normalization: bool = False
        self._enterprise_delay_exact_calls = 0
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
        dofit: bool = True,
    ) -> "FastSinglePulsarWoodburyTarget":
        timing_params = list(timing_params or ["F0", "F1"])
        noise = json.loads(Path(noise_json).read_text()) if noise_json else {}
        # Parse the tim file in raw input order and apply libstempo's order in
        # __init__.  This is required for index-by-index parity with enterprise
        # get_ndiag/get_basis.
        table = read_tim_toa_table(tim, sort_toas=False)
        engine = LibstempoResidualEngine(par, tim, timing_params, maxobs=maxobs, scales=scales, dofit=dofit)
        # enterprise_extensions.timing_block uses the timing-parameter errors in
        # psr.tmparams_orig as the natural scale for dimensionless tmparams.  The
        # generic timing-manifold backend deliberately uses safer registry scales,
        # but the fast enterprise-parity backend must mirror enterprise.
        timing_scale_report = []
        for p in timing_params:
            try:
                err = abs(float(engine.t2pulsar[p].err))
            except Exception:
                err = float("nan")
            if np.isfinite(err) and err > 0.0:
                engine._scales[p] = float(err)
                engine._scale_sources[p] = "parfile_error_enterprise_tmparams_orig"
            timing_scale_report.append({
                "name": p,
                "scale": float(engine._scales[p]),
                "source": str(engine._scale_sources.get(p, "unknown")),
                "parfile_error": None if not np.isfinite(err) else float(err),
            })
        engine._fast_enterprise_timing_scale_report = timing_scale_report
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

    def attach_enterprise_delay_exact(
        self,
        *,
        signal_collection: Any,
        pv: ParameterVector,
        x0_enterprise: Array,
        enterprise_names: list[str],
        ndiag_mode: str = "calibrated_local",
        ndiag_guard_draws: int = 4,
        ndiag_guard_tol: float = 1.0e-8,
    ) -> dict[str, Any]:
        """Use enterprise SignalCollection.get_delay exactly for timing delays.

        The fast backend's remaining parity gap after v0.11.7 came from an
        affine approximation to ``get_delay``.  For the parity-correct backend,
        keep the custom Woodbury white+RN likelihood but evaluate the
        deterministic timing delay with the same enterprise SignalCollection
        routine used by the reference likelihood.  Only timing coordinates are
        updated from x; all other parameters are kept at x0 because get_delay
        is deterministic and independent of white/RN hyperparameters.
        """
        try:
            x0 = np.asarray(x0_enterprise, dtype=float).reshape(-1)
            names = [str(n) for n in enterprise_names]
            name_to_i = {n: i for i, n in enumerate(names)}
            # Validate that the timing names and delay shape are usable.
            z0 = np.asarray([x0[name_to_i[_timing_scalar_name(self.pulsar, i)]] for i in range(len(self.timing_params))], dtype=float)
            delay0 = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(x0)))
            if delay0 is None or delay0.size != self.toa_table.nobs:
                raise ValueError("enterprise get_delay(params0) did not return an nobs vector")
            ref_resid = None
            ref_source = "libstempo_reference_residuals"
            try:
                candidate = getattr(signal_collection, "_residuals")
                if callable(candidate):
                    candidate = candidate()
                ref = _as_vector_or_none(candidate)
                if ref is not None and ref.size == self.toa_table.nobs:
                    ref_resid = ref.astype(float, copy=True)
                    ref_source = "enterprise_signal_collection._residuals"
            except Exception:
                ref_resid = None
            self._enterprise_reference_residuals = ref_resid
            self._enterprise_reference_residual_source = ref_source
            self._enterprise_delay_exact_signal_collection = signal_collection
            self._enterprise_delay_exact_pv = pv
            self._enterprise_delay_exact_x0 = x0.astype(float, copy=True)
            self._enterprise_delay_exact_name_to_i = name_to_i
            self._enterprise_ndiag_signal_collection = signal_collection
            self._enterprise_ndiag_pv = pv
            self._enterprise_ndiag_x0 = x0.astype(float, copy=True)
            self._enterprise_ndiag_name_to_i = name_to_i
            self._enterprise_use_exact_ndiag = True
            self._enterprise_ndiag_mode = "exact"
            self._enterprise_calibrated_toaerr2 = None
            self._enterprise_exact_ndiag_calls = 0
            self._enterprise_exact_ndiag_cache_hits = 0
            self._enterprise_local_ndiag_calls = 0
            self._enterprise_ndiag_guard_failures = 0
            self._last_white_key = None
            self._last_ndiag = None
            self._last_noise_key = None
            self._last_noise_likelihood = None
            x0_fast = np.asarray([x0[name_to_i[n]] if n in name_to_i else self.pv.x0[i] for i, n in enumerate(self.pv.names)], dtype=float)
            # enterprise SignalCollection.get_lnlikelihood omits the additive
            # Gaussian n*log(2pi) normalization.  Match that convention when
            # using enterprise parity bridges; the term is constant, but it
            # obscures parity reports and Bayes-factor comparisons to enterprise.
            self._enterprise_omit_gaussian_normalization = True
            self._enterprise_delay_offset = None
            self._enterprise_delay_jacobian = None
            self._enterprise_delay_hessian = None
            self._enterprise_delay_poly_exponents = None
            self._enterprise_delay_poly_coefficients = None
            self._enterprise_delay_poly_degree = None
            self._enterprise_delay_design_matrix = None
            self._enterprise_delay_design_sign = None
            self._enterprise_delay_design_columns = None
            self._enterprise_delay_design_validation = {"available": False}
            self._enterprise_delay_reference_z = z0.astype(float, copy=True)
            self._last_timing_z = None
            self._last_residual = None
            self._enterprise_delay_exact_calls = 0
            self._enterprise_delay_calibration_report = {
                "available": True,
                "mode": "enterprise_get_delay_exact",
                "reference_z": [float(v) for v in z0],
                "delay0_summary": _summary_stats(delay0),
                "reference_residual_source": ref_source,
                "reference_residual_summary": _summary_stats(ref_resid) if ref_resid is not None else _summary_stats(self.engine.reference_residuals()),
                "note": "get_delay is evaluated exactly at each timing vector; white/RN parameters remain custom Woodbury. v0.11.9 uses SignalCollection._residuals as the raw reference when available.",
            }
            ndiag_report = self.configure_enterprise_ndiag_mode(
                mode=ndiag_mode,
                x0_fast=x0_fast,
                guard_draws=int(ndiag_guard_draws),
                guard_tol=float(ndiag_guard_tol),
            )
            self._enterprise_delay_calibration_report["ndiag_calibration"] = ndiag_report
        except Exception as exc:
            self._enterprise_reference_residuals = None
            self._enterprise_reference_residual_source = "libstempo_reference_residuals"
            self._enterprise_use_exact_ndiag = False
            self._enterprise_omit_gaussian_normalization = False
            self._enterprise_delay_calibration_report = {"available": False, "mode": "uncalibrated_raw_libstempo_residuals", "error": f"{type(exc).__name__}: {exc}"}
        return dict(self._enterprise_delay_calibration_report)


    def attach_enterprise_delay_design_matrix(
        self,
        *,
        signal_collection: Any,
        enterprise_pulsar: Any,
        pv: ParameterVector,
        x0_enterprise: Array,
        enterprise_names: list[str],
        ndiag_mode: str = "calibrated_local",
        ndiag_guard_draws: int = 4,
        ndiag_guard_tol: float = 1.0e-8,
        validation_eps: float = 0.25,
        validation_tol: float = 1.0e-8,
        allow_unvalidated: bool = False,
    ) -> dict[str, Any]:
        """Attach a deterministic timing-design-matrix get_delay evaluator.

        For a timing parameter vector z in enterprise_extensions' dimensionless
        tmparams coordinates, the physical TEMPO2 perturbation is

            delta_lambda_j = (z_j - z0_j) * parfile_error_j.

        TEMPO2/libstempo exposes the timing-model design matrix M = d residual /
        d lambda at the reference solution.  Enterprise get_delay is residuals0
        minus residuals(lambda), so to first order

            get_delay(z) = get_delay(z0) +/- M[:, cols] @ delta_lambda.

        The sign and column mapping are validated against SignalCollection.get_delay
        at setup.  If validation passes, loglike() evaluates get_delay with one
        dense matrix-vector multiply and makes no enterprise or libstempo calls.
        """
        try:
            x0 = np.asarray(x0_enterprise, dtype=float).reshape(-1)
            names = [str(n) for n in enterprise_names]
            name_to_i = {n: i for i, n in enumerate(names)}
            z0 = np.asarray([x0[name_to_i[_timing_scalar_name(self.pulsar, i)]] for i in range(len(self.timing_params))], dtype=float)
            delay0 = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(x0)))
            if delay0 is None or delay0.size != self.toa_table.nobs:
                raise ValueError("enterprise get_delay(params0) did not return an nobs vector")

            M = None
            fitpars = None
            source = None
            try:
                M0 = getattr(enterprise_pulsar, "Mmat")
                M = np.asarray(M0, dtype=float)
                fitpars = [str(p) for p in getattr(enterprise_pulsar, "fitpars", [])]
                source = "enterprise_pulsar.Mmat"
            except Exception:
                M = None
            if M is None or M.ndim != 2 or M.shape[0] != self.toa_table.nobs:
                t2p = getattr(enterprise_pulsar, "t2pulsar", None)
                if t2p is None:
                    raise ValueError("no enterprise_pulsar.Mmat and no live t2pulsar.designmatrix() available")
                rawM = np.asarray(t2p.designmatrix(), dtype=float)
                isort = np.argsort(np.asarray(t2p.toas(), dtype=float), kind="mergesort")
                M = rawM[np.asarray(isort, dtype=int), :]
                fitpars = ["Offset"] + [str(p) for p in t2p.pars()]
                source = "t2pulsar.designmatrix_sorted"
            if M.ndim != 2 or M.shape[0] != self.toa_table.nobs:
                raise ValueError(f"timing design matrix has invalid shape {getattr(M, 'shape', None)}")

            # Build a robust list of possible fit-parameter labels.  Enterprise
            # Pulsar.fitpars usually has one label per Mmat column, but some
            # minimal wrappers differ on whether the leading Offset column is
            # explicitly included.
            label_candidates: list[list[str]] = []
            fp = [str(p) for p in (fitpars or [])]
            if len(fp) == M.shape[1]:
                label_candidates.append(fp)
            if len(fp) + 1 == M.shape[1]:
                label_candidates.append(["Offset"] + fp)
            if len(fp) - 1 == M.shape[1] and fp and fp[0].lower() == "offset":
                label_candidates.append(fp[1:])
            try:
                t2p = getattr(enterprise_pulsar, "t2pulsar", None)
                if t2p is not None:
                    alt = ["Offset"] + [str(p) for p in t2p.pars()]
                    if len(alt) == M.shape[1]:
                        label_candidates.append(alt)
            except Exception:
                pass
            # Deduplicate while preserving order.
            seen_labels = set()
            label_candidates2 = []
            for labels in label_candidates:
                key = tuple(labels)
                if key not in seen_labels:
                    seen_labels.add(key)
                    label_candidates2.append(labels)
            label_candidates = label_candidates2
            if not label_candidates:
                raise ValueError("could not align timing design matrix columns with fitpars")

            tmparams_orig = getattr(enterprise_pulsar, "tmparams_orig", None)
            t2p = getattr(enterprise_pulsar, "t2pulsar", None)
            scales = []
            for k in self.timing_params:
                err = None
                if tmparams_orig is not None and str(k) in tmparams_orig:
                    try:
                        err = float(tmparams_orig[str(k)][1])
                    except Exception:
                        err = None
                if (err is None or not np.isfinite(err) or err == 0.0) and t2p is not None:
                    try:
                        err = float(t2p[str(k)].err)
                    except Exception:
                        err = None
                if err is None or not np.isfinite(err) or err == 0.0:
                    raise ValueError(f"could not determine parfile error scale for timing parameter {k!r}")
                scales.append(float(err))
            scales = np.asarray(scales, dtype=float)

            probes = [z0]
            veps = float(validation_eps)
            if not np.isfinite(veps) or veps <= 0.0:
                veps = 0.25
            for j in range(len(self.timing_params)):
                zp = z0.copy(); zp[j] += veps
                zm = z0.copy(); zm[j] -= veps
                probes.extend([zp, zm])
            if len(self.timing_params) >= 2:
                zc = z0.copy(); zc[:2] += veps
                probes.append(zc)

            best: dict[str, Any] | None = None
            for labels in label_candidates:
                missing = [str(k) for k in self.timing_params if str(k) not in labels]
                if missing:
                    continue
                cols = [int(labels.index(str(k))) for k in self.timing_params]
                B = np.asarray(M[:, cols], dtype=float) * scales.reshape(1, -1)
                for sign in (-1.0, 1.0):
                    max_abs = 0.0
                    rms_acc = []
                    ok = True
                    for z in probes:
                        xprobe = x0.copy()
                        for jj in range(len(self.timing_params)):
                            pname = _timing_scalar_name(self.pulsar, jj)
                            xprobe[name_to_i[pname]] = float(z[jj])
                        exact = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xprobe)))
                        if exact is None or exact.size != self.toa_table.nobs:
                            ok = False
                            break
                        dz = np.asarray(z, dtype=float).reshape(-1) - z0
                        pred = np.asarray(delay0, dtype=float).reshape(-1) + float(sign) * (B @ dz)
                        diff = pred - np.asarray(exact, dtype=float).reshape(-1)
                        max_abs = max(max_abs, float(np.max(np.abs(diff))))
                        rms_acc.append(float(np.sqrt(np.mean(diff * diff))))
                    score = max_abs if ok else float("inf")
                    rec = {
                        "source": source,
                        "fitpars": list(labels),
                        "columns": [int(c) for c in cols],
                        "timing_params": list(self.timing_params),
                        "tmparams_orig_errors": [float(v) for v in scales],
                        "sign": float(sign),
                        "max_abs_diff_get_delay": None if not np.isfinite(score) else float(score),
                        "rms_diff_get_delay_max_probe": None if not rms_acc else float(max(rms_acc)),
                        "n_validation_points": int(len(probes)),
                        "ok": bool(ok),
                        "score": float(score),
                    }
                    if best is None or score < float(best.get("score", float("inf"))):
                        best = rec
            if best is None or not np.isfinite(float(best.get("score", float("inf")))):
                raise ValueError("timing design matrix validation failed for all column/sign candidates")
            passed = bool(float(best["score"]) <= float(validation_tol))
            use = bool(passed or allow_unvalidated)

            labels = best["fitpars"]
            cols = [int(c) for c in best["columns"]]
            B = np.asarray(M[:, cols], dtype=float) * scales.reshape(1, -1)
            self._enterprise_delay_design_matrix = B.astype(float, copy=True) if use else None
            self._enterprise_delay_design_sign = float(best["sign"]) if use else None
            self._enterprise_delay_design_columns = [int(c) for c in cols] if use else None
            self._enterprise_delay_offset = np.asarray(delay0, dtype=float).reshape(-1).copy() if use else None
            self._enterprise_delay_jacobian = None
            self._enterprise_delay_hessian = None
            self._enterprise_delay_poly_exponents = None
            self._enterprise_delay_poly_coefficients = None
            self._enterprise_delay_poly_degree = None
            self._enterprise_delay_reference_z = z0.astype(float, copy=True)
            self._enterprise_delay_direct_t2pulsar = None
            self._enterprise_delay_direct_base = None
            self._enterprise_delay_exact_signal_collection = None
            self._enterprise_delay_exact_pv = pv
            self._enterprise_delay_exact_x0 = x0.astype(float, copy=True)
            self._enterprise_delay_exact_name_to_i = name_to_i
            self._enterprise_ndiag_signal_collection = signal_collection
            self._enterprise_ndiag_pv = pv
            self._enterprise_ndiag_x0 = x0.astype(float, copy=True)
            self._enterprise_ndiag_name_to_i = name_to_i
            self._enterprise_omit_gaussian_normalization = True
            self._last_timing_z = None
            self._last_residual = None
            self._enterprise_delay_exact_calls = 0
            self._enterprise_delay_direct_calls = 0
            self._enterprise_delay_design_calls = 0

            # Match enterprise residual convention using SignalCollection._residuals
            # when available, as established in the v0.11.9/v0.12.0 parity work.
            ref_resid = None
            ref_source = "libstempo_reference_residuals"
            try:
                cand = getattr(signal_collection, "_residuals")
                if callable(cand):
                    cand = cand()
                ref_resid = _as_vector_or_none(cand)
                if ref_resid is not None and ref_resid.size == self.toa_table.nobs:
                    ref_source = "enterprise_signal_collection._residuals"
                else:
                    ref_resid = None
            except Exception:
                ref_resid = None
            if ref_resid is not None:
                self._enterprise_reference_residuals = ref_resid.astype(float, copy=True)
            else:
                self._enterprise_reference_residuals = self.engine.reference_residuals()
            self._enterprise_reference_residual_source = ref_source

            x0_fast = np.asarray([x0[name_to_i[n]] if n in name_to_i else self.pv.x0[i] for i, n in enumerate(self.pv.names)], dtype=float)
            ndiag_report = self.configure_enterprise_ndiag_mode(
                mode=ndiag_mode,
                x0_fast=x0_fast,
                guard_draws=int(ndiag_guard_draws),
                guard_tol=float(ndiag_guard_tol),
            )
            self._enterprise_delay_design_validation = dict(best)
            self._enterprise_delay_design_validation["passed_validation_tol"] = bool(passed)
            self._enterprise_delay_design_validation["used_despite_validation_failure"] = bool(use and not passed)
            self._enterprise_delay_calibration_report = {
                "available": bool(use),
                "mode": "enterprise_get_delay_design_matrix",
                "reference_z": [float(v) for v in z0],
                "delay0_summary": _summary_stats(delay0),
                "design_matrix_summary": _summary_stats(B),
                "design_validation": dict(self._enterprise_delay_design_validation),
                "validation_eps": float(veps),
                "validation_tol": float(validation_tol),
                "allow_unvalidated": bool(allow_unvalidated),
                "reference_residual_source": self._enterprise_reference_residual_source,
                "reference_residual_summary": _summary_stats(self._enterprise_reference_residuals),
                "ndiag_calibration": ndiag_report,
                "note": "production fast mode: deterministic timing design-matrix get_delay; no enterprise/libstempo calls inside loglike when validation passes",
            }
            if not use:
                self._enterprise_delay_calibration_report["error"] = "timing design matrix validation exceeded tolerance"
            return dict(self._enterprise_delay_calibration_report)
        except Exception as exc:
            self._enterprise_delay_design_matrix = None
            self._enterprise_delay_design_sign = None
            self._enterprise_delay_design_columns = None
            self._enterprise_delay_design_validation = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
            self._enterprise_delay_calibration_report = {
                "available": False,
                "mode": "enterprise_get_delay_design_matrix",
                "error": f"{type(exc).__name__}: {exc}",
            }
            return dict(self._enterprise_delay_calibration_report)


    def _direct_new_residuals_from_enterprise_t2pulsar(self, z: Array) -> Array:
        """Return libstempo residuals for enterprise timing coordinates.

        This mirrors enterprise_extensions.timing.tm_delay but returns the new
        residual vector directly.  The coordinates z are the enterprise
        dimensionless tmparams values, i.e. physical = orig + z * parfile_err.
        """
        t2p = self._enterprise_delay_direct_t2pulsar
        keys = self._enterprise_delay_direct_keys
        orig_values = self._enterprise_delay_direct_orig_values
        orig_errors = self._enterprise_delay_direct_orig_errors
        if t2p is None or keys is None or orig_values is None or orig_errors is None:
            raise RuntimeError("direct libstempo get_delay bridge is incomplete")
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.size != len(keys):
            raise ValueError(f"expected {len(keys)} timing coordinates, got {z.size}")
        vals = OrderedDict(
            (str(k), float(v0) + float(zi) * float(ei))
            for k, v0, ei, zi in zip(keys, orig_values, orig_errors, z)
        )
        reset = OrderedDict((str(k), float(v0)) for k, v0 in zip(keys, orig_values))
        t2p.vals(vals)
        try:
            new_raw = np.asarray(t2p.residuals(), dtype=float).reshape(-1)
        finally:
            t2p.vals(reset)
        if self._enterprise_delay_direct_new_order == "raw":
            return new_raw.astype(float, copy=True)
        isort = self._enterprise_delay_direct_isort
        if isort is None:
            isort = np.argsort(np.asarray(t2p.toas(), dtype=float), kind="mergesort")
        return new_raw[np.asarray(isort, dtype=int)].astype(float, copy=True)

    def _direct_enterprise_get_delay(self, z: Array) -> Array:
        base = self._enterprise_delay_direct_base
        if base is None:
            base = self._enterprise_reference_residuals
        if base is None:
            raise RuntimeError("direct libstempo get_delay base residuals are unavailable")
        new_res = self._direct_new_residuals_from_enterprise_t2pulsar(z)
        self._enterprise_delay_direct_calls += 1
        return np.asarray(base, dtype=float).reshape(-1) - new_res

    def attach_enterprise_delay_libstempo_direct(
        self,
        *,
        signal_collection: Any,
        enterprise_pulsar: Any,
        pv: ParameterVector,
        x0_enterprise: Array,
        enterprise_names: list[str],
        ndiag_mode: str = "calibrated_local",
        ndiag_guard_draws: int = 4,
        ndiag_guard_tol: float = 1.0e-8,
        validation_eps: float = 0.25,
        validation_tol: float = 1.0e-10,
    ) -> dict[str, Any]:
        """Attach a faster exact timing-delay evaluator using libstempo directly.

        enterprise_extensions.timing.tm_delay computes

            delay = residuals_ref - residuals_at_perturbed_timing

        after converting dimensionless tmparams to physical TEMPO2 parameters
        via tmparams_orig errors.  This method performs that calculation using
        the live enterprise Pulsar.t2pulsar, validates it against
        SignalCollection.get_delay at setup, and then uses the direct evaluator
        in the likelihood loop.
        """
        try:
            x0 = np.asarray(x0_enterprise, dtype=float).reshape(-1)
            names = [str(n) for n in enterprise_names]
            name_to_i = {n: i for i, n in enumerate(names)}
            z0 = np.asarray([x0[name_to_i[_timing_scalar_name(self.pulsar, i)]] for i in range(len(self.timing_params))], dtype=float)
            delay0 = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(x0)))
            if delay0 is None or delay0.size != self.toa_table.nobs:
                raise ValueError("enterprise get_delay(params0) did not return an nobs vector")

            t2p = getattr(enterprise_pulsar, "t2pulsar", None)
            if t2p is None:
                raise ValueError("enterprise pulsar does not carry a live t2pulsar; keep_t2pulsar=True is required")
            tmparams_orig = getattr(enterprise_pulsar, "tmparams_orig", None)
            if tmparams_orig is None:
                tmparams_orig = OrderedDict(
                    (str(k), (float(t2p[str(k)].val), float(t2p[str(k)].err)))
                    for k in t2p.pars()
                )
            keys = [str(k) for k in self.timing_params]
            missing = [k for k in keys if k not in tmparams_orig]
            if missing:
                raise KeyError(f"timing parameters missing from tmparams_orig: {missing}")
            orig = np.asarray([tmparams_orig[k] for k in keys], dtype=float)
            orig_values = np.asarray(orig[:, 0], dtype=float)
            orig_errors = np.asarray(orig[:, 1], dtype=float)
            if np.any(~np.isfinite(orig_values)) or np.any(~np.isfinite(orig_errors)) or np.any(orig_errors == 0.0):
                raise ValueError("tmparams_orig has non-finite or zero timing parameter errors")
            isort = np.argsort(np.asarray(t2p.toas(), dtype=float), kind="mergesort")

            # Candidate reference residual vectors.  Different enterprise versions
            # expose sorted/raw residuals differently; choose by direct validation
            # against SignalCollection.get_delay rather than assuming one layout.
            candidates: list[tuple[str, Array, str]] = []
            try:
                cand = getattr(signal_collection, "_residuals")
                if callable(cand):
                    cand = cand()
                vec = _as_vector_or_none(cand)
                if vec is not None and vec.size == self.toa_table.nobs:
                    candidates.append(("enterprise_signal_collection._residuals", vec.astype(float, copy=True), "sorted"))
            except Exception:
                pass
            try:
                vec = _as_vector_or_none(getattr(enterprise_pulsar, "residuals"))
                if vec is not None and vec.size == self.toa_table.nobs:
                    candidates.append(("enterprise_pulsar.residuals", vec.astype(float, copy=True), "sorted"))
            except Exception:
                pass
            try:
                raw = _as_vector_or_none(getattr(enterprise_pulsar, "_residuals"))
                if raw is not None and raw.size == self.toa_table.nobs:
                    candidates.append(("enterprise_pulsar._residuals_sorted", raw[np.asarray(isort, dtype=int)].astype(float, copy=True), "sorted"))
                    candidates.append(("enterprise_pulsar._residuals_raw", raw.astype(float, copy=True), "raw"))
            except Exception:
                pass
            try:
                raw = np.asarray(t2p.residuals(), dtype=float).reshape(-1)
                if raw.size == self.toa_table.nobs:
                    candidates.append(("enterprise_t2pulsar.residuals_sorted", raw[np.asarray(isort, dtype=int)].astype(float, copy=True), "sorted"))
                    candidates.append(("enterprise_t2pulsar.residuals_raw", raw.astype(float, copy=True), "raw"))
            except Exception:
                pass
            # Deduplicate candidates by source/order only loosely; cheap enough.
            if not candidates:
                raise ValueError("no candidate reference residual vectors available for direct delay")

            probes = [z0]
            veps = float(validation_eps)
            if not np.isfinite(veps) or veps <= 0.0:
                veps = 0.25
            for j in range(len(keys)):
                zp = z0.copy(); zp[j] += veps
                zm = z0.copy(); zm[j] -= veps
                probes.extend([zp, zm])
            if len(keys) >= 2:
                zc = z0.copy(); zc[:2] += veps
                probes.append(zc)

            # Temporarily install direct state so helper can be reused while
            # trying base/order candidates.
            self._enterprise_delay_direct_t2pulsar = t2p
            self._enterprise_delay_direct_keys = keys
            self._enterprise_delay_direct_orig_values = orig_values.astype(float, copy=True)
            self._enterprise_delay_direct_orig_errors = orig_errors.astype(float, copy=True)
            self._enterprise_delay_direct_isort = np.asarray(isort, dtype=int)

            best: dict[str, Any] | None = None
            for source, base, order in candidates:
                self._enterprise_delay_direct_base = base.astype(float, copy=True)
                self._enterprise_delay_direct_new_order = str(order)
                max_abs = 0.0
                rms_acc = []
                ok = True
                for z in probes:
                    xprobe = x0.copy()
                    for jj in range(len(keys)):
                        pname = _timing_scalar_name(self.pulsar, jj)
                        xprobe[name_to_i[pname]] = float(z[jj])
                    exact = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xprobe)))
                    if exact is None or exact.size != self.toa_table.nobs:
                        ok = False
                        break
                    direct = self._direct_enterprise_get_delay(z)
                    diff = np.asarray(direct, dtype=float).reshape(-1) - np.asarray(exact, dtype=float).reshape(-1)
                    max_abs = max(max_abs, float(np.max(np.abs(diff))))
                    rms_acc.append(float(np.sqrt(np.mean(diff * diff))))
                score = max_abs if ok else float("inf")
                record = {
                    "source": source,
                    "new_residual_order": order,
                    "max_abs_diff_get_delay": None if not np.isfinite(score) else float(score),
                    "rms_diff_get_delay_max_probe": None if not rms_acc else float(max(rms_acc)),
                    "n_validation_points": int(len(probes)),
                    "ok": bool(ok),
                }
                if best is None or (np.isfinite(score) and score < float(best.get("score", float("inf")))):
                    record["score"] = score
                    best = record
            self._enterprise_delay_direct_calls = 0
            if best is None or not np.isfinite(float(best.get("score", float("inf")))):
                raise ValueError("direct libstempo get_delay validation failed for all candidates")
            # Reinstall winning candidate.
            for source, base, order in candidates:
                if source == best["source"] and order == best["new_residual_order"]:
                    self._enterprise_delay_direct_base = base.astype(float, copy=True)
                    self._enterprise_delay_direct_new_order = str(order)
                    break
            self._enterprise_reference_residuals = np.asarray(self._enterprise_delay_direct_base, dtype=float).reshape(-1).copy()
            self._enterprise_reference_residual_source = "direct_libstempo_base:" + str(best["source"])
            self._enterprise_delay_direct_validation = dict(best)
            passed = float(best["score"]) <= float(validation_tol)

            # Configure enterprise parameter maps for ndiag only; do not attach
            # SignalCollection.get_delay in the hot path.
            self._enterprise_delay_exact_signal_collection = None
            self._enterprise_delay_exact_pv = pv
            self._enterprise_delay_exact_x0 = x0.astype(float, copy=True)
            self._enterprise_delay_exact_name_to_i = name_to_i
            self._enterprise_ndiag_signal_collection = signal_collection
            self._enterprise_ndiag_pv = pv
            self._enterprise_ndiag_x0 = x0.astype(float, copy=True)
            self._enterprise_ndiag_name_to_i = name_to_i
            self._enterprise_omit_gaussian_normalization = True
            self._enterprise_delay_offset = None
            self._enterprise_delay_jacobian = None
            self._enterprise_delay_hessian = None
            self._enterprise_delay_poly_exponents = None
            self._enterprise_delay_poly_coefficients = None
            self._enterprise_delay_poly_degree = None
            self._enterprise_delay_design_matrix = None
            self._enterprise_delay_design_sign = None
            self._enterprise_delay_design_columns = None
            self._enterprise_delay_design_validation = {"available": False}
            self._enterprise_delay_reference_z = z0.astype(float, copy=True)
            self._last_timing_z = None
            self._last_residual = None
            self._enterprise_delay_exact_calls = 0
            self._enterprise_delay_direct_calls = 0
            x0_fast = np.asarray([x0[name_to_i[n]] if n in name_to_i else self.pv.x0[i] for i, n in enumerate(self.pv.names)], dtype=float)
            ndiag_report = self.configure_enterprise_ndiag_mode(
                mode=ndiag_mode,
                x0_fast=x0_fast,
                guard_draws=int(ndiag_guard_draws),
                guard_tol=float(ndiag_guard_tol),
            )
            self._enterprise_delay_calibration_report = {
                "available": bool(passed),
                "mode": "enterprise_get_delay_libstempo_direct",
                "reference_z": [float(v) for v in z0],
                "timing_params": list(keys),
                "tmparams_orig_errors": [float(v) for v in orig_errors],
                "delay0_summary": _summary_stats(delay0),
                "reference_residual_source": self._enterprise_reference_residual_source,
                "reference_residual_summary": _summary_stats(self._enterprise_reference_residuals),
                "direct_validation": dict(self._enterprise_delay_direct_validation),
                "validation_tol": float(validation_tol),
                "ndiag_calibration": ndiag_report,
                "note": "direct libstempo implementation of enterprise_extensions.timing.tm_delay; bypasses SignalCollection.get_delay in loglike after setup validation",
            }
            if not passed:
                # Do not use a silently inaccurate direct bridge.  Leave a clear
                # report and let caller fall back to exact SignalCollection mode.
                self._enterprise_delay_direct_t2pulsar = None
                self._enterprise_delay_direct_base = None
                self._enterprise_delay_calibration_report["error"] = "direct validation exceeded tolerance"
            return dict(self._enterprise_delay_calibration_report)
        except Exception as exc:
            self._enterprise_delay_direct_t2pulsar = None
            self._enterprise_delay_direct_base = None
            self._enterprise_delay_direct_validation = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
            self._enterprise_delay_calibration_report = {
                "available": False,
                "mode": "enterprise_get_delay_libstempo_direct",
                "error": f"{type(exc).__name__}: {exc}",
            }
            return dict(self._enterprise_delay_calibration_report)

    def _local_formula_ndiag(self, x: Array, *, calibrated: bool = True) -> Array:
        """Evaluate the local EFAC/T2EQUAD white-noise diagonal.

        When ``calibrated`` is true and a calibrated per-TOA error variance is
        available, use that variance instead of the parsed TIM error column.
        The calibration is derived once from enterprise ``get_ndiag`` at x0 and
        preserves enterprise's TOA-ordering and any hidden TIM/libstempo error
        conventions while keeping subsequent white updates local.
        """
        x = np.asarray(x, dtype=float)
        base_err2 = None
        if calibrated and self._enterprise_calibrated_toaerr2 is not None:
            base_err2 = np.asarray(self._enterprise_calibrated_toaerr2, dtype=float)
        if base_err2 is None:
            base_err2 = self.err_sec ** 2
        ndiag = np.empty_like(self.err_sec)
        for b, mask in self.backend_masks.items():
            efac_name = f"{self.pulsar}_{b}_efac"
            equad_name = f"{self.pulsar}_{b}_log10_t2equad"
            efac = float(x[self._idx[efac_name]]) if efac_name in self._idx else 1.0
            logeq = float(x[self._idx[equad_name]]) if equad_name in self._idx else -30.0
            equad = 10.0 ** logeq
            ndiag[mask] = (efac ** 2) * (base_err2[mask] + equad ** 2)
        return ndiag

    def configure_enterprise_ndiag_mode(
        self,
        *,
        mode: str = "calibrated_local",
        x0_fast: Array | None = None,
        guard_draws: int = 4,
        guard_tol: float = 1.0e-8,
    ) -> dict[str, Any]:
        """Select the white-noise diagonal strategy for enterprise parity mode.

        Modes:
        - ``exact``: call enterprise ``get_ndiag(params)`` for every new white
          parameter vector. This is the v0.12.0 parity path and is slow.
        - ``calibrated_local``: call enterprise once at x0, infer the per-TOA
          error variance under the validated EFAC/T2EQUAD convention, then keep
          white updates local. Optional guard draws compare local vs enterprise
          for perturbed white vectors and fall back to exact on failure.
        - ``local``: use the parsed TIM error column directly. This is fastest
          but not guaranteed to match enterprise on real DR2 inputs.
        """
        mode0 = str(mode or "calibrated_local").lower().replace("-", "_")
        if mode0 in {"enterprise", "enterprise_exact", "get_ndiag_exact"}:
            mode0 = "exact"
        if mode0 in {"calibrated", "calibrated_local", "local_calibrated", "guarded_local"}:
            mode0 = "calibrated_local"
        if mode0 in {"local_formula", "formula", "tim", "parsed_tim"}:
            mode0 = "local"
        self._enterprise_ndiag_calibration_report = {"available": False, "mode_requested": mode0}
        self._enterprise_ndiag_guard_report = {"available": False}
        self._enterprise_calibrated_toaerr2 = None
        self._last_white_key = None
        self._last_ndiag = None
        self._last_noise_key = None
        self._last_noise_likelihood = None
        x0 = np.asarray(self.pv.x0 if x0_fast is None else x0_fast, dtype=float).reshape(-1)
        if mode0 == "exact":
            self._enterprise_use_exact_ndiag = True
            self._enterprise_ndiag_mode = "exact"
            self._enterprise_ndiag_calibration_report = {
                "available": True,
                "mode": "exact",
                "note": "enterprise get_ndiag(params) is called for each new white-noise vector",
            }
            return dict(self._enterprise_ndiag_calibration_report)
        if mode0 == "local":
            self._enterprise_use_exact_ndiag = False
            self._enterprise_ndiag_mode = "local"
            local0 = self._local_formula_ndiag(x0, calibrated=False)
            self._enterprise_ndiag_calibration_report = {
                "available": True,
                "mode": "local",
                "local_x0_summary": _summary_stats(local0),
                "note": "uses parsed TIM errors directly; no enterprise get_ndiag calls in loglike",
            }
            return dict(self._enterprise_ndiag_calibration_report)
        # Default: derive the effective per-TOA error variance from enterprise at x0.
        if self._enterprise_ndiag_signal_collection is None:
            self._enterprise_use_exact_ndiag = False
            self._enterprise_ndiag_mode = "local"
            self._enterprise_ndiag_calibration_report = {
                "available": False,
                "mode": "local",
                "error": "enterprise SignalCollection unavailable for Ndiag setup; falling back to parsed TIM errors",
            }
            return dict(self._enterprise_ndiag_calibration_report)
        self._enterprise_use_exact_ndiag = True
        exact0 = self._enterprise_exact_ndiag_uncached(x0)
        if exact0 is None:
            self._enterprise_use_exact_ndiag = False
            self._enterprise_ndiag_mode = "local"
            self._enterprise_ndiag_calibration_report = {
                "available": False,
                "mode": "local",
                "error": "enterprise get_ndiag(x0) unavailable; falling back to parsed TIM errors",
            }
            return dict(self._enterprise_ndiag_calibration_report)
        err2 = np.empty_like(self.err_sec)
        rows: list[dict[str, Any]] = []
        ok = True
        for b, mask in self.backend_masks.items():
            efac_name = f"{self.pulsar}_{b}_efac"
            equad_name = f"{self.pulsar}_{b}_log10_t2equad"
            if efac_name not in self._idx or equad_name not in self._idx:
                ok = False
                rows.append({"backend": b, "ok": False, "error": "missing efac/equad parameter"})
                continue
            efac = float(x0[self._idx[efac_name]])
            logeq = float(x0[self._idx[equad_name]])
            equad2 = float((10.0 ** logeq) ** 2)
            denom = efac ** 2
            derived = np.asarray(exact0[mask] / denom - equad2, dtype=float)
            good = bool(np.all(np.isfinite(derived)) and np.all(derived > 0.0))
            if not good:
                ok = False
            err2[mask] = np.maximum(derived, 0.0)
            parsed = self.err_sec[mask] ** 2
            rows.append({
                "backend": b,
                "ok": good,
                "n_toas": int(np.sum(mask)),
                "efac_x0": efac,
                "log10_t2equad_x0": logeq,
                "derived_toaerr2_summary": _summary_stats(derived),
                "parsed_toaerr2_summary": _summary_stats(parsed),
                "derived_minus_parsed_rms": float(np.sqrt(np.mean((derived - parsed) ** 2))) if derived.size else 0.0,
                "derived_minus_parsed_max_abs": float(np.max(np.abs(derived - parsed))) if derived.size else 0.0,
            })
        if not ok:
            self._enterprise_use_exact_ndiag = True
            self._enterprise_ndiag_mode = "exact"
            self._enterprise_ndiag_calibration_report = {
                "available": False,
                "mode": "exact",
                "error": "calibrated local ndiag produced invalid per-TOA variances; falling back to exact enterprise get_ndiag",
                "backend_rows": rows,
            }
            return dict(self._enterprise_ndiag_calibration_report)
        self._enterprise_calibrated_toaerr2 = err2.astype(float, copy=True)
        local0 = self._local_formula_ndiag(x0, calibrated=True)
        cmp0 = _array_compare(exact0, local0, name="enterprise_get_ndiag_x0_vs_calibrated_local")
        guard_rows: list[dict[str, Any]] = []
        guard_ok = True
        rng = np.random.default_rng(12022)
        for j in range(max(0, int(guard_draws))):
            xg = x0.copy()
            # Deterministic small white-only perturbations inside bounds.
            for idx in self._white_indices:
                spec = self.pv.specs[int(idx)]
                lo, hi = float(spec.lower), float(spec.upper)
                step = min(0.05 * (hi - lo), 0.02 + 0.02 * abs(float(xg[int(idx)])))
                xg[int(idx)] = float(np.clip(xg[int(idx)] + rng.normal(scale=step), lo, hi))
            exact = self._enterprise_exact_ndiag_uncached(xg)
            local = self._local_formula_ndiag(xg, calibrated=True)
            cmp = _array_compare(exact, local, name=f"enterprise_get_ndiag_guard_{j+1}_vs_calibrated_local") if exact is not None else {"available": False, "error": "enterprise get_ndiag unavailable"}
            max_abs = float(cmp.get("max_absdiff", float("inf"))) if cmp.get("available") else float("inf")
            guard_rows.append({"draw": int(j + 1), "max_absdiff": max_abs, "rms_absdiff": cmp.get("rms_absdiff"), "ok": bool(max_abs <= float(guard_tol))})
            if not guard_rows[-1]["ok"]:
                guard_ok = False
        self._enterprise_ndiag_guard_report = {
            "available": True,
            "guard_draws": int(max(0, int(guard_draws))),
            "guard_tol": float(guard_tol),
            "ok": bool(guard_ok),
            "rows": guard_rows,
        }
        if not guard_ok:
            self._enterprise_ndiag_guard_failures += 1
            self._enterprise_use_exact_ndiag = True
            self._enterprise_ndiag_mode = "exact_guard_fallback"
            self._enterprise_ndiag_calibration_report = {
                "available": True,
                "mode": "exact_guard_fallback",
                "x0_compare": cmp0,
                "guard": self._enterprise_ndiag_guard_report,
                "backend_rows": rows,
                "note": "calibrated local ndiag failed guard draws; using exact enterprise get_ndiag in loglike",
            }
            self._enterprise_calibrated_toaerr2 = None
            return dict(self._enterprise_ndiag_calibration_report)
        self._enterprise_use_exact_ndiag = False
        self._enterprise_ndiag_mode = "calibrated_local"
        self._enterprise_ndiag_calibration_report = {
            "available": True,
            "mode": "calibrated_local",
            "x0_compare": cmp0,
            "guard": self._enterprise_ndiag_guard_report,
            "backend_rows": rows,
            "note": "per-TOA effective error variances calibrated from enterprise get_ndiag(x0); no enterprise get_ndiag calls in loglike after calibration",
        }
        self._last_white_key = None
        self._last_ndiag = None
        self._last_noise_key = None
        self._last_noise_likelihood = None
        return dict(self._enterprise_ndiag_calibration_report)


    def calibrate_enterprise_delay(
        self,
        *,
        signal_collection: Any,
        pv: ParameterVector,
        x0_enterprise: Array,
        enterprise_names: list[str],
        eps: float = 1.0e-4,
        validation_eps: float = 0.25,
        validation_tol: float = 1.0e-8,
    ) -> dict[str, Any]:
        """Calibrate a finite-difference timing-delay Jacobian.

        The real J0030 diagnostics showed that enterprise ``get_delay`` is
        locally linear in the F0/F1 enterprise timing coordinates to numerical
        precision, while the static TEMPO2 design-matrix convention can be off
        by microseconds because of column/sign/scale/reference conventions.

        This calibrator therefore uses enterprise ``get_delay`` only at setup to
        measure the Jacobian directly in the exact coordinates used by PTABlox:

            delay(z) ~= delay0 + J_delay @ (z - z0)

        It tries several central-difference steps and validates each candidate
        against held-out probes.  The selected Jacobian is then used in
        ``loglike()`` with no enterprise/libstempo calls in the hot loop.
        """
        try:
            x0 = np.asarray(x0_enterprise, dtype=float).reshape(-1)
            name_to_i = {str(n): i for i, n in enumerate(enterprise_names)}
            z0 = np.asarray([x0[name_to_i[_timing_scalar_name(self.pulsar, i)]] for i in range(len(self.timing_params))], dtype=float)
            params0 = pv.to_dict(x0)
            delay0 = _as_vector_or_none(signal_collection.get_delay(params0))
            if delay0 is None or delay0.size != self.toa_table.nobs:
                raise ValueError("enterprise get_delay(params0) did not return an nobs vector")

            def delay_at_z(z: Array) -> Array:
                xprobe = x0.copy()
                zz = np.asarray(z, dtype=float).reshape(-1)
                for jj in range(len(self.timing_params)):
                    pname = _timing_scalar_name(self.pulsar, jj)
                    xprobe[int(name_to_i[pname])] = float(zz[jj])
                val = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xprobe)))
                if val is None or val.shape != delay0.shape:
                    raise ValueError("enterprise get_delay validation returned invalid shape")
                return np.asarray(val, dtype=float).reshape(-1)

            # Candidate steps in dimensionless enterprise timing coordinates.
            # Include the requested eps but also robust steps identified by the
            # design-matrix diagnostic.  Tiny steps can be numerically fragile;
            # moderate steps are better for F0/F1 because get_delay is linear.
            steps: list[float] = []
            for val in [eps, 1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2, 2.5e-1, 5.0e-1]:
                try:
                    vv = abs(float(val))
                except Exception:
                    continue
                if np.isfinite(vv) and vv > 0.0 and all(abs(vv - u) > 1.0e-15 for u in steps):
                    steps.append(vv)
            if not steps:
                steps = [2.5e-1]

            veps = abs(float(validation_eps)) if np.isfinite(float(validation_eps)) and float(validation_eps) != 0.0 else 2.5e-1
            probes: list[Array] = [z0]
            for j in range(len(self.timing_params)):
                zp = z0.copy(); zp[j] += veps
                zm = z0.copy(); zm[j] -= veps
                probes.extend([zp, zm])
            if len(self.timing_params) >= 2:
                zpp = z0.copy(); zpp[:2] += veps
                zpm = z0.copy(); zpm[0] += veps; zpm[1] -= veps
                probes.extend([zpp, zpm])

            candidates: list[dict[str, Any]] = []
            best: dict[str, Any] | None = None
            best_J: Array | None = None
            best_rows: list[dict[str, Any]] | None = None
            for step in steps:
                J = np.empty((delay0.size, len(self.timing_params)), dtype=float)
                rows: list[dict[str, Any]] = []
                ok = True
                try:
                    for j, p in enumerate(self.timing_params):
                        pname = _timing_scalar_name(self.pulsar, j)
                        zp = z0.copy(); zm = z0.copy()
                        zp[j] += step; zm[j] -= step
                        dp = delay_at_z(zp)
                        dm = delay_at_z(zm)
                        col = (dp - dm) / (2.0 * step)
                        J[:, j] = col
                        rows.append({
                            "name": str(p),
                            "parameter": str(pname),
                            "eps": float(step),
                            "column_rms": float(np.sqrt(np.mean(col * col))),
                            "column_max_abs": float(np.max(np.abs(col))),
                            "column_norm": float(np.linalg.norm(col)),
                        })
                    max_abs = 0.0
                    rms_vals: list[float] = []
                    for zprobe in probes:
                        dz = np.asarray(zprobe, dtype=float).reshape(-1) - z0
                        pred = np.asarray(delay0, dtype=float).reshape(-1) + J @ dz
                        exact = delay_at_z(zprobe)
                        diff = pred - exact
                        max_abs = max(max_abs, float(np.max(np.abs(diff))))
                        rms_vals.append(float(np.sqrt(np.mean(diff * diff))))
                    score = float(max_abs)
                    rec = {
                        "eps": float(step),
                        "ok": True,
                        "max_abs_diff_get_delay": float(max_abs),
                        "rms_diff_get_delay_max_probe": float(max(rms_vals) if rms_vals else 0.0),
                        "n_validation_points": int(len(probes)),
                        "score": score,
                    }
                except Exception as exc:
                    ok = False
                    rec = {
                        "eps": float(step),
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "score": float("inf"),
                    }
                candidates.append(dict(rec))
                if ok and (best is None or float(rec["score"]) < float(best.get("score", float("inf")))):
                    best = dict(rec)
                    best_J = J.astype(float, copy=True)
                    best_rows = list(rows)

            if best is None or best_J is None or best_rows is None:
                raise ValueError("finite-difference timing-delay Jacobian failed for all candidate steps")
            passed = bool(float(best.get("score", float("inf"))) <= float(validation_tol))
            if not passed:
                raise ValueError(
                    "finite-difference timing-delay Jacobian validation exceeded tolerance: "
                    f"score={best.get('score')} tol={validation_tol} best_eps={best.get('eps')}"
                )

            ref_resid = None
            ref_source = "libstempo_reference_residuals"
            try:
                candidate = getattr(signal_collection, "_residuals")
                if callable(candidate):
                    candidate = candidate()
                ref = _as_vector_or_none(candidate)
                if ref is not None and ref.size == self.toa_table.nobs:
                    ref_resid = ref.astype(float, copy=True)
                    ref_source = "enterprise_signal_collection._residuals"
            except Exception:
                ref_resid = None
            self._enterprise_reference_residuals = ref_resid
            self._enterprise_reference_residual_source = ref_source
            self._enterprise_ndiag_signal_collection = signal_collection
            self._enterprise_ndiag_pv = pv
            self._enterprise_ndiag_x0 = x0.astype(float, copy=True)
            self._enterprise_ndiag_name_to_i = name_to_i
            self._enterprise_delay_exact_signal_collection = None
            self._enterprise_delay_exact_pv = pv
            self._enterprise_delay_exact_x0 = x0.astype(float, copy=True)
            self._enterprise_delay_exact_name_to_i = name_to_i
            self._enterprise_delay_exact_calls = 0
            self._enterprise_omit_gaussian_normalization = True
            self._enterprise_delay_offset = delay0.astype(float, copy=True)
            self._enterprise_delay_jacobian = best_J.astype(float, copy=True)
            self._enterprise_delay_hessian = None
            self._enterprise_delay_poly_exponents = None
            self._enterprise_delay_poly_coefficients = None
            self._enterprise_delay_poly_degree = None
            self._enterprise_delay_design_matrix = None
            self._enterprise_delay_design_sign = None
            self._enterprise_delay_design_columns = None
            self._enterprise_delay_design_validation = {"available": False}
            self._enterprise_delay_direct_t2pulsar = None
            self._enterprise_delay_direct_base = None
            self._enterprise_delay_reference_z = z0.astype(float, copy=True)
            self._last_timing_z = None
            self._last_residual = None
            self._enterprise_delay_calibration_report = {
                "available": True,
                "mode": "enterprise_get_delay_fd_jacobian",
                "reference_z": [float(v) for v in z0],
                "delay0_summary": _summary_stats(delay0),
                "jacobian_summary": _summary_stats(best_J),
                "reference_residual_source": ref_source,
                "reference_residual_summary": _summary_stats(ref_resid) if ref_resid is not None else _summary_stats(self.engine.reference_residuals()),
                "columns": best_rows,
                "selected_eps": float(best.get("eps")),
                "validation_eps": float(veps),
                "validation_tol": float(validation_tol),
                "validation": dict(best),
                "finite_difference_candidates": candidates,
                "setup_get_delay_evaluations": int(1 + len(steps) * (2 * len(self.timing_params) + len(probes))),
                "note": "production fast mode: finite-difference enterprise get_delay Jacobian measured at setup; no enterprise/libstempo calls inside loglike",
            }
        except Exception as exc:
            self._enterprise_delay_calibration_report = {"available": False, "mode": "enterprise_get_delay_fd_jacobian", "error": f"{type(exc).__name__}: {exc}"}
        return dict(self._enterprise_delay_calibration_report)



    @staticmethod
    def _poly_exponents(npar: int, degree: int) -> list[tuple[int, ...]]:
        """Return multivariate monomial exponents up to total degree."""
        npar = int(npar)
        degree = int(degree)
        out: list[tuple[int, ...]] = []
        cur = [0] * npar
        def rec(i: int, remaining: int) -> None:
            if i == npar - 1:
                cur[i] = remaining
                out.append(tuple(cur))
                return
            for v in range(remaining + 1):
                cur[i] = v
                rec(i + 1, remaining - v)
        for total in range(degree + 1):
            rec(0, total)
        return out

    @staticmethod
    def _poly_design(points: Array, exponents: list[tuple[int, ...]]) -> Array:
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        A = np.empty((pts.shape[0], len(exponents)), dtype=float)
        for c, exp in enumerate(exponents):
            col = np.ones(pts.shape[0], dtype=float)
            for j, power in enumerate(exp):
                if power:
                    col *= pts[:, j] ** int(power)
            A[:, c] = col
        return A

    def calibrate_enterprise_delay_polynomial(
        self,
        *,
        signal_collection: Any,
        pv: ParameterVector,
        x0_enterprise: Array,
        enterprise_names: list[str],
        eps: float = 0.5,
        degree: int = 4,
        grid_radius: int = 2,
    ) -> dict[str, Any]:
        """Calibrate a local polynomial enterprise get_delay surrogate.

        This is the production no-enterprise-in-loglike timing surrogate.  The
        quadratic Taylor model reduced real J0030 fast-mode drift but was still
        too crude.  For the 2D F0/F1 block, a dense tensor grid fit is cheap at
        setup and provides a wider local trust region than derivatives at a
        single point.  The likelihood loop evaluates only polynomial basis terms.
        """
        try:
            x0 = np.asarray(x0_enterprise, dtype=float).reshape(-1)
            name_to_i = {str(n): i for i, n in enumerate(enterprise_names)}
            z0 = np.asarray([x0[name_to_i[_timing_scalar_name(self.pulsar, i)]] for i in range(len(self.timing_params))], dtype=float)
            npar = len(self.timing_params)
            if npar <= 0:
                raise ValueError("no timing parameters available for polynomial delay calibration")
            params0 = pv.to_dict(x0)
            delay0 = _as_vector_or_none(signal_collection.get_delay(params0))
            if delay0 is None or delay0.size != self.toa_table.nobs:
                raise ValueError("enterprise get_delay(params0) did not return an nobs vector")
            step = float(eps)
            if not np.isfinite(step) or step <= 0.0:
                step = 0.5
            degree = int(degree)
            if degree < 1:
                degree = 4
            radius = int(grid_radius)
            if radius < 1:
                radius = 2
            # Keep this intentionally conservative: for F0/F1, degree=4 and
            # radius=3 gives 49 setup evaluations and 15 monomial coefficients.
            if npar > 4:
                raise ValueError("polynomial delay surrogate is only enabled for <=4 timing parameters")
            levels = np.arange(-radius, radius + 1, dtype=float) * step
            mesh = np.meshgrid(*([levels] * npar), indexing="ij")
            points = np.column_stack([m.reshape(-1) for m in mesh])
            exponents = self._poly_exponents(npar, degree)
            A = self._poly_design(points, exponents)
            if A.shape[0] < A.shape[1]:
                raise ValueError(f"polynomial grid underdetermined: samples={A.shape[0]} terms={A.shape[1]}")
            Y = np.empty((points.shape[0], delay0.size), dtype=float)
            timing_indices = [name_to_i[_timing_scalar_name(self.pulsar, j)] for j in range(npar)]
            zero_row = None
            for row, dz in enumerate(points):
                if np.allclose(dz, 0.0, rtol=0.0, atol=0.0):
                    Y[row, :] = delay0
                    zero_row = row
                    continue
                xx = x0.copy()
                for j, idx in enumerate(timing_indices):
                    xx[idx] = z0[j] + dz[j]
                d = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xx)))
                if d is None or d.shape != delay0.shape:
                    raise ValueError(f"enterprise get_delay polynomial grid failed at row {row}")
                Y[row, :] = d
            coeff = np.linalg.lstsq(A, Y, rcond=None)[0]  # (n_terms, nobs)
            fit = A @ coeff
            residual = fit - Y
            # Enterprise SignalCollection raw residual vector is the correct base
            # for residuals = _residuals - get_delay(params).
            ref_resid = None
            ref_source = "libstempo_reference_residuals"
            try:
                candidate = getattr(signal_collection, "_residuals")
                if callable(candidate):
                    candidate = candidate()
                ref = _as_vector_or_none(candidate)
                if ref is not None and ref.size == self.toa_table.nobs:
                    ref_resid = ref.astype(float, copy=True)
                    ref_source = "enterprise_signal_collection._residuals"
            except Exception:
                ref_resid = None
            self._enterprise_reference_residuals = ref_resid
            self._enterprise_reference_residual_source = ref_source
            self._enterprise_ndiag_signal_collection = signal_collection
            self._enterprise_ndiag_pv = pv
            self._enterprise_ndiag_x0 = x0.astype(float, copy=True)
            self._enterprise_ndiag_name_to_i = name_to_i
            self._enterprise_delay_exact_signal_collection = None
            self._enterprise_delay_exact_pv = None
            self._enterprise_delay_exact_x0 = None
            self._enterprise_delay_exact_name_to_i = None
            self._enterprise_delay_exact_calls = 0
            self._enterprise_omit_gaussian_normalization = True
            self._enterprise_delay_offset = None
            self._enterprise_delay_jacobian = None
            self._enterprise_delay_hessian = None
            self._enterprise_delay_poly_exponents = list(exponents)
            self._enterprise_delay_poly_coefficients = coeff.astype(float, copy=True)
            self._enterprise_delay_poly_degree = int(degree)
            self._enterprise_delay_reference_z = z0.astype(float, copy=True)
            self._last_timing_z = None
            self._last_residual = None
            self._enterprise_delay_calibration_report = {
                "available": True,
                "mode": "enterprise_get_delay_polynomial",
                "degree": int(degree),
                "grid_radius": int(radius),
                "grid_step": float(step),
                "reference_z": [float(v) for v in z0],
                "n_terms": int(len(exponents)),
                "n_grid_points": int(points.shape[0]),
                "setup_get_delay_evaluations": int(points.shape[0]),
                "grid_fit_rms": float(np.sqrt(np.mean(residual * residual))),
                "grid_fit_max_abs": float(np.max(np.abs(residual))),
                "grid_fit_norm": float(np.linalg.norm(residual)),
                "delay0_summary": _summary_stats(delay0),
                "coefficient_summary": _summary_stats(coeff),
                "reference_residual_source": ref_source,
                "reference_residual_summary": _summary_stats(ref_resid) if ref_resid is not None else _summary_stats(self.engine.reference_residuals()),
                "exponents": [list(map(int, e)) for e in exponents],
                "note": "production fast mode: local polynomial enterprise get_delay surrogate; no enterprise get_delay calls inside loglike",
            }
        except Exception as exc:
            self._enterprise_delay_calibration_report = {"available": False, "mode": "uncalibrated_raw_libstempo_residuals", "error": f"{type(exc).__name__}: {exc}"}
        return dict(self._enterprise_delay_calibration_report)

    def calibrate_enterprise_delay_quadratic(
        self,
        *,
        signal_collection: Any,
        pv: ParameterVector,
        x0_enterprise: Array,
        enterprise_names: list[str],
        eps: float = 0.25,
    ) -> dict[str, Any]:
        """Calibrate a local quadratic enterprise get_delay surrogate.

        The affine timing-delay surrogate is very fast but produced loglike drift
        of order unity for real J0030 timing proposals.  For the two-dimensional
        F0/F1 block, a quadratic Taylor surrogate is still cheap: it uses
        setup-time enterprise get_delay calls to estimate the Jacobian and the
        symmetric Hessian with central differences, then keeps loglike()
        enterprise-free.
        """
        try:
            x0 = np.asarray(x0_enterprise, dtype=float).reshape(-1)
            name_to_i = {str(n): i for i, n in enumerate(enterprise_names)}
            z0 = np.asarray([x0[name_to_i[_timing_scalar_name(self.pulsar, i)]] for i in range(len(self.timing_params))], dtype=float)
            npar = len(self.timing_params)
            if npar <= 0:
                raise ValueError("no timing parameters available for quadratic delay calibration")
            params0 = pv.to_dict(x0)
            delay0 = _as_vector_or_none(signal_collection.get_delay(params0))
            if delay0 is None or delay0.size != self.toa_table.nobs:
                raise ValueError("enterprise get_delay(params0) did not return an nobs vector")
            step = float(eps)
            if not np.isfinite(step) or step <= 0.0:
                step = 0.25

            # Cache single-axis +/- evaluations for gradient and diagonal Hessian.
            plus: list[Array] = []
            minus: list[Array] = []
            J = np.empty((delay0.size, npar), dtype=float)
            H = np.zeros((delay0.size, npar, npar), dtype=float)
            rows: list[dict[str, Any]] = []
            for j, p in enumerate(self.timing_params):
                pname = _timing_scalar_name(self.pulsar, j)
                idx = name_to_i[pname]
                xp = x0.copy(); xm = x0.copy()
                xp[idx] += step; xm[idx] -= step
                dp = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xp)))
                dm = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xm)))
                if dp is None or dm is None or dp.shape != delay0.shape or dm.shape != delay0.shape:
                    raise ValueError(f"enterprise get_delay finite difference failed for {pname}")
                plus.append(dp); minus.append(dm)
                col = (dp - dm) / (2.0 * step)
                hdiag = (dp - 2.0 * delay0 + dm) / (step * step)
                J[:, j] = col
                H[:, j, j] = hdiag
                rows.append({
                    "name": p,
                    "parameter": pname,
                    "eps": step,
                    "column_rms": float(np.sqrt(np.mean(col * col))),
                    "column_max_abs": float(np.max(np.abs(col))),
                    "column_norm": float(np.linalg.norm(col)),
                    "hessian_diag_rms": float(np.sqrt(np.mean(hdiag * hdiag))),
                    "hessian_diag_max_abs": float(np.max(np.abs(hdiag))),
                })

            # Mixed second derivatives.
            mixed_rows: list[dict[str, Any]] = []
            for j in range(npar):
                for k in range(j + 1, npar):
                    idx_j = name_to_i[_timing_scalar_name(self.pulsar, j)]
                    idx_k = name_to_i[_timing_scalar_name(self.pulsar, k)]
                    xpp = x0.copy(); xpm = x0.copy(); xmp = x0.copy(); xmm = x0.copy()
                    xpp[idx_j] += step; xpp[idx_k] += step
                    xpm[idx_j] += step; xpm[idx_k] -= step
                    xmp[idx_j] -= step; xmp[idx_k] += step
                    xmm[idx_j] -= step; xmm[idx_k] -= step
                    dpp = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xpp)))
                    dpm = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xpm)))
                    dmp = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xmp)))
                    dmm = _as_vector_or_none(signal_collection.get_delay(pv.to_dict(xmm)))
                    if any(d is None or d.shape != delay0.shape for d in (dpp, dpm, dmp, dmm)):
                        raise ValueError(f"enterprise get_delay mixed finite difference failed for {j},{k}")
                    hmix = (dpp - dpm - dmp + dmm) / (4.0 * step * step)
                    H[:, j, k] = hmix
                    H[:, k, j] = hmix
                    mixed_rows.append({
                        "parameters": [_timing_scalar_name(self.pulsar, j), _timing_scalar_name(self.pulsar, k)],
                        "eps": step,
                        "hessian_mixed_rms": float(np.sqrt(np.mean(hmix * hmix))),
                        "hessian_mixed_max_abs": float(np.max(np.abs(hmix))),
                    })

            # Enterprise SignalCollection raw residual vector is the correct base
            # for residuals = _residuals - get_delay(params).
            ref_resid = None
            ref_source = "libstempo_reference_residuals"
            try:
                candidate = getattr(signal_collection, "_residuals")
                if callable(candidate):
                    candidate = candidate()
                ref = _as_vector_or_none(candidate)
                if ref is not None and ref.size == self.toa_table.nobs:
                    ref_resid = ref.astype(float, copy=True)
                    ref_source = "enterprise_signal_collection._residuals"
            except Exception:
                ref_resid = None
            self._enterprise_reference_residuals = ref_resid
            self._enterprise_reference_residual_source = ref_source
            self._enterprise_ndiag_signal_collection = signal_collection
            self._enterprise_ndiag_pv = pv
            self._enterprise_ndiag_x0 = x0.astype(float, copy=True)
            self._enterprise_ndiag_name_to_i = name_to_i
            self._enterprise_delay_exact_signal_collection = None
            self._enterprise_delay_exact_pv = None
            self._enterprise_delay_exact_x0 = None
            self._enterprise_delay_exact_name_to_i = None
            self._enterprise_delay_exact_calls = 0
            self._enterprise_omit_gaussian_normalization = True
            self._enterprise_delay_offset = delay0.astype(float, copy=True)
            self._enterprise_delay_jacobian = J.astype(float, copy=True)
            self._enterprise_delay_hessian = H.astype(float, copy=True)
            self._enterprise_delay_poly_exponents = None
            self._enterprise_delay_poly_coefficients = None
            self._enterprise_delay_poly_degree = None
            self._enterprise_delay_design_matrix = None
            self._enterprise_delay_design_sign = None
            self._enterprise_delay_design_columns = None
            self._enterprise_delay_design_validation = {"available": False}
            self._enterprise_delay_reference_z = z0.astype(float, copy=True)
            self._last_timing_z = None
            self._last_residual = None
            self._enterprise_delay_calibration_report = {
                "available": True,
                "mode": "enterprise_get_delay_quadratic",
                "reference_z": [float(v) for v in z0],
                "delay0_summary": _summary_stats(delay0),
                "jacobian_summary": _summary_stats(J),
                "hessian_summary": _summary_stats(H),
                "reference_residual_source": ref_source,
                "reference_residual_summary": _summary_stats(ref_resid) if ref_resid is not None else _summary_stats(self.engine.reference_residuals()),
                "columns": rows,
                "mixed_columns": mixed_rows,
                "eps": step,
                "setup_get_delay_evaluations": int(1 + 2 * npar + 4 * (npar * (npar - 1) // 2)),
                "note": "production fast mode: local quadratic enterprise get_delay surrogate; no enterprise get_delay calls inside loglike",
            }
        except Exception as exc:
            self._enterprise_delay_calibration_report = {"available": False, "mode": "uncalibrated_raw_libstempo_residuals", "error": f"{type(exc).__name__}: {exc}"}
        return dict(self._enterprise_delay_calibration_report)

    def _residuals(self, z: Array) -> Array:
        z = np.asarray(z, dtype=float).reshape(-1)
        if self._last_timing_z is not None and np.array_equal(z, self._last_timing_z):
            self.residual_cache_hits += 1
            return np.asarray(self._last_residual, dtype=float)
        # v0.12.7 deterministic timing-design-matrix bridge: no enterprise or
        # libstempo calls inside loglike() when setup validation passes.
        if self._enterprise_delay_design_matrix is not None and self._enterprise_delay_offset is not None:
            zref = np.zeros_like(z) if self._enterprise_delay_reference_z is None else np.asarray(self._enterprise_delay_reference_z, dtype=float).reshape(-1)
            dz = z - zref
            delay = np.asarray(self._enterprise_delay_offset, dtype=float).reshape(-1) + float(self._enterprise_delay_design_sign or 1.0) * (np.asarray(self._enterprise_delay_design_matrix, dtype=float) @ dz)
            self._enterprise_delay_design_calls += 1
            base = self._enterprise_reference_residuals
            if base is None:
                base = self.engine.reference_residuals()
            r = np.asarray(base, dtype=float).reshape(-1) - delay
        # v0.12.6 direct libstempo bridge: exact enterprise timing delay without
        # SignalCollection.get_delay dispatch overhead, if setup validation passed.
        elif self._enterprise_delay_direct_t2pulsar is not None and self._enterprise_delay_direct_base is not None:
            delay = self._direct_enterprise_get_delay(z)
            base = self._enterprise_reference_residuals
            if base is None:
                base = self._enterprise_delay_direct_base
            r = np.asarray(base, dtype=float).reshape(-1) - delay
        # v0.11.8 exact enterprise get_delay bridge.  This is the parity-correct
        # residual convention for enterprise SignalCollection: _residuals -
        # get_delay(params).  It avoids affine finite-difference error in timing
        # coordinates while keeping custom white/RN Woodbury algebra.
        elif self._enterprise_delay_poly_coefficients is not None and self._enterprise_delay_poly_exponents is not None:
            zref = np.zeros_like(z) if self._enterprise_delay_reference_z is None else np.asarray(self._enterprise_delay_reference_z, dtype=float).reshape(-1)
            dz = z - zref
            A = self._poly_design(dz.reshape(1, -1), self._enterprise_delay_poly_exponents)
            delay = (A @ np.asarray(self._enterprise_delay_poly_coefficients, dtype=float)).reshape(-1)
            base = self._enterprise_reference_residuals
            if base is None:
                base = self.engine.reference_residuals()
            r = np.asarray(base, dtype=float).reshape(-1) - delay
        elif self._enterprise_delay_exact_signal_collection is not None:
            sc = self._enterprise_delay_exact_signal_collection
            # get_delay is deterministic in timing parameters.  Use the helper so
            # fast/enterprise scalar naming stays in one place.
            x_for_params = np.zeros(len(self.pv.names), dtype=float)
            for i, name in enumerate(self.pv.names):
                x_for_params[i] = 0.0
            for j in range(len(self.timing_params)):
                pname = _timing_scalar_name(self.pulsar, j)
                if pname in self._idx:
                    x_for_params[self._idx[pname]] = float(z[j])
            delay = _as_vector_or_none(sc.get_delay(self._enterprise_params_for_fast_x(x_for_params, timing_only=True)))
            if delay is None or delay.size != self.toa_table.nobs:
                raise RuntimeError("enterprise exact get_delay returned invalid residual shape")
            self._enterprise_delay_exact_calls += 1
            base = self._enterprise_reference_residuals
            if base is None:
                base = self.engine.reference_residuals()
            r = np.asarray(base, dtype=float).reshape(-1) - delay
        # If only affine enterprise get_delay calibration is available, mirror the
        # enterprise residual convention with the local surrogate.
        elif self._enterprise_delay_offset is not None and self._enterprise_delay_jacobian is not None:
            zref = np.zeros_like(z) if self._enterprise_delay_reference_z is None else np.asarray(self._enterprise_delay_reference_z, dtype=float).reshape(-1)
            dz = z - zref
            delay = self._enterprise_delay_offset + self._enterprise_delay_jacobian @ dz
            H = getattr(self, "_enterprise_delay_hessian", None)
            if H is not None:
                delay = delay + 0.5 * np.einsum("njk,j,k->n", np.asarray(H, dtype=float), dz, dz)
            base = self._enterprise_reference_residuals
            if base is None:
                base = self.engine.reference_residuals()
            r = np.asarray(base, dtype=float).reshape(-1) - delay
        else:
            r = self.engine.residual_at(z)
        self._last_timing_z = z.copy()
        self._last_residual = r.copy()
        return r

    def _enterprise_params_for_fast_x(self, x: Array, *, timing_only: bool = False) -> dict[str, Any]:
        """Map a fast-parameter vector into the enterprise ParameterVector dict."""
        if timing_only:
            pv = self._enterprise_delay_exact_pv
            xent = None if self._enterprise_delay_exact_x0 is None else self._enterprise_delay_exact_x0.copy()
            name_to_i = self._enterprise_delay_exact_name_to_i or {}
        else:
            pv = self._enterprise_ndiag_pv or self._enterprise_delay_exact_pv
            base_x0 = self._enterprise_ndiag_x0 if self._enterprise_ndiag_x0 is not None else self._enterprise_delay_exact_x0
            xent = None if base_x0 is None else base_x0.copy()
            name_to_i = self._enterprise_ndiag_name_to_i or self._enterprise_delay_exact_name_to_i or {}
        if pv is None or xent is None:
            raise RuntimeError("enterprise setup bridge is incomplete")
        x = np.asarray(x, dtype=float).reshape(-1)
        if timing_only:
            for j in range(len(self.timing_params)):
                fast_name = _timing_scalar_name(self.pulsar, j)
                if fast_name in self._idx and fast_name in name_to_i:
                    xent[int(name_to_i[fast_name])] = float(x[self._idx[fast_name]])
        else:
            for name, i_fast in self._idx.items():
                if name in name_to_i:
                    xent[int(name_to_i[name])] = float(x[int(i_fast)])
        return pv.to_dict(xent)

    def _white_cache_key(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float).reshape(-1)
        idx = np.asarray(self._white_indices if self._white_indices else self._non_timing_indices, dtype=int)
        return x[idx]

    def _noise_cache_key(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float).reshape(-1)
        idx = np.asarray(self._noise_indices if self._noise_indices else self._non_timing_indices, dtype=int)
        return x[idx]

    def _enterprise_exact_ndiag_uncached(self, x: Array) -> Array | None:
        if not self._enterprise_use_exact_ndiag or self._enterprise_ndiag_signal_collection is None:
            return None
        try:
            params = self._enterprise_params_for_fast_x(x, timing_only=False)
            val = self._enterprise_ndiag_signal_collection.get_ndiag(params)
            nd = _diag_or_vector(val)
            if nd is None or nd.size != self.toa_table.nobs:
                raise ValueError("enterprise get_ndiag returned invalid shape")
            self._enterprise_exact_ndiag_calls += 1
            return nd.astype(float, copy=True)
        except Exception:
            return None

    def _white_ndiag(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        key = self._white_cache_key(x)
        if self._last_white_key is not None and np.array_equal(key, self._last_white_key):
            if self._enterprise_use_exact_ndiag:
                self._enterprise_exact_ndiag_cache_hits += 1
            return np.asarray(self._last_ndiag, dtype=float)
        exact_nd = self._enterprise_exact_ndiag_uncached(x)
        if exact_nd is not None:
            self._last_white_key = key.copy()
            self._last_ndiag = exact_nd.copy()
            return exact_nd
        ndiag = self._local_formula_ndiag(x, calibrated=(self._enterprise_ndiag_mode == "calibrated_local"))
        self._enterprise_local_ndiag_calls += 1
        self._last_white_key = key.copy()
        self._last_ndiag = ndiag.copy()
        return ndiag

    def _red_phi(self, x: Array) -> Array:
        gamma = float(x[self._idx.get(f"{self.pulsar}_red_noise_gamma", self._idx.get(f"{self.pulsar}_rn_gamma"))])
        logA = float(x[self._idx.get(f"{self.pulsar}_red_noise_log10_A", self._idx.get(f"{self.pulsar}_rn_log10_A"))])
        return enterprise_powerlaw_phi(self.Ffreqs, log10_A=logA, gamma=gamma, components=2)

    def noise_likelihood(self, x: Array) -> WoodburyGPLikelihood:
        x = np.asarray(x, dtype=float)
        key = self._noise_cache_key(x)
        if self._last_noise_key is not None and np.array_equal(key, self._last_noise_key):
            self.noise_likelihood_cache_hits += 1
            return self._last_noise_likelihood
        like = WoodburyGPLikelihood(ndiag=self._white_ndiag(x), F=self.F, phi_diag=self._red_phi(x))
        self._last_noise_key = key.copy()
        self._last_noise_likelihood = like
        return like

    def loglike(self, x: Array) -> float:
        self.loglike_calls += 1
        x = np.asarray(x, dtype=float)
        try:
            r = self._residuals(self._timing_z(x))
            ll = self.noise_likelihood(x).loglike(r)
            if self._enterprise_omit_gaussian_normalization:
                ll += 0.5 * float(r.size) * float(np.log(2.0 * np.pi))
            return float(ll)
        except Exception:
            return -np.inf

    def report(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "pulsar": self.pulsar,
            "nobs": int(self.toa_table.nobs),
            "nfreq": int(self.nfreq),
            "ncoeff": int(self.F.shape[1]),
            "Tspan_seconds": float(getattr(self, "Tspan_seconds", np.ptp(self.toas_seconds))),
            "fourier_time_origin": "absolute_mjd_seconds_enterprise_convention",
            "toa_order_source": str(getattr(self, "_toa_order_source", "unknown")),
            "libstempo_load_dofit_requested": bool(getattr(self.engine, "_libstempo_dofit_requested", False)),
            "libstempo_load_dofit_applied": bool(getattr(self.engine, "_libstempo_dofit_applied", False)),
            "libstempo_load_kwargs": dict(getattr(self.engine, "_libstempo_load_kwargs", {})),
            "libstempo_loader_report": getattr(self.engine, "_libstempo_loader_report", None),
            "white_noise_convention": "T2EQUAD: efac^2 * (toaerr^2 + equad^2)",
            "timing_scale_convention": "enterprise_tmparams_orig_parfile_errors_when_available",
            "timing_scale_report": list(getattr(self.engine, "_fast_enterprise_timing_scale_report", [])),
            "enterprise_delay_calibration": dict(getattr(self, "_enterprise_delay_calibration_report", {"available": False})),
            "residual_convention": (
                "enterprise_signal_collection_residuals_minus_design_matrix_get_delay"
                if getattr(self, "_enterprise_delay_design_matrix", None) is not None else
                "enterprise_signal_collection_residuals_minus_libstempo_direct_get_delay"
                if getattr(self, "_enterprise_delay_direct_t2pulsar", None) is not None else
                "enterprise_signal_collection_residuals_minus_enterprise_get_delay_exact"
                if getattr(self, "_enterprise_delay_exact_signal_collection", None) is not None and getattr(self, "_enterprise_reference_residuals", None) is not None else
                "raw_residuals_minus_enterprise_get_delay_exact"
                if getattr(self, "_enterprise_delay_exact_signal_collection", None) is not None else
                "enterprise_signal_collection_residuals_minus_enterprise_get_delay_polynomial"
                if getattr(self, "_enterprise_delay_poly_coefficients", None) is not None and getattr(self, "_enterprise_reference_residuals", None) is not None else
                "raw_residuals_minus_enterprise_get_delay_polynomial"
                if getattr(self, "_enterprise_delay_poly_coefficients", None) is not None else
                "enterprise_signal_collection_residuals_minus_enterprise_get_delay_quadratic"
                if getattr(self, "_enterprise_delay_hessian", None) is not None and getattr(self, "_enterprise_reference_residuals", None) is not None else
                "raw_residuals_minus_enterprise_get_delay_quadratic"
                if getattr(self, "_enterprise_delay_hessian", None) is not None else
                "enterprise_signal_collection_residuals_minus_enterprise_get_delay_fd_jacobian"
                if getattr(self, "_enterprise_delay_calibration_report", {}).get("mode") == "enterprise_get_delay_fd_jacobian" and getattr(self, "_enterprise_reference_residuals", None) is not None else
                "enterprise_signal_collection_residuals_minus_enterprise_get_delay_affine"
                if getattr(self, "_enterprise_delay_calibration_report", {}).get("available") and getattr(self, "_enterprise_reference_residuals", None) is not None else
                "raw_residuals_minus_enterprise_get_delay_fd_jacobian"
                if getattr(self, "_enterprise_delay_calibration_report", {}).get("mode") == "enterprise_get_delay_fd_jacobian" else
                "raw_residuals_minus_enterprise_get_delay_affine"
                if getattr(self, "_enterprise_delay_calibration_report", {}).get("available") else
                "raw_libstempo_residuals_mutated_timing"
            ),
            "enterprise_reference_residual_source": str(getattr(self, "_enterprise_reference_residual_source", "unknown")),
            "enterprise_delay_exact_calls": int(getattr(self, "_enterprise_delay_exact_calls", 0)),
            "enterprise_delay_direct_calls": int(getattr(self, "_enterprise_delay_direct_calls", 0)),
            "enterprise_delay_direct_validation": dict(getattr(self, "_enterprise_delay_direct_validation", {"available": False})),
            "enterprise_delay_design_calls": int(getattr(self, "_enterprise_delay_design_calls", 0)),
            "enterprise_delay_design_validation": dict(getattr(self, "_enterprise_delay_design_validation", {"available": False})),
            "enterprise_ndiag_mode": str(getattr(self, "_enterprise_ndiag_mode", "unknown")),
            "enterprise_ndiag_calibration": dict(getattr(self, "_enterprise_ndiag_calibration_report", {"available": False})),
            "enterprise_ndiag_guard": dict(getattr(self, "_enterprise_ndiag_guard_report", {"available": False})),
            "enterprise_exact_ndiag_enabled": bool(getattr(self, "_enterprise_use_exact_ndiag", False)),
            "enterprise_exact_ndiag_calls": int(getattr(self, "_enterprise_exact_ndiag_calls", 0)),
            "enterprise_exact_ndiag_cache_hits": int(getattr(self, "_enterprise_exact_ndiag_cache_hits", 0)),
            "enterprise_local_ndiag_calls": int(getattr(self, "_enterprise_local_ndiag_calls", 0)),
            "enterprise_ndiag_guard_failures": int(getattr(self, "_enterprise_ndiag_guard_failures", 0)),
            "noise_likelihood_cache_hits": int(getattr(self, "noise_likelihood_cache_hits", 0)),
            "noise_cache_indices": [int(i) for i in getattr(self, "_noise_indices", [])],
            "white_cache_indices": [int(i) for i in getattr(self, "_white_indices", [])],
            "gaussian_normalization_convention": "enterprise_omits_nlog2pi" if getattr(self, "_enterprise_omit_gaussian_normalization", False) else "full_gaussian_includes_nlog2pi",
            "enterprise_calls_inside_loglike": bool(getattr(self, "_enterprise_delay_exact_signal_collection", None) is not None or getattr(self, "_enterprise_delay_direct_t2pulsar", None) is not None or getattr(self, "_enterprise_use_exact_ndiag", False)),
            "production_fast_mode": ("design_matrix_get_delay" if getattr(self, "_enterprise_delay_design_matrix", None) is not None else ("direct_libstempo_get_delay" if getattr(self, "_enterprise_delay_direct_t2pulsar", None) is not None else ("fd_jacobian_get_delay" if getattr(self, "_enterprise_delay_calibration_report", {}).get("mode") == "enterprise_get_delay_fd_jacobian" else ("no_enterprise_calls_in_loglike" if not bool(getattr(self, "_enterprise_delay_exact_signal_collection", None) is not None or getattr(self, "_enterprise_use_exact_ndiag", False)) else "hybrid_enterprise_bridge")))), 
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


def _signal_collection_from_built(built: Any) -> Any:
    pta = getattr(built.model, "pta", None) or getattr(built.target, "pta", None)
    scs = getattr(pta, "_signalcollections", None)
    if not scs:
        raise AttributeError("enterprise PTA has no _signalcollections")
    return scs[0]


def calibrate_fast_target_from_built(
    fast: FastSinglePulsarWoodburyTarget,
    built: Any,
    *,
    eps: float = 1.0e-4,
    mode: str = "exact",
    ndiag_mode: str = "calibrated_local",
    ndiag_guard_draws: int = 4,
    ndiag_guard_tol: float = 1.0e-8,
) -> dict[str, Any]:
    """Calibrate fast residuals to enterprise SignalCollection.get_delay.

    ``mode='exact'`` (default from v0.11.8) keeps a SignalCollection reference
    and evaluates deterministic timing delay exactly for each timing vector.
    ``mode='direct'`` computes the enterprise timing delay through the live
    enterprise libstempo pulsar, bypassing SignalCollection.get_delay.
    ``mode='fd_jacobian'``/``affine`` measures a finite-difference Jacobian once and uses it in the no-enterprise-call-in-loop path.
    ``mode='none'`` leaves the libstempo mutated-residual convention.
    """
    mode = str(mode or "exact").lower()
    try:
        sc = _signal_collection_from_built(built)
        if mode in {"none", "off", "disabled"}:
            fast._enterprise_delay_calibration_report = {"available": False, "mode": "uncalibrated_raw_libstempo_residuals"}
            return dict(fast._enterprise_delay_calibration_report)
        if mode in {"design", "design_matrix", "m_matrix", "mmat", "timing_design", "linear_timing", "precomputed_timing"}:
            enterprise_pulsar = getattr(getattr(built, "model", None), "pulsar", None)
            rep = fast.attach_enterprise_delay_design_matrix(
                signal_collection=sc,
                enterprise_pulsar=enterprise_pulsar,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                ndiag_mode=ndiag_mode,
                ndiag_guard_draws=int(ndiag_guard_draws),
                ndiag_guard_tol=float(ndiag_guard_tol),
                validation_eps=(0.25 if (not np.isfinite(float(eps)) or float(eps) <= 1.0e-3) else float(eps)),
                validation_tol=1.0e-8,
                allow_unvalidated=False,
            )
            if rep.get("available"):
                return rep
            design_error = rep.get("error", "timing design matrix get_delay unavailable or failed validation")
            rep = fast.attach_enterprise_delay_exact(
                signal_collection=sc,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                ndiag_mode=ndiag_mode,
                ndiag_guard_draws=int(ndiag_guard_draws),
                ndiag_guard_tol=float(ndiag_guard_tol),
            )
            if rep.get("available"):
                rep = dict(rep)
                rep["design_matrix_mode_error"] = design_error
                fast._enterprise_delay_calibration_report = rep
                return rep
        if mode in {"direct", "libstempo_direct", "direct_libstempo", "fast_get_delay", "get_delay_direct"}:
            enterprise_pulsar = getattr(getattr(built, "model", None), "pulsar", None)
            rep = fast.attach_enterprise_delay_libstempo_direct(
                signal_collection=sc,
                enterprise_pulsar=enterprise_pulsar,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                ndiag_mode=ndiag_mode,
                ndiag_guard_draws=int(ndiag_guard_draws),
                ndiag_guard_tol=float(ndiag_guard_tol),
                validation_eps=(0.25 if (not np.isfinite(float(eps)) or float(eps) <= 1.0e-3) else float(eps)),
                validation_tol=1.0e-10,
            )
            if rep.get("available"):
                return rep
            # Fall back to exact SignalCollection bridge if direct validation is
            # unavailable or not exact enough.  Preserve the direct failure.
            exact_error = rep.get("error", "direct libstempo get_delay unavailable")
            rep = fast.attach_enterprise_delay_exact(
                signal_collection=sc,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                ndiag_mode=ndiag_mode,
                ndiag_guard_draws=int(ndiag_guard_draws),
                ndiag_guard_tol=float(ndiag_guard_tol),
            )
            if rep.get("available"):
                rep = dict(rep)
                rep["direct_mode_error"] = exact_error
                fast._enterprise_delay_calibration_report = rep
                return rep
        if mode in {"exact", "enterprise_exact", "get_delay_exact"}:
            rep = fast.attach_enterprise_delay_exact(
                signal_collection=sc,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                ndiag_mode=ndiag_mode,
                ndiag_guard_draws=int(ndiag_guard_draws),
                ndiag_guard_tol=float(ndiag_guard_tol),
            )
            if rep.get("available"):
                return rep
            # Fall back to affine below; preserve the exact failure in report.
            exact_error = rep.get("error")
        else:
            exact_error = None
        if mode in {"fd", "fd_jacobian", "finite_difference", "finite_difference_jacobian", "linear_fd", "affine", "linear", "local_affine"}:
            fd_eps = float(eps)
            if not np.isfinite(fd_eps) or fd_eps <= 0.0:
                fd_eps = 0.25
            rep = fast.calibrate_enterprise_delay(
                signal_collection=sc,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                eps=fd_eps,
                validation_eps=(0.25 if (not np.isfinite(fd_eps) or fd_eps <= 1.0e-3) else max(0.25, fd_eps)),
                validation_tol=1.0e-8,
            )
        elif mode in {"polynomial", "poly", "poly4", "quartic", "local_polynomial", "cubic", "poly3"}:
            peps = float(eps)
            if not np.isfinite(peps) or peps <= 1.0e-3:
                peps = 0.5
            sampler_cfg = getattr(built, 'config', {}) if False else {}
            degree = 3 if mode in {"cubic", "poly3"} else 4
            rep = fast.calibrate_enterprise_delay_polynomial(
                signal_collection=sc,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                eps=peps,
                degree=degree,
                grid_radius=2,
            )
        elif mode in {"quadratic", "quad", "taylor2", "second_order", "local_quadratic"}:
            # Quadratic finite differences need a visible step in dimensionless
            # timing coordinates.  Preserve explicit large user values, but do
            # not inherit the tiny affine default (1e-4), which is numerically
            # fragile for second derivatives.
            qeps = float(eps)
            if not np.isfinite(qeps) or qeps <= 1.0e-3:
                qeps = 0.25
            rep = fast.calibrate_enterprise_delay_quadratic(
                signal_collection=sc,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                eps=qeps,
            )
        else:
            rep = fast.calibrate_enterprise_delay(
                signal_collection=sc,
                pv=built.pv,
                x0_enterprise=np.asarray(built.pv.x0, dtype=float),
                enterprise_names=list(built.pv.names),
                eps=float(eps),
            )
        if rep.get("available"):
            # Configure white-noise parity locally, but do not attach exact timing
            # get_delay.  This is the actual production fast path: setup may use
            # enterprise for calibration/guarding, loglike does not.
            x0 = np.asarray(built.pv.x0, dtype=float)
            name_to_i = {str(n): i for i, n in enumerate(built.pv.names)}
            x0_fast = np.asarray([x0[name_to_i[n]] if n in name_to_i else fast.pv.x0[i] for i, n in enumerate(fast.pv.names)], dtype=float)
            ndiag_report = fast.configure_enterprise_ndiag_mode(
                mode=ndiag_mode,
                x0_fast=x0_fast,
                guard_draws=int(ndiag_guard_draws),
                guard_tol=float(ndiag_guard_tol),
            )
            rep = dict(rep)
            rep["ndiag_calibration"] = ndiag_report
            if exact_error:
                rep["exact_mode_error"] = exact_error
            fast._enterprise_delay_calibration_report = rep
        return rep
    except Exception as exc:
        fast._enterprise_delay_calibration_report = {
            "available": False,
            "mode": "uncalibrated_raw_libstempo_residuals",
            "error": f"{type(exc).__name__}: {exc}",
        }
        return dict(fast._enterprise_delay_calibration_report)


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
    load_kwargs = libstempo_kwargs_from_config(data, default_maxobs=data.get("maxobs", None), default_dofit=True)
    return FastSinglePulsarWoodburyTarget.from_files(
        par=data.get("par") or data.get("parfile"),
        tim=data.get("tim") or data.get("timfile"),
        noise_json=data.get("noise_json") or data.get("noise"),
        pulsar=str(data.get("pulsar") or model_cfg.get("pulsar") or "J0030+0451"),
        nfreq=int(nfreq),
        timing_params=timing_params,
        maxobs=load_kwargs.get("maxobs", data.get("maxobs", None)),
        dofit=bool(load_kwargs.get("dofit", True)),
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
    calibrate_fast_target_from_built(
        fast,
        built,
        eps=float(cfg.get("sampler", {}).get("enterprise_delay_eps", 1.0e-4)),
        mode=str(cfg.get("sampler", {}).get("enterprise_delay_mode", "exact")),
        ndiag_mode=str(cfg.get("sampler", {}).get("enterprise_ndiag_mode", "calibrated_local")),
        ndiag_guard_draws=int(cfg.get("sampler", {}).get("enterprise_ndiag_guard_draws", 4)),
        ndiag_guard_tol=float(cfg.get("sampler", {}).get("enterprise_ndiag_guard_tol", 1.0e-8)),
    )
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

# ---- v0.11.1 parity-debug instrumentation ----
def _summary_stats(arr: Any, *, max_items: int = 6) -> dict[str, Any]:
    try:
        a = np.asarray(arr, dtype=float)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    flat = a.reshape(-1) if a.size else a.astype(float)
    out: dict[str, Any] = {
        "available": True,
        "shape": list(a.shape),
        "size": int(a.size),
    }
    if flat.size:
        out.update({
            "finite": bool(np.all(np.isfinite(flat))),
            "min": float(np.nanmin(flat)),
            "max": float(np.nanmax(flat)),
            "mean": float(np.nanmean(flat)),
            "std": float(np.nanstd(flat)),
            "rms": float(np.sqrt(np.nanmean(flat * flat))),
            "norm": float(np.linalg.norm(np.nan_to_num(flat))),
            "head": [float(x) for x in flat[:max_items]],
        })
    else:
        out.update({"finite": True, "head": []})
    return out


def _array_compare(a: Any, b: Any, *, name: str = "array") -> dict[str, Any]:
    try:
        aa = np.asarray(a, dtype=float)
        bb = np.asarray(b, dtype=float)
        if aa.shape != bb.shape:
            return {"name": name, "available": True, "same_shape": False, "shape_a": list(aa.shape), "shape_b": list(bb.shape)}
        d = aa - bb
        return {
            "name": name,
            "available": True,
            "same_shape": True,
            "shape": list(aa.shape),
            "max_absdiff": float(np.max(np.abs(d))) if d.size else 0.0,
            "rms_absdiff": float(np.sqrt(np.mean(d.reshape(-1) ** 2))) if d.size else 0.0,
            "norm_absdiff": float(np.linalg.norm(d.reshape(-1))) if d.size else 0.0,
            "a_summary": _summary_stats(aa),
            "b_summary": _summary_stats(bb),
        }
    except Exception as exc:
        return {"name": name, "available": False, "error": f"{type(exc).__name__}: {exc}"}


def _diag_or_vector(value: Any) -> Array | None:
    """Return a 1D diagonal vector from enterprise vector/diagonal-matrix outputs."""
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return None
    if arr.ndim == 1:
        return arr.reshape(-1).copy()
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
        return np.diag(arr).astype(float, copy=True)
    return None


def _woodbury_components_from_sufficient_stats(*, ndiag: Array, phi_diag: Array, tnt: Array, tnr: Array) -> dict[str, Any]:
    """Compute determinant and Woodbury projection terms from enterprise stats."""
    out: dict[str, Any] = {"available": False}
    try:
        nd = np.asarray(ndiag, dtype=float).reshape(-1)
        phi = np.asarray(phi_diag, dtype=float).reshape(-1)
        TNT = np.asarray(tnt, dtype=float)
        TNr = np.asarray(tnr, dtype=float).reshape(-1)
        if nd.size == 0 or phi.size == 0 or TNT.shape != (phi.size, phi.size) or TNr.size != phi.size:
            return {"available": False, "error": "incompatible sufficient-stat shapes"}
        phiinv = 1.0 / phi
        A = np.diag(phiinv) + TNT
        sign, logdetA = np.linalg.slogdet(A)
        if sign <= 0:
            return {"available": False, "error": "Phi^-1 + TNT is not positive definite by slogdet"}
        sol = np.linalg.solve(A, TNr)
        out.update({
            "available": True,
            "nobs": int(nd.size),
            "ncoeff": int(phi.size),
            "logdetN": float(np.sum(np.log(nd))),
            "logdetPhi": float(np.sum(np.log(phi))),
            "logdetA": float(logdetA),
            "nlog2pi": float(nd.size * np.log(2.0 * np.pi)),
            "TNr_Ainv_TNr": float(TNr @ sol),
            "A_condition": float(np.linalg.cond(A)),
        })
        return out
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _loglike_from_woodbury_components(components: dict[str, Any], rnr: float, *, include_nlog2pi: bool = False) -> float | None:
    if not components.get("available"):
        return None
    norm = float(components["nlog2pi"]) if include_nlog2pi else 0.0
    return float(-0.5 * (
        float(rnr)
        + float(components["logdetN"])
        + float(components["logdetPhi"])
        + float(components["logdetA"])
        - float(components["TNr_Ainv_TNr"])
        + norm
    ))


def _enterprise_sufficient_stat_diagnostics(
    sc: Any,
    params: dict[str, Any],
    fast: FastSinglePulsarWoodburyTarget,
    xf: Array,
    *,
    enterprise_loglike: float | None = None,
) -> dict[str, Any]:
    """Diagnose whether remaining parity error is from rNr/TNr or logdet terms."""
    out: dict[str, Any] = {"available": False}
    try:
        ok_nd, nd_val, nd_err = _try_call(sc, "get_ndiag", params)
        ok_phi, phi_val, phi_err = _try_call(sc, "get_phi", params)
        ok_tnt, tnt_val, tnt_err = _try_call(sc, "get_TNT", params)
        ok_tnr, tnr_val, tnr_err = _try_call(sc, "get_TNr", params)
        if not (ok_nd and ok_phi and ok_tnt and ok_tnr):
            out["errors"] = {"get_ndiag": nd_err, "get_phi": phi_err, "get_TNT": tnt_err, "get_TNr": tnr_err}
            return out
        nd = _diag_or_vector(nd_val)
        phi = _diag_or_vector(phi_val)
        if nd is None or phi is None:
            out["error"] = "enterprise get_ndiag/get_phi did not reduce to diagonal vectors"
            return out
        tnt = np.asarray(tnt_val, dtype=float)
        tnr = np.asarray(tnr_val, dtype=float).reshape(-1)
        comps = _woodbury_components_from_sufficient_stats(ndiag=nd, phi_diag=phi, tnt=tnt, tnr=tnr)
        out["available"] = bool(comps.get("available"))
        out["woodbury_components"] = comps
        fast_r = fast._residuals(fast._timing_z(xf))
        fast_nd = fast._white_ndiag(xf)
        fast_rnr = float(fast_r @ (fast_r / fast_nd))
        out["fast_rNr_using_fast_N"] = fast_rnr
        if comps.get("available"):
            out["loglike_reconstructed_with_fast_rNr_enterprise_TNr"] = _loglike_from_woodbury_components(comps, fast_rnr, include_nlog2pi=False)
            out["loglike_reconstructed_with_fast_rNr_enterprise_TNr_full_gaussian"] = _loglike_from_woodbury_components(comps, fast_rnr, include_nlog2pi=True)
            out["enterprise_gaussian_normalization_convention"] = "omits_nlog2pi"
            if enterprise_loglike is not None:
                implied = (
                    -2.0 * float(enterprise_loglike)
                    - float(comps["logdetN"])
                    - float(comps["logdetPhi"])
                    - float(comps["logdetA"])
                    + float(comps["TNr_Ainv_TNr"])
                )
                out["enterprise_loglike"] = float(enterprise_loglike)
                out["enterprise_implied_rNr"] = float(implied)
                out["enterprise_implied_rNr_minus_fast_rNr"] = float(implied - fast_rnr)
        # Compare enterprise sufficient statistics to fast-side sufficient statistics.
        fast_noise = fast.noise_likelihood(xf)
        fast_tnt = fast.F.T @ (fast.F / fast_nd[:, None])
        fast_tnr = fast.F.T @ (fast_r / fast_nd)
        out["compare_ndiag"] = _array_compare(nd, fast_nd, name="enterprise_diagN_vs_fast_diagN")
        out["compare_phi"] = _array_compare(phi, fast._red_phi(xf), name="enterprise_phi_vs_fast_phi")
        out["compare_TNT"] = _array_compare(tnt, fast_tnt, name="enterprise_TNT_vs_fast_TNT")
        out["compare_TNr"] = _array_compare(tnr, fast_tnr, name="enterprise_TNr_vs_fast_TNr")
        out["fast_logdetC"] = float(fast_noise.logdetC)
        if comps.get("available"):
            out["enterprise_stat_logdetC"] = float(comps["logdetN"] + comps["logdetPhi"] + comps["logdetA"])
            out["enterprise_stat_logdetC_minus_fast_logdetC"] = float(out["enterprise_stat_logdetC"] - out["fast_logdetC"])
        # Try candidate residuals for rNr under the enterprise N.
        ok_delay, delay_val, _delay_err = _try_call(sc, "get_delay", params)
        delay = _as_vector_or_none(delay_val) if ok_delay else None
        candidates: list[tuple[str, Array]] = []
        try:
            base = getattr(sc, "_residuals")
            if callable(base):
                base = base()
            base_vec = _as_vector_or_none(base)
            if base_vec is not None and base_vec.size == nd.size:
                candidates.append(("signal_collection._residuals", base_vec))
                if delay is not None and delay.size == base_vec.size:
                    candidates.append(("signal_collection._residuals_minus_get_delay", base_vec - delay))
                    candidates.append(("signal_collection._residuals_plus_get_delay", base_vec + delay))
        except Exception:
            pass
        rows = []
        for label, vec in candidates:
            row = {
                "label": label,
                "rNr_using_enterprise_N": float(vec @ (vec / nd)),
                "residual_summary": _summary_stats(vec),
                "compare_fast_residual": _array_compare(vec, fast_r, name=f"{label}_vs_fast_residual"),
                "TNr_using_enterprise_F_N_summary": _summary_stats(fast.F.T @ (vec / nd)),
                "compare_enterprise_TNr": _array_compare(fast.F.T @ (vec / nd), tnr, name=f"{label}_TNr_vs_enterprise_TNr"),
            }
            if comps.get("available"):
                row["loglike_with_candidate_rNr_enterprise_TNr"] = _loglike_from_woodbury_components(comps, row["rNr_using_enterprise_N"], include_nlog2pi=False)
                row["loglike_with_candidate_rNr_enterprise_TNr_full_gaussian"] = _loglike_from_woodbury_components(comps, row["rNr_using_enterprise_N"], include_nlog2pi=True)
            rows.append(row)
        out["candidate_rNr_rows"] = rows
        return out
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _clip_delta(spec: ParameterSpec, x0_value: float, requested_delta: float) -> float:
    lo, hi = float(spec.lower), float(spec.upper)
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        return float(requested_delta)
    # Keep away from walls and preserve sign where possible.
    delta = float(requested_delta)
    candidate = float(x0_value) + delta
    if lo < candidate < hi:
        return delta
    candidate = float(x0_value) - delta
    if lo < candidate < hi:
        return -delta
    margin = 0.1 * (hi - lo)
    target = min(max(float(x0_value), lo + margin), hi - margin)
    return float(target - float(x0_value))


def _default_debug_delta(name: str, spec: ParameterSpec) -> float:
    lower = name.lower()
    width = float(spec.upper) - float(spec.lower)
    if "timing model_tmparams" in lower or "tmparams" in lower:
        return 0.01
    if "gamma" in lower:
        return 0.5
    if "log10_a" in lower or "log10_t2equad" in lower or "log10_tnequad" in lower or "equad" in lower:
        return 0.5
    if "efac" in lower:
        return 0.2
    if np.isfinite(width) and width > 0:
        return 0.05 * width
    return 0.1


def _one_representative_by_kind(pv: ParameterVector) -> list[int]:
    want: dict[str, int] = {}
    for i, spec in enumerate(pv.specs):
        n = spec.name.lower()
        if "timing model_tmparams_0" in n:
            want.setdefault("timing_F0", i)
        elif "timing model_tmparams_1" in n:
            want.setdefault("timing_F1", i)
        elif "red_noise_log10_a" in n or "rn_log10_a" in n:
            want.setdefault("red_log10_A", i)
        elif "red_noise_gamma" in n or "rn_gamma" in n:
            want.setdefault("red_gamma", i)
        elif "efac" in n:
            want.setdefault("white_efac", i)
        elif "log10_t2equad" in n or "log10_tnequad" in n:
            want.setdefault("white_equad", i)
    order = ["timing_F0", "timing_F1", "red_log10_A", "red_gamma", "white_efac", "white_equad"]
    return [want[k] for k in order if k in want]


def _fast_x_from_enterprise_x(x_enterprise: Array, enterprise_names: list[str], fast_names: list[str]) -> Array:
    index = {n: i for i, n in enumerate(enterprise_names)}
    return np.array([x_enterprise[index[n]] for n in fast_names], dtype=float)


def _enterprise_params_from_vector(pv: ParameterVector, x: Array) -> dict[str, Any]:
    return pv.to_dict(np.asarray(x, dtype=float))


def _try_call(obj: Any, method: str, *args: Any, **kwargs: Any) -> tuple[bool, Any, str | None]:
    try:
        fn = getattr(obj, method)
    except Exception as exc:
        return False, None, f"missing:{type(exc).__name__}: {exc}"
    try:
        return True, fn(*args, **kwargs), None
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


def _as_vector_or_none(value: Any) -> Array | None:
    """Return a 1D float vector for array-like residual candidates."""
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return None
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.reshape(-1).copy()


def _call_residuals_like(obj: Any) -> Array | None:
    """Best-effort extraction from pulsar-like objects without assuming one API."""
    if obj is None:
        return None
    for name in ("residuals", "residuals_update"):
        try:
            attr = getattr(obj, name)
        except Exception:
            continue
        try:
            val = attr() if callable(attr) else attr
        except Exception:
            continue
        vec = _as_vector_or_none(val)
        if vec is not None and vec.size > 1:
            return vec
    return None


def _append_candidate(cands: list[dict[str, Any]], *, label: str, value: Any, order: Array | None = None) -> None:
    vec = _as_vector_or_none(value)
    if vec is None:
        return
    if order is not None and vec.size == np.asarray(order).size:
        try:
            vec = vec[np.asarray(order, dtype=int)]
        except Exception:
            pass
    if vec.size <= 1:
        return
    # Avoid exact duplicate labels; keep first occurrence.
    if any(c.get("label") == label for c in cands):
        return
    cands.append({"label": label, "array": vec})


def _enterprise_residual_candidates(sc: Any, built: Any, params: dict[str, Any], fast: FastSinglePulsarWoodburyTarget, xf: Array) -> dict[str, Any]:
    """Extract candidate enterprise residual vectors and compare to fast residuals.

    Enterprise does not guarantee a stable public residual-vector accessor.  The
    likelihood's sufficient statistics expose TNr, but to fix parity we need the
    actual residual vector.  This routine tries the common SignalCollection
    private attributes/methods and records all candidates instead of guessing.
    """
    out: dict[str, Any] = {"available": True, "candidates": []}
    try:
        fast_r = fast._residuals(fast._timing_z(xf))
        fast_nd = fast._white_ndiag(xf)
        fast_F = fast.F
        fast_tnr = fast_F.T @ (fast_r / fast_nd)
        fast_rnr = float(fast_r @ (fast_r / fast_nd))
        out["fast_residual_summary"] = _summary_stats(fast_r)
        out["fast_TNr_summary"] = _summary_stats(fast_tnr)
        out["fast_rNr"] = fast_rnr
        order = np.asarray(getattr(fast.engine, "_order", np.arange(fast_r.size)), dtype=int)
    except Exception as exc:
        out["available"] = False
        out["error"] = f"fast residual extraction failed: {type(exc).__name__}: {exc}"
        return out

    candidates: list[dict[str, Any]] = []

    # SignalCollection private/public residual arrays.
    for attr in ("_residuals", "residuals", "_residual", "_res"):
        try:
            val = getattr(sc, attr)
        except Exception:
            continue
        if callable(val):
            try:
                val = val()
            except Exception:
                continue
        _append_candidate(candidates, label=f"signal_collection.{attr}", value=val)

    # SignalCollection methods that may return residuals directly.
    for method in ("get_residuals", "get_residual", "get_detresiduals", "get_det_residuals"):
        ok, val, err = _try_call(sc, method, params)
        if ok:
            _append_candidate(candidates, label=f"signal_collection.{method}(params)", value=val)
        else:
            out.setdefault("method_errors", {})[method] = err

    # Delayed deterministic signal: enterprise likelihoods commonly use
    # residuals = self._residuals - self.get_delay(params).  Include this as a
    # named candidate whenever both pieces are available.
    ok_delay, delay, delay_err = _try_call(sc, "get_delay", params)
    if ok_delay:
        delay_vec = _as_vector_or_none(delay)
        out["get_delay_summary"] = _summary_stats(delay_vec) if delay_vec is not None else {"available": False, "error": "not vector-like"}
        base_vecs: list[tuple[str, Array]] = []
        for attr in ("_residuals", "residuals", "_residual", "_res"):
            try:
                val = getattr(sc, attr)
                if callable(val):
                    val = val()
                vec = _as_vector_or_none(val)
                if vec is not None:
                    base_vecs.append((attr, vec))
            except Exception:
                pass
        for label, vec in base_vecs:
            if delay_vec is not None and vec.shape == delay_vec.shape:
                _append_candidate(candidates, label=f"signal_collection.{label}_minus_get_delay", value=vec - delay_vec)
    else:
        out["get_delay_error"] = delay_err

    # Pulsar-like objects attached to the SignalCollection, PTA, model, target,
    # or build wrapper.  These are usually raw post-fit libstempo residuals.
    roots: list[tuple[str, Any]] = [("signal_collection", sc), ("built", built)]
    for root_label, root_obj in list(roots):
        for attr in ("_pulsar", "pulsar", "psr", "_psr"):
            try:
                roots.append((f"{root_label}.{attr}", getattr(root_obj, attr)))
            except Exception:
                pass
    for attr in ("model", "target"):
        try:
            obj = getattr(built, attr)
            roots.append((f"built.{attr}", obj))
            for sub in ("pulsar", "psr", "_pulsar", "_psr"):
                try:
                    roots.append((f"built.{attr}.{sub}", getattr(obj, sub)))
                except Exception:
                    pass
        except Exception:
            pass
    # PTA pulsar list if present.
    try:
        pta = getattr(built.model, "pta", None) or getattr(built.target, "pta", None)
        for i, pobj in enumerate(getattr(pta, "_pulsars", []) or []):
            roots.append((f"pta._pulsars[{i}]", pobj))
    except Exception:
        pass

    seen_ids: set[int] = set()
    for label, obj in roots:
        if obj is None or id(obj) in seen_ids:
            continue
        seen_ids.add(id(obj))
        vec = _call_residuals_like(obj)
        if vec is not None:
            # Some pulsar-like objects are already in enterprise order.  Also
            # include a libstempo-order version when the length permits.
            _append_candidate(candidates, label=f"{label}.residuals", value=vec)
            _append_candidate(candidates, label=f"{label}.residuals[fast_order]", value=vec, order=order)

    # Summarize and compare every candidate.  Include projected sufficient stats
    # to show whether a candidate explains enterprise get_TNr.
    records: list[dict[str, Any]] = []
    for cand in candidates:
        vec = np.asarray(cand["array"], dtype=float).reshape(-1)
        rec: dict[str, Any] = {
            "label": str(cand["label"]),
            "summary": _summary_stats(vec),
            "compare_fast_residual": _array_compare(vec, fast_r, name=f"{cand['label']}_vs_fast_residual"),
        }
        if vec.shape == fast_r.shape:
            try:
                tnr = fast_F.T @ (vec / fast_nd)
                rec["TNr_using_fast_F_N_summary"] = _summary_stats(tnr)
                rec["compare_fast_TNr"] = _array_compare(tnr, fast_tnr, name=f"{cand['label']}_TNr_vs_fast_TNr")
                rec["rNr_using_fast_N"] = float(vec @ (vec / fast_nd))
                rec["rNr_minus_fast_rNr"] = float(rec["rNr_using_fast_N"] - fast_rnr)
            except Exception as exc:
                rec["projection_error"] = f"{type(exc).__name__}: {exc}"
        records.append(rec)
    out["candidates"] = records
    if records:
        # Best match by residual RMS difference to fast.  This is not necessarily
        # the enterprise likelihood residual, but it helps identify reference-state gaps.
        def _score(rec: dict[str, Any]) -> float:
            cmp = rec.get("compare_fast_residual", {})
            return float(cmp.get("rms_absdiff", float("inf"))) if cmp.get("same_shape") else float("inf")
        best = min(records, key=_score)
        out["best_match_to_fast"] = {k: best.get(k) for k in ("label", "compare_fast_residual", "rNr_using_fast_N", "rNr_minus_fast_rNr") if k in best}
    return out


def _fast_timing_state_report(fast: FastSinglePulsarWoodburyTarget, x: Array) -> list[dict[str, Any]]:
    z = fast._timing_z(x)
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(fast.timing_params):
        ref = float(getattr(fast.engine, "_ref_values", {}).get(name, float("nan")))
        scale = float(getattr(fast.engine, "_scales", {}).get(name, float("nan")))
        zi = float(z[i])
        rows.append({
            "name": name,
            "z": zi,
            "reference_value": ref,
            "scale": scale,
            "physical_value": ref + zi * scale,
            "scale_source": str(getattr(fast.engine, "_scale_sources", {}).get(name, "unknown")),
        })
    return rows


def _enterprise_introspection(built: Any, params: dict[str, Any], fast: FastSinglePulsarWoodburyTarget, xf: Array, *, enterprise_loglike: float | None = None) -> dict[str, Any]:
    """Best-effort introspection of enterprise internals.

    enterprise versions differ in private API details.  This function therefore
    tries common SignalCollection accessors and records failures rather than
    assuming one stable internal interface.  The report is deliberately verbose
    because its purpose is to identify the first layer where parity fails.
    """
    out: dict[str, Any] = {"available": False, "notes": []}
    try:
        pta = getattr(built.model, "pta", None) or getattr(built.target, "pta", None)
        scs = getattr(pta, "_signalcollections", None)
        if not scs:
            out["error"] = "enterprise PTA has no _signalcollections attribute or it is empty"
            return out
        sc = scs[0]
        out["available"] = True
        out["signal_collection_type"] = type(sc).__name__
        out["signal_names"] = [str(getattr(s, "signal_name", type(s).__name__)) for s in getattr(sc, "_signals", [])]
        # Common enterprise accessors.  Save summaries and compare when shape permits.
        for method in ["get_basis", "get_ndiag", "get_phi", "get_phiinv", "get_TNT", "get_TNr", "get_rNr"]:
            ok, val, err = _try_call(sc, method, params)
            rec: dict[str, Any] = {"available": bool(ok)}
            if ok:
                rec["summary"] = _summary_stats(val)
                try:
                    arr = np.asarray(val, dtype=float)
                    if method == "get_basis":
                        if arr.shape == fast.F.shape:
                            rec["compare_fast_F"] = _array_compare(arr, fast.F, name="enterprise_basis_vs_fast_F")
                        elif arr.T.shape == fast.F.shape:
                            rec["compare_fast_F_transpose"] = _array_compare(arr.T, fast.F, name="enterprise_basis_T_vs_fast_F")
                    elif method == "get_ndiag":
                        rec["compare_fast_ndiag"] = _array_compare(arr, fast._white_ndiag(xf), name="enterprise_ndiag_vs_fast_ndiag")
                    elif method == "get_TNT":
                        try:
                            nd = fast._white_ndiag(xf)
                            # TNT = F^T N^{-1} F for the red basis.
                            fast_tnt = fast.F.T @ (fast.F / nd[:, None])
                            rec["compare_fast_TNT"] = _array_compare(arr, fast_tnt, name="enterprise_TNT_vs_fast_TNT")
                        except Exception as exc:
                            rec["compare_fast_TNT_error"] = f"{type(exc).__name__}: {exc}"
                    elif method == "get_TNr":
                        try:
                            nd = fast._white_ndiag(xf)
                            rr = fast._residuals(fast._timing_z(xf))
                            fast_tnr = fast.F.T @ (rr / nd)
                            rec["compare_fast_TNr"] = _array_compare(arr, fast_tnr, name="enterprise_TNr_vs_fast_TNr")
                        except Exception as exc:
                            rec["compare_fast_TNr_error"] = f"{type(exc).__name__}: {exc}"
                    elif method == "get_rNr":
                        try:
                            nd = fast._white_ndiag(xf)
                            rr = fast._residuals(fast._timing_z(xf))
                            fast_rnr = np.asarray([float(rr @ (rr / nd))])
                            rec["compare_fast_rNr"] = _array_compare(arr, fast_rnr, name="enterprise_rNr_vs_fast_rNr")
                        except Exception as exc:
                            rec["compare_fast_rNr_error"] = f"{type(exc).__name__}: {exc}"
                except Exception as exc:
                    rec["compare_error"] = f"{type(exc).__name__}: {exc}"
            else:
                rec["error"] = err
            out[method] = rec
        try:
            out["residual_vector_candidates"] = _enterprise_residual_candidates(sc, built, params, fast, xf)
        except Exception as exc:
            out["residual_vector_candidates"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            out["woodbury_sufficient_stat_diagnostics"] = _enterprise_sufficient_stat_diagnostics(
                sc,
                params,
                fast,
                xf,
                enterprise_loglike=enterprise_loglike,
            )
        except Exception as exc:
            out["woodbury_sufficient_stat_diagnostics"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        out["available"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def fast_backend_debug_parity_config(
    config_path: str | Path,
    *,
    seed: int = 202611,
    n_draws: int = 3,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Layer-by-layer debug report for enterprise-vs-fast parity failures.

    This command is intentionally diagnostic.  It does not try to fix offsets or
    make the fast backend usable.  It tells us whether the first visible failure
    is parameter mapping, timing residuals, white-noise diagonal/masks, Fourier
    design/PSD normalization, or Woodbury assembly.
    """
    from .config import load_config
    from .run import build_component_config_run

    cfg = load_config(config_path)
    enterprise_cfg = json.loads(json.dumps(cfg, default=str))
    enterprise_cfg.setdefault("model", {})["kind"] = "dr2_single_pulsar"
    enterprise_cfg.pop("likelihood_backend", None)
    enterprise_cfg.get("model", {}).pop("likelihood_backend", None)

    built = build_component_config_run(enterprise_cfg)
    fast = build_fast_target_from_config(cfg)
    calibrate_fast_target_from_built(
        fast,
        built,
        eps=float(cfg.get("sampler", {}).get("enterprise_delay_eps", 1.0e-4)),
        mode=str(cfg.get("sampler", {}).get("enterprise_delay_mode", "exact")),
        ndiag_mode=str(cfg.get("sampler", {}).get("enterprise_ndiag_mode", "calibrated_local")),
        ndiag_guard_draws=int(cfg.get("sampler", {}).get("enterprise_ndiag_guard_draws", 4)),
        ndiag_guard_tol=float(cfg.get("sampler", {}).get("enterprise_ndiag_guard_tol", 1.0e-8)),
    )
    enterprise_names = list(built.pv.names)
    fast_names = list(fast.pv.names)
    missing_in_fast = [n for n in enterprise_names if n not in set(fast_names)]
    extra_fast = [n for n in fast_names if n not in set(enterprise_names)]

    report: dict[str, Any] = {
        "ok": False,
        "mode": "fast_backend_debug_parity",
        "version_target": __import__("ptablox").__version__,
        "scope": "diagnostic only; identifies first layer of enterprise-vs-fast mismatch",
        "config": str(config_path),
        "name_mapping": {
            "enterprise_n_params": len(enterprise_names),
            "fast_n_params": len(fast_names),
            "missing_in_fast": missing_in_fast,
            "extra_fast": extra_fast,
            "same_order": enterprise_names == fast_names,
        },
        "fast_backend_report_initial": fast.report(),
        "enterprise_metadata": getattr(built, "metadata", {}),
    }
    try:
        enterprise_loader = dict(getattr(built, "metadata", {}).get("libstempo_loader_report", {}))
        fast_loader = dict(fast.report().get("libstempo_loader_report", {}))
        report["libstempo_loader_consistency"] = compare_loader_reports(
            enterprise_loader,
            fast_loader,
            name_a="enterprise_reference",
            name_b="fast_backend",
        )
        report["enterprise_libstempo_loader_report"] = enterprise_loader
        report["fast_libstempo_loader_report"] = fast_loader
    except Exception as exc:
        report["libstempo_loader_consistency"] = {"error": f"{type(exc).__name__}: {exc}"}

    if missing_in_fast or extra_fast:
        report["first_failing_layer"] = "parameter_name_mapping"
        if out is not None:
            write_json(out, report)
        return report

    rng = np.random.default_rng(int(seed))
    x0e = np.asarray(built.pv.x0, dtype=float)
    x0f = _fast_x_from_enterprise_x(x0e, enterprise_names, fast_names)
    params0 = _enterprise_params_from_vector(built.pv, x0e)
    ll_e0 = float(built.target.loglike(x0e))
    ll_f0 = float(fast.loglike(x0f))
    offset0 = float(ll_f0 - ll_e0)

    # Fast-side layer summaries at x0.
    z0 = fast._timing_z(x0f)
    r0 = fast._residuals(z0)
    ndiag0 = fast._white_ndiag(x0f)
    phi0 = fast._red_phi(x0f)
    noise0 = fast.noise_likelihood(x0f)
    report["x0"] = {
        "enterprise_loglike": ll_e0,
        "fast_loglike": ll_f0,
        "difference_fast_minus_enterprise": offset0,
        "fast_logprior": float(fast.logprior(x0f)),
        "enterprise_logprior": float(built.target.logprior(x0e)),
        "fast_timing_z": [float(v) for v in z0],
        "fast_timing_state_report": _fast_timing_state_report(fast, x0f),
        "fast_residual_summary": _summary_stats(r0),
        "fast_rNr": float(r0 @ (r0 / ndiag0)),
        "fast_white_ndiag_summary": _summary_stats(ndiag0),
        "fast_red_phi_summary": _summary_stats(phi0),
        "fast_fourier_design_summary": _summary_stats(fast.F),
        "fast_fourier_freq_summary": _summary_stats(fast.Ffreqs),
        "fast_logdetC": float(noise0.logdetC),
        "fast_quad": float(noise0.quad(r0)),
        "enterprise_introspection": _enterprise_introspection(built, params0, fast, x0f, enterprise_loglike=ll_e0),
    }

    # Backend mask diagnostics.
    backend_rows = []
    for b in fast.backend_labels:
        mask = fast.backend_masks[b]
        backend_rows.append({
            "backend": b,
            "n_toa": int(np.sum(mask)),
            "err_sec_summary": _summary_stats(fast.err_sec[mask]),
            "ndiag_summary_at_x0": _summary_stats(ndiag0[mask]),
        })
    report["backend_masks"] = backend_rows

    # Targeted one-parameter perturbations.
    rows: list[dict[str, Any]] = []
    candidate_indices = _one_representative_by_kind(built.pv)
    for idx in candidate_indices:
        spec = built.pv.specs[int(idx)]
        req_delta = _default_debug_delta(spec.name, spec)
        delta = _clip_delta(spec, x0e[int(idx)], req_delta)
        xe = x0e.copy(); xe[int(idx)] += delta
        xf = _fast_x_from_enterprise_x(xe, enterprise_names, fast_names)
        le = float(built.target.loglike(xe))
        lf = float(fast.loglike(xf))
        row = {
            "label": f"perturb:{spec.name}",
            "parameter": spec.name,
            "block": spec.block,
            "delta": float(delta),
            "enterprise_loglike": le,
            "fast_loglike": lf,
            "enterprise_delta_loglike_from_x0": float(le - ll_e0),
            "fast_delta_loglike_from_x0": float(lf - ll_f0),
            "delta_loglike_mismatch_fast_minus_enterprise": float((lf - ll_f0) - (le - ll_e0)),
            "difference_fast_minus_enterprise": float(lf - le),
            "difference_minus_x0_offset": float((lf - le) - offset0),
        }
        # Add fast component-change summaries for the perturbed vector.
        try:
            z = fast._timing_z(xf)
            r = fast._residuals(z)
            nd = fast._white_ndiag(xf)
            ph = fast._red_phi(xf)
            row["fast_residual_change"] = _array_compare(r, r0, name="fast_residual_perturb_minus_x0")
            row["fast_ndiag_change"] = _array_compare(nd, ndiag0, name="fast_ndiag_perturb_minus_x0")
            row["fast_phi_change"] = _array_compare(ph, phi0, name="fast_phi_perturb_minus_x0")
        except Exception as exc:
            row["fast_component_change_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    # A few random local draws to retain the previous parity summary in the debug report.
    draw_rows: list[dict[str, Any]] = []
    for k in range(int(n_draws)):
        vals = []
        for spec in built.pv.specs:
            lo, hi = float(spec.lower), float(spec.upper)
            width = min(0.10 * (hi - lo), max(1e-6, abs(float(spec.initial)) * 0.05 + 0.01))
            vals.append(float(np.clip(float(spec.initial) + rng.normal(scale=width), lo, hi)))
        xe = np.asarray(vals, dtype=float)
        xf = _fast_x_from_enterprise_x(xe, enterprise_names, fast_names)
        le = float(built.target.loglike(xe))
        lf = float(fast.loglike(xf))
        draw_rows.append({
            "label": f"draw_{k+1}",
            "enterprise_loglike": le,
            "fast_loglike": lf,
            "difference_fast_minus_enterprise": float(lf - le),
            "difference_minus_x0_offset": float((lf - le) - offset0),
        })

    report["targeted_perturbations"] = rows
    report["random_draws"] = draw_rows
    mismatches = [abs(float(r["difference_minus_x0_offset"])) for r in rows + draw_rows]
    report["max_parameter_dependent_absdiff_after_offset"] = float(max(mismatches)) if mismatches else 0.0

    # Heuristic first-failing-layer summary.  It is deliberately conservative.
    layer = "unknown"
    # If timing perturbations have huge mismatch, that is probably the first fix.
    timing_bad = [r for r in rows if r.get("block") == "timing" and abs(float(r.get("difference_minus_x0_offset", 0.0))) > 1e-3]
    white_bad = [r for r in rows if r.get("block") == "white" and abs(float(r.get("difference_minus_x0_offset", 0.0))) > 1e-3]
    red_bad = [r for r in rows if r.get("block") == "red" and abs(float(r.get("difference_minus_x0_offset", 0.0))) > 1e-3]
    if timing_bad:
        layer = "timing_parameter_mapping_or_residuals"
    elif white_bad:
        layer = "white_noise_masks_or_t2equad_convention"
    elif red_bad:
        layer = "red_noise_fourier_or_psd_normalization"
    elif report["max_parameter_dependent_absdiff_after_offset"] > 1e-3:
        layer = "combined_woodbury_or_unclassified"
    else:
        layer = "no_parameter_dependent_drift_detected_constant_offset_only"
    report["first_failing_layer_guess"] = layer
    report["ok"] = bool(report["max_parameter_dependent_absdiff_after_offset"] < 1.0e-4)
    report["notes"] = [
        "Do not use fast backend for inference unless ok=true or the only discrepancy is a proven constant offset.",
        "If first_failing_layer_guess is timing_parameter_mapping_or_residuals, inspect timing physical/scaled coordinates and residual_change rows first.",
        "Enterprise introspection uses private enterprise APIs when available; missing methods are reported, not fatal.",
        "v0.12.8 supports exact, fd_jacobian, design_matrix, direct, quadratic/poly, affine, and none enterprise delay modes. Production fast mode defaults to fd_jacobian; exact remains the parity oracle.",
    ]
    if out is not None:
        write_json(out, report)
    return report
