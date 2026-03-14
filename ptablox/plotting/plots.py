from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json
import math
import re

import numpy as np


def _require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:  # pragma: no cover - depends on external env
        raise RuntimeError(
            "PTABlox plotting requires matplotlib. Install it in the same environment, "
            "for example: mamba install matplotlib or pip install matplotlib."
        ) from exc


@dataclass
class PlotData:
    run_dir: Path
    chain: np.ndarray
    logpost: np.ndarray
    names: list[str]
    diagnostics: dict[str, Any]
    posterior_summary: dict[str, Any]

    @property
    def n_samples(self) -> int:
        return int(self.chain.shape[0])

    @property
    def n_dim(self) -> int:
        return int(self.chain.shape[1])


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def load_plot_data(run_dir: str | Path, allow_checkpoint: bool = False) -> PlotData:
    """Load PTABlox chain/log posterior/names from a completed run or latest checkpoint.

    Completed runs use ``RUN_DIR/chain.npz``.  Live monitoring uses
    ``RUN_DIR/checkpoints/checkpoint_latest.npz`` before the final chain exists.
    """
    run_dir = Path(run_dir)
    chain_file = run_dir / "chain.npz"
    source = "chain.npz"
    if not chain_file.exists():
        ck = run_dir / "checkpoints" / "checkpoint_latest.npz"
        if allow_checkpoint and ck.exists():
            chain_file = ck
            source = "checkpoint_latest.npz"
        else:
            raise FileNotFoundError(f"Missing PTABlox chain file: {chain_file}")
    z = np.load(chain_file, allow_pickle=True)
    if "chain" not in z or "logpost" not in z or "names" not in z:
        raise ValueError(f"{chain_file} must contain chain, logpost, and names arrays")
    chain = np.asarray(z["chain"], dtype=float)
    logpost = np.asarray(z["logpost"], dtype=float)
    names = [str(x) for x in z["names"].tolist()]
    if chain.ndim != 2:
        raise ValueError(f"chain must be 2D, got shape {chain.shape}")
    if logpost.ndim != 1 or logpost.shape[0] != chain.shape[0]:
        raise ValueError(f"logpost must be 1D with same length as chain; got {logpost.shape} vs {chain.shape}")
    if len(names) != chain.shape[1]:
        raise ValueError(f"names length {len(names)} does not match chain dimension {chain.shape[1]}")
    diagnostics = _read_json(run_dir / "diagnostics.json")
    if not diagnostics:
        diagnostics = {"source": source}
    else:
        diagnostics.setdefault("source", source)
    return PlotData(
        run_dir=run_dir,
        chain=chain,
        logpost=logpost,
        names=names,
        diagnostics=diagnostics,
        posterior_summary=_read_json(run_dir / "posterior_summary.json"),
    )


def _selected_indices(names: list[str], params: Iterable[str] | None, max_params: int | None) -> list[int]:
    if params:
        selected: list[int] = []
        for pat in params:
            # Exact name first, otherwise regex/substring.
            if pat in names:
                selected.append(names.index(pat))
                continue
            try:
                rx = re.compile(pat)
                hits = [i for i, n in enumerate(names) if rx.search(n)]
            except re.error:
                hits = [i for i, n in enumerate(names) if pat in n]
            selected.extend(hits)
        # De-duplicate preserving order.
        out = []
        seen = set()
        for i in selected:
            if i not in seen:
                out.append(i); seen.add(i)
        selected = out
    else:
        selected = list(range(len(names)))
    if max_params is not None and max_params > 0:
        selected = selected[: int(max_params)]
    return selected


def _safe_filename(text: str, max_len: int = 80) -> str:
    s = re.sub(r"[^A-Za-z0-9_.+-]+", "_", text).strip("_")
    return s[:max_len] or "param"


def _burn_thin(chain: np.ndarray, logpost: np.ndarray, burn: int = 0, thin: int = 1) -> tuple[np.ndarray, np.ndarray]:
    burn = max(0, int(burn or 0))
    thin = max(1, int(thin or 1))
    return chain[burn::thin], logpost[burn::thin]


def simple_ess(x: np.ndarray, max_lag: int | None = None) -> float:
    """Small, deterministic single-chain ESS estimate.

    This is intended for monitoring, not as a replacement for multi-chain diagnostics.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return float(n)
    x = x - np.mean(x)
    var = float(np.dot(x, x) / n)
    if not np.isfinite(var) or var <= 0:
        return float(n)
    if max_lag is None:
        max_lag = min(n - 1, 1000)
    rho_sum = 0.0
    # Initial positive sequence: stop when autocorrelation becomes negative.
    for lag in range(1, int(max_lag) + 1):
        ac = float(np.dot(x[:-lag], x[lag:]) / ((n - lag) * var))
        if not np.isfinite(ac) or ac <= 0:
            break
        rho_sum += ac
    return float(max(1.0, min(n, n / (1.0 + 2.0 * rho_sum))))


def _save(fig, out: Path, formats: Iterable[str], dpi: int = 220) -> list[str]:
    out.parent.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for fmt in formats:
        fmt = str(fmt).lower().lstrip(".")
        p = out.with_suffix("." + fmt)
        fig.savefig(p, dpi=dpi if fmt in {"png", "jpg", "jpeg", "tif", "tiff"} else None, bbox_inches="tight")
        paths.append(str(p))
    return paths


def plot_logpost_trace(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    _, logpost = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.plot(np.arange(logpost.size), logpost, lw=0.9)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Log posterior")
    ax.set_title("Log-posterior trace")
    ax.grid(True, alpha=0.25)
    paths = _save(fig, Path(outdir) / "logpost_trace", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_parameter_traces(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 12, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices(data.names, params, max_params)
    if not idx:
        raise ValueError("No parameters selected for trace plot")
    n = len(idx)
    ncol = 1 if n <= 6 else 2
    nrow = int(math.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0 * ncol, 1.9 * nrow), squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        ax.plot(np.arange(chain.shape[0]), chain[:, i], lw=0.7)
        ax.set_title(data.names[i], fontsize=8)
        ax.set_xlabel("Sample")
        ax.grid(True, alpha=0.2)
    for ax in axes.ravel()[len(idx):]:
        ax.axis("off")
    fig.suptitle("Parameter traces", y=1.01)
    paths = _save(fig, Path(outdir) / "parameter_traces", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_posterior_marginals(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 16, bins: int = 40, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices(data.names, params, max_params)
    if not idx:
        raise ValueError("No parameters selected for marginal plot")
    n = len(idx)
    ncol = min(4, max(1, int(math.ceil(math.sqrt(n)))))
    nrow = int(math.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        vals = chain[:, i]
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.35)
        if vals.size:
            q16, q50, q84 = np.quantile(vals, [0.16, 0.50, 0.84])
            ax.axvline(q50, ls="-", lw=1.0)
            ax.axvline(q16, ls="--", lw=0.8)
            ax.axvline(q84, ls="--", lw=0.8)
        ax.set_title(data.names[i], fontsize=8)
        ax.set_yticks([])
    for ax in axes.ravel()[len(idx):]:
        ax.axis("off")
    fig.suptitle("Posterior marginals", y=1.01)
    paths = _save(fig, Path(outdir) / "posterior_marginals", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_corner_matrix(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 6, bins: int = 35, dpi: int = 220) -> list[str]:
    """Make a compact corner-style plot with histograms and scatter panels.

    This intentionally avoids optional dependencies like ``corner``. It is suitable
    for quick paper-draft plots; for a final journal corner plot you may still want
    to restyle labels manually.
    """
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices(data.names, params, max_params)
    if not idx:
        raise ValueError("No parameters selected for corner plot")
    n = len(idx)
    fig, axes = plt.subplots(n, n, figsize=(2.1 * n, 2.1 * n), squeeze=False)
    for r, i in enumerate(idx):
        for c, j in enumerate(idx):
            ax = axes[r, c]
            if r < c:
                ax.axis("off")
                continue
            if r == c:
                vals = chain[:, i]
                vals = vals[np.isfinite(vals)]
                ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.0)
            else:
                x = chain[:, j]
                y = chain[:, i]
                ok = np.isfinite(x) & np.isfinite(y)
                # Deterministic downsample for readability.
                step = max(1, int(np.ceil(np.count_nonzero(ok) / 3000)))
                ax.plot(x[ok][::step], y[ok][::step], ".", ms=1.0, alpha=0.35)
            if r == n - 1:
                ax.set_xlabel(_safe_filename(data.names[j], 28), fontsize=7)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(_safe_filename(data.names[i], 28), fontsize=7)
            else:
                ax.set_yticklabels([])
            ax.tick_params(axis="both", labelsize=6)
    fig.suptitle("Corner-style posterior plot", y=0.995)
    paths = _save(fig, Path(outdir) / "corner_selected", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_acceptance_by_move(data: PlotData, outdir: str | Path, formats=("png", "pdf"), dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    acc = data.diagnostics.get("acceptance_by_move", {}) if isinstance(data.diagnostics, dict) else {}
    if not acc:
        # Create an explicit placeholder plot rather than failing; useful during early runs.
        labels = ["missing"]
        values = [0.0]
    else:
        labels = list(acc.keys())
        values = [float(acc[k]) for k in labels]
    fig, ax = plt.subplots(figsize=(max(5.0, 0.55 * len(labels)), 3.2))
    ax.bar(np.arange(len(labels)), values)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Acceptance")
    ax.set_title("Acceptance by move")
    ax.grid(True, axis="y", alpha=0.25)
    paths = _save(fig, Path(outdir) / "acceptance_by_move", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_ess_by_parameter(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 30, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices(data.names, params, max_params)
    if not idx:
        raise ValueError("No parameters selected for ESS plot")
    labels = [data.names[i] for i in idx]
    ess = [simple_ess(chain[:, i]) for i in idx]
    fig, ax = plt.subplots(figsize=(8.0, max(3.5, 0.28 * len(idx))))
    y = np.arange(len(idx))
    ax.barh(y, ess)
    ax.set_yticks(y)
    ax.set_yticklabels([_safe_filename(x, 48) for x in labels], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Approximate ESS")
    ax.set_title("Effective sample size by parameter")
    ax.grid(True, axis="x", alpha=0.25)
    paths = _save(fig, Path(outdir) / "ess_by_parameter", formats, dpi=dpi)
    plt.close(fig)
    return paths


def make_all_plots(
    run_dir: str | Path,
    outdir: str | Path | None = None,
    burn: int = 0,
    thin: int = 1,
    params: Iterable[str] | None = None,
    max_trace_params: int = 12,
    max_marginal_params: int = 16,
    max_corner_params: int = 6,
    formats: Iterable[str] = ("png", "pdf"),
    dpi: int = 220,
    allow_checkpoint: bool = False,
) -> dict[str, Any]:
    data = load_plot_data(run_dir, allow_checkpoint=allow_checkpoint)
    outdir = Path(outdir) if outdir else data.run_dir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "run_dir": str(data.run_dir),
        "outdir": str(outdir),
        "n_samples": data.n_samples,
        "n_dim": data.n_dim,
        "burn": int(burn),
        "thin": int(thin),
        "formats": [str(f) for f in formats],
        "plots": {},
    }
    manifest["plots"]["logpost_trace"] = plot_logpost_trace(data, outdir, formats=formats, burn=burn, thin=thin, dpi=dpi)
    manifest["plots"]["parameter_traces"] = plot_parameter_traces(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_trace_params, dpi=dpi)
    manifest["plots"]["posterior_marginals"] = plot_posterior_marginals(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_marginal_params, dpi=dpi)
    manifest["plots"]["corner_selected"] = plot_corner_matrix(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_corner_params, dpi=dpi)
    manifest["plots"]["acceptance_by_move"] = plot_acceptance_by_move(data, outdir, formats=formats, dpi=dpi)
    manifest["plots"]["ess_by_parameter"] = plot_ess_by_parameter(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_marginal_params, dpi=dpi)

    # A simple text helper for paper captions / monitoring notes.
    (outdir / "README_FIGURES.txt").write_text(
        "PTABlox figures\n\n"
        "Monitoring figures: logpost_trace, parameter_traces, acceptance_by_move, ess_by_parameter.\n"
        "Paper-draft figures: posterior_marginals and corner_selected. Review burn-in and ESS before using them scientifically.\n"
    )
    (outdir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest

# --- v0.8.0 plotting fixes: timing aliases, balanced selection, all-trace pages ---

def _timing_aliases_for_data(data: PlotData) -> dict[str, str]:
    meta = data.diagnostics.get("metadata", {}) if isinstance(data.diagnostics, dict) else {}
    timing_params = list(meta.get("timing_params", []) or []) if isinstance(meta, dict) else []
    pulsar = str(meta.get("pulsar", "")).strip() if isinstance(meta, dict) else ""
    out: dict[str, str] = {}
    tm_names = [n for n in data.names if "timing model_tmparams_" in n]
    def idx_of(n: str) -> int:
        try:
            return int(n.rsplit("_", 1)[1])
        except Exception:
            return 999999
    for n in sorted(tm_names, key=idx_of):
        i = idx_of(n)
        if i < len(timing_params):
            label = timing_params[i]
            out[n] = f"{pulsar}_{label}" if pulsar else label
        else:
            out[n] = n
    return out


def display_names(data: PlotData) -> list[str]:
    aliases = _timing_aliases_for_data(data)
    return [aliases.get(n, n) for n in data.names]


def _blocks_from_diagnostics(data: PlotData) -> dict[str, list[int]]:
    meta = data.diagnostics.get("metadata", {}) if isinstance(data.diagnostics, dict) else {}
    raw_blocks = meta.get("blocks", {}) if isinstance(meta, dict) else {}
    out: dict[str, list[int]] = {}
    name_to_i = {n: i for i, n in enumerate(data.names)}
    for block, names in raw_blocks.items():
        idx = [name_to_i[str(n)] for n in names if str(n) in name_to_i]
        if idx:
            out[str(block)] = idx
    assigned = {i for idx in out.values() for i in idx}
    for i, n in enumerate(data.names):
        if i in assigned:
            continue
        low = n.lower()
        if "timing model_tmparams" in low:
            out.setdefault("timing", []).append(i)
        elif "red_noise" in low:
            out.setdefault("red", []).append(i)
        elif "efac" in low or "equad" in low or "tnequad" in low:
            out.setdefault("white", []).append(i)
        else:
            out.setdefault("other", []).append(i)
    return out


def _selected_indices_data(data: PlotData, params: Iterable[str] | None, max_params: int | None, *, balanced: bool = True) -> list[int]:
    labels = display_names(data)
    if params:
        selected: list[int] = []
        for pat in params:
            pat_s = str(pat)
            # Recognize block keywords directly.
            blocks = _blocks_from_diagnostics(data)
            if pat_s in blocks:
                selected.extend(blocks[pat_s])
                continue
            if pat_s in data.names:
                selected.append(data.names.index(pat_s)); continue
            if pat_s in labels:
                selected.append(labels.index(pat_s)); continue
            # Common loose aliases: F0/F1 should hit display label suffixes.
            loose_hits = [i for i, lab in enumerate(labels) if lab == pat_s or lab.endswith("_" + pat_s)]
            if loose_hits:
                selected.extend(loose_hits); continue
            try:
                rx = re.compile(pat_s)
                hits = [i for i, n in enumerate(data.names) if rx.search(n)] + [i for i, lab in enumerate(labels) if rx.search(lab)]
            except re.error:
                hits = [i for i, n in enumerate(data.names) if pat_s in n] + [i for i, lab in enumerate(labels) if pat_s in lab]
            selected.extend(hits)
        out: list[int] = []
        seen: set[int] = set()
        for i in selected:
            if 0 <= i < len(data.names) and i not in seen:
                out.append(i); seen.add(i)
        selected = out
    else:
        if balanced and max_params is not None and 0 < int(max_params) < len(data.names):
            blocks = _blocks_from_diagnostics(data)
            order = ["timing", "red", "dm", "scattering", "white", "ecorr", "other"]
            selected = []
            seen: set[int] = set()
            # Guarantee the scientifically important low-dimensional blocks first.
            for block in order:
                for i in blocks.get(block, []):
                    if i not in seen and len(selected) < int(max_params):
                        selected.append(i); seen.add(i)
            # Fill remaining from original order.
            for i in range(len(data.names)):
                if i not in seen and len(selected) < int(max_params):
                    selected.append(i); seen.add(i)
        else:
            selected = list(range(len(data.names)))
    if max_params is not None and max_params > 0:
        selected = selected[: int(max_params)]
    return selected


def _short_label(data: PlotData, i: int, max_len: int = 58) -> str:
    lab = display_names(data)[i]
    return lab if len(lab) <= max_len else "…" + lab[-(max_len - 1):]


def plot_parameter_traces(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 12, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices_data(data, params, max_params, balanced=True)
    if not idx:
        raise ValueError("No parameters selected for trace plot")
    n = len(idx)
    ncol = 1 if n <= 6 else 2
    nrow = int(math.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0 * ncol, 1.9 * nrow), squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        ax.plot(np.arange(chain.shape[0]), chain[:, i], lw=0.7)
        ax.set_title(_short_label(data, i), fontsize=8)
        ax.set_xlabel("Sample")
        ax.grid(True, alpha=0.2)
    for ax in axes.ravel()[len(idx):]:
        ax.axis("off")
    fig.suptitle("Parameter traces — balanced block selection", y=1.01)
    paths = _save(fig, Path(outdir) / "parameter_traces", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_trace_pages(data: PlotData, outdir: str | Path, formats=("png",), burn: int = 0, thin: int = 1, page_size: int = 12, dpi: int = 180) -> list[str]:
    """Write trace pages that cover every parameter, not only a truncated prefix."""
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    page_size = max(1, int(page_size))
    paths: list[str] = []
    all_idx = list(range(len(data.names)))
    for page, start in enumerate(range(0, len(all_idx), page_size), start=1):
        idx = all_idx[start:start + page_size]
        n = len(idx)
        ncol = 1 if n <= 6 else 2
        nrow = int(math.ceil(n / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.0 * ncol, 1.9 * nrow), squeeze=False)
        for ax, i in zip(axes.ravel(), idx):
            ax.plot(np.arange(chain.shape[0]), chain[:, i], lw=0.7)
            ax.set_title(_short_label(data, i), fontsize=8)
            ax.grid(True, alpha=0.2)
        for ax in axes.ravel()[len(idx):]:
            ax.axis("off")
        fig.suptitle(f"Parameter traces — all parameters page {page}", y=1.01)
        paths.extend(_save(fig, Path(outdir) / f"parameter_traces_all_page_{page:03d}", formats, dpi=dpi))
        plt.close(fig)
    return paths


def plot_posterior_marginals(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 16, bins: int = 40, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices_data(data, params, max_params, balanced=True)
    if not idx:
        raise ValueError("No parameters selected for marginal plot")
    n = len(idx)
    ncol = min(4, max(1, int(math.ceil(math.sqrt(n)))))
    nrow = int(math.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.45 * nrow), squeeze=False)
    for ax, i in zip(axes.ravel(), idx):
        vals = chain[:, i]
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.35)
        if vals.size:
            q16, q50, q84 = np.quantile(vals, [0.16, 0.50, 0.84])
            ax.axvline(q50, ls="-", lw=1.0)
            ax.axvline(q16, ls="--", lw=0.8)
            ax.axvline(q84, ls="--", lw=0.8)
        ax.set_title(_short_label(data, i, 42), fontsize=8)
        ax.set_yticks([])
    for ax in axes.ravel()[len(idx):]:
        ax.axis("off")
    fig.suptitle("Posterior marginals — balanced block selection", y=1.01)
    paths = _save(fig, Path(outdir) / "posterior_marginals", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_corner_matrix(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 6, bins: int = 35, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices_data(data, params, max_params, balanced=True)
    if not idx:
        raise ValueError("No parameters selected for corner plot")
    n = len(idx)
    fig, axes = plt.subplots(n, n, figsize=(2.15 * n, 2.15 * n), squeeze=False)
    labels = display_names(data)
    for r, i in enumerate(idx):
        for c, j in enumerate(idx):
            ax = axes[r, c]
            if r < c:
                ax.axis("off"); continue
            if r == c:
                vals = chain[:, i]
                vals = vals[np.isfinite(vals)]
                ax.hist(vals, bins=bins, density=True, histtype="step", lw=1.0)
            else:
                x = chain[:, j]
                y = chain[:, i]
                ok = np.isfinite(x) & np.isfinite(y)
                step = max(1, int(np.ceil(np.count_nonzero(ok) / 3000)))
                ax.plot(x[ok][::step], y[ok][::step], ".", ms=1.0, alpha=0.35)
            if r == n - 1:
                ax.set_xlabel(_safe_filename(labels[j], 32), fontsize=7)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(_safe_filename(labels[i], 32), fontsize=7)
            else:
                ax.set_yticklabels([])
            ax.tick_params(axis="both", labelsize=6)
    fig.suptitle("Corner-style posterior plot", y=0.995)
    paths = _save(fig, Path(outdir) / "corner_selected", formats, dpi=dpi)
    plt.close(fig)
    return paths


def plot_ess_by_parameter(data: PlotData, outdir: str | Path, formats=("png", "pdf"), burn: int = 0, thin: int = 1, params: Iterable[str] | None = None, max_params: int = 30, dpi: int = 220) -> list[str]:
    plt = _require_matplotlib()
    chain, _ = _burn_thin(data.chain, data.logpost, burn=burn, thin=thin)
    idx = _selected_indices_data(data, params, max_params, balanced=True)
    if not idx:
        raise ValueError("No parameters selected for ESS plot")
    labels = [display_names(data)[i] for i in idx]
    ess = [simple_ess(chain[:, i]) for i in idx]
    fig, ax = plt.subplots(figsize=(8.0, max(3.5, 0.28 * len(idx))))
    y = np.arange(len(idx))
    ax.barh(y, ess)
    ax.set_yticks(y)
    ax.set_yticklabels([_safe_filename(x, 56) for x in labels], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Approximate ESS")
    ax.set_title("Effective sample size by parameter")
    ax.grid(True, axis="x", alpha=0.25)
    paths = _save(fig, Path(outdir) / "ess_by_parameter", formats, dpi=dpi)
    plt.close(fig)
    return paths


def make_all_plots(
    run_dir: str | Path,
    outdir: str | Path | None = None,
    burn: int = 0,
    thin: int = 1,
    params: Iterable[str] | None = None,
    max_trace_params: int = 12,
    max_marginal_params: int = 16,
    max_corner_params: int = 6,
    formats: Iterable[str] = ("png", "pdf"),
    dpi: int = 220,
    allow_checkpoint: bool = False,
    all_trace_pages: bool = True,
) -> dict[str, Any]:
    data = load_plot_data(run_dir, allow_checkpoint=allow_checkpoint)
    outdir = Path(outdir) if outdir else data.run_dir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    selected_trace = _selected_indices_data(data, params, max_trace_params, balanced=True)
    manifest: dict[str, Any] = {
        "run_dir": str(data.run_dir),
        "outdir": str(outdir),
        "n_samples": data.n_samples,
        "n_dim": data.n_dim,
        "burn": int(burn),
        "thin": int(thin),
        "formats": [str(f) for f in formats],
        "display_names": dict(zip(data.names, display_names(data))),
        "selected_trace_parameters": [display_names(data)[i] for i in selected_trace],
        "plots": {},
    }
    manifest["plots"]["logpost_trace"] = plot_logpost_trace(data, outdir, formats=formats, burn=burn, thin=thin, dpi=dpi)
    manifest["plots"]["parameter_traces"] = plot_parameter_traces(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_trace_params, dpi=dpi)
    if all_trace_pages and not allow_checkpoint:
        manifest["plots"]["parameter_traces_all"] = plot_trace_pages(data, outdir, formats=formats, burn=burn, thin=thin, page_size=max_trace_params, dpi=dpi)
    manifest["plots"]["posterior_marginals"] = plot_posterior_marginals(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_marginal_params, dpi=dpi)
    manifest["plots"]["corner_selected"] = plot_corner_matrix(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_corner_params, dpi=dpi)
    manifest["plots"]["acceptance_by_move"] = plot_acceptance_by_move(data, outdir, formats=formats, dpi=dpi)
    manifest["plots"]["ess_by_parameter"] = plot_ess_by_parameter(data, outdir, formats=formats, burn=burn, thin=thin, params=params, max_params=max_marginal_params, dpi=dpi)
    (outdir / "README_FIGURES.txt").write_text(
        "PTABlox figures\n\n"
        "Defaults now use a balanced block selection so timing/red parameters are not hidden behind white-noise parameters.\n"
        "Timing vector parameters are relabeled using diagnostics.metadata.timing_params, e.g. tmparams_0 -> F0.\n"
        "All-parameter trace pages are emitted as parameter_traces_all_page_*.\n"
        "Review diagnose.json / ESS / burn-in before using any plot scientifically.\n"
    )
    (outdir / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest
