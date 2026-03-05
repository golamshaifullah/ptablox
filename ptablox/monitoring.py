from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json
import time

from .plotting import make_all_plots, load_plot_data
from .io import write_json


def monitor_once(
    run_dir: str | Path,
    *,
    outdir: str | Path | None = None,
    burn: int = 0,
    thin: int = 1,
    params: Iterable[str] | None = None,
    formats: Iterable[str] = ("png",),
    max_trace_params: int = 8,
    max_marginal_params: int = 8,
    max_corner_params: int = 4,
    dpi: int = 140,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    outdir = Path(outdir) if outdir else run_dir / "live_figures"
    data = load_plot_data(run_dir, allow_checkpoint=True)
    manifest = make_all_plots(
        run_dir,
        outdir=outdir,
        burn=burn,
        thin=thin,
        params=params,
        max_trace_params=max_trace_params,
        max_marginal_params=max_marginal_params,
        max_corner_params=max_corner_params,
        formats=formats,
        dpi=dpi,
        allow_checkpoint=True,
    )
    status = {
        "ok": True,
        "run_dir": str(run_dir),
        "outdir": str(outdir),
        "source": data.diagnostics.get("source", "chain_or_checkpoint") if isinstance(data.diagnostics, dict) else "chain_or_checkpoint",
        "n_samples": int(data.n_samples),
        "n_dim": int(data.n_dim),
        "manifest": str(outdir / "figure_manifest.json"),
        "updated_unix": time.time(),
    }
    write_json(outdir / "monitor_status.json", status)
    return status


def monitor_loop(
    run_dir: str | Path,
    *,
    interval: float = 60.0,
    once: bool = False,
    stop_when_chain_exists: bool = False,
    **kwargs,
) -> dict[str, Any]:
    last: dict[str, Any] = {}
    while True:
        last = monitor_once(run_dir, **kwargs)
        if once:
            return last
        if stop_when_chain_exists and (Path(run_dir) / "chain.npz").exists():
            return last
        time.sleep(float(interval))
