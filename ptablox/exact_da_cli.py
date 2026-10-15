from __future__ import annotations

import argparse
import ctypes
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile

from .config import load_config, write_config


@contextmanager
def _capture_native_stdio():
    """Capture Python and native-library stdout/stderr during TEMPO2 startup."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    handle = tempfile.TemporaryFile(mode="w+b")
    try:
        os.dup2(handle.fileno(), 1)
        os.dup2(handle.fileno(), 2)
        yield handle
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        handle.flush()
        handle.seek(0)


def _captured_text(handle) -> str:
    handle.seek(0)
    return handle.read().decode("utf-8", errors="replace")


def upgraded_exact_da_config(config: dict, *, outdir: str | None = None) -> dict:
    cfg = deepcopy(config)
    model = cfg.setdefault("model", {})
    if model.get("kind") == "fast_single_pulsar_woodbury":
        model["kind"] = "dr2_single_pulsar"
    model.pop("likelihood_backend", None)
    cfg.pop("likelihood_backend", None)

    components = model.setdefault("components", {})
    nonlinear = components.setdefault("nonlinear_timing", {})
    nonlinear["enabled"] = True
    nonlinear["params"] = "all_fit"
    components.setdefault("linear_timing", {})["enabled"] = False

    sampler = cfg.setdefault("sampler", {})
    for key in (
        "enterprise_delay_mode",
        "enterprise_ndiag_mode",
        "production_fast_mode",
    ):
        sampler.pop(key, None)
    sampler["timing_da"] = {
        "enabled": True,
        "blocks": "auto",
        "hessian": "auto",
        "fd_step": 0.05,
        "max_full_block_size": 3,
        "max_block_size": 4,
        "state_guard_interval": 100,
        "exact_stage_two_required": True,
    }
    sampler.setdefault("timing_scales", {
        "spin": 0.05,
        "astrometry": 0.05,
        "dispersion": 0.05,
        "binary": 0.03,
        "glitch": 0.02,
        "jump": 0.03,
        "other": 0.03,
    })
    sampler.setdefault("timing_manifold", {})["enabled"] = False

    run = cfg.setdefault("run", {})
    run["name"] = str(run.get("name", "single_pulsar")) + "_all_timing_exact_da"
    if outdir is not None:
        run["outdir"] = str(outdir)
    return cfg


def upgrade_config_cmd(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Convert a PTABlox config to all-fit exact delayed acceptance"
    )
    ap.add_argument("config", help="Existing PTABlox JSON/YAML config")
    ap.add_argument("--out", required=True, help="Output config path")
    ap.add_argument("--outdir", default=None, help="Override run.outdir")
    args = ap.parse_args(argv)
    cfg = upgraded_exact_da_config(load_config(args.config), outdir=args.outdir)
    write_config(cfg, args.out)
    print(args.out)


def inspect_timing_cmd(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Resolve the nonlinear TEMPO2 timing vector without building Enterprise"
    )
    ap.add_argument("config")
    ap.add_argument("--out", default=None, help="Write a clean JSON report to this path")
    ap.add_argument(
        "--verbose-runtime",
        action="store_true",
        help="Replay captured TEMPO2/libstempo startup output on stderr",
    )
    args = ap.parse_args(argv)

    from .libstempo_utils import libstempo_kwargs_from_config
    from .timing_selection import automatic_timing_blocks, resolve_timing_parameters

    cfg = load_config(args.config)
    data = cfg.get("data", {})
    model = cfg.get("model", {})
    components = model.get("components", {})
    nonlinear = components.get("nonlinear_timing", {})
    requested = nonlinear.get("params", model.get("timing_params", "all_fit"))
    par = data.get("par") or data.get("parfile")
    tim = data.get("tim") or data.get("timfile")
    if not par or not tim:
        raise SystemExit("config.data.par and config.data.tim are required")
    kwargs = libstempo_kwargs_from_config(data, default_maxobs=5000, default_dofit=True)
    runtime_error = None
    t2p = None
    with _capture_native_stdio() as captured:
        try:
            import libstempo as T
            t2p = T.tempopulsar(parfile=par, timfile=tim, **kwargs)
        except Exception as exc:  # replay native diagnostics after file descriptors are restored
            runtime_error = exc
    runtime_output = _captured_text(captured)
    captured.close()
    if runtime_error is not None:
        if runtime_output:
            print(runtime_output, file=sys.stderr, end="")
        raise runtime_error
    if args.verbose_runtime and runtime_output:
        print(runtime_output, file=sys.stderr, end="")
    selection = resolve_timing_parameters(t2p, requested)
    blocks = automatic_timing_blocks(selection.selected)
    report = selection.report()
    report.update({
        "pulsar": str(getattr(t2p, "name", data.get("pulsar", ""))),
        "nobs": int(len(t2p.toas())),
        "blocks": {
            name: [selection.selected[i] for i in positions]
            for name, positions in blocks.items()
        },
        "exact_stage_two": True,
    })
    rendered = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(rendered + "\n")
        print(args.out)
    else:
        print(rendered)
