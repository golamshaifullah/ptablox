from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import json
import math


def _safe_float(x: Any, default: float = math.nan) -> float:
    try:
        y = float(x)
        return y if math.isfinite(y) else default
    except Exception:
        return default


def _current_scales(cfg: dict[str, Any]) -> dict[str, float]:
    sampler = cfg.setdefault("sampler", {})
    scales = sampler.setdefault("scales", {})
    out: dict[str, float] = {}
    if "timing_scale" in sampler:
        out["timing"] = _safe_float(sampler.get("timing_scale"))
    for k, v in scales.items():
        out[str(k)] = _safe_float(v)
    return out


def _set_scale(cfg: dict[str, Any], block: str, value: float) -> None:
    sampler = cfg.setdefault("sampler", {})
    scales = sampler.setdefault("scales", {})
    value = float(value)
    scales[block] = value
    if block == "timing":
        sampler["timing_scale"] = value


def _move_to_block(move: str) -> str:
    if move == "timing_da" or move.startswith("timing"):
        return "timing"
    return move


def da_efficiency(stage_counts: dict[str, Any] | None) -> dict[str, Any]:
    stage_counts = {} if stage_counts is None else dict(stage_counts)
    stage1 = int(stage_counts.get("stage1", 0) or 0)
    stage2 = int(stage_counts.get("stage2", 0) or 0)
    exact = int(stage_counts.get("exact", 0) or 0)
    prior = int(stage_counts.get("prior", 0) or 0)
    da_total = stage1 + stage2
    return {
        "stage1": stage1,
        "stage2": stage2,
        "exact": exact,
        "prior": prior,
        "da_total": da_total,
        "stage1_fraction": None if da_total == 0 else float(stage1 / da_total),
        "stage2_fraction": None if da_total == 0 else float(stage2 / da_total),
        "exact_calls_per_da_attempt": None if da_total == 0 else float(exact / da_total),
    }


def scale_factor_for_move(
    move: str,
    acceptance: float,
    *,
    stage1_fraction: float | None = None,
    target_low: float = 0.20,
    target_high: float = 0.60,
) -> tuple[float, str]:
    """Return a conservative multiplicative scale factor.

    The policy is intentionally asymmetric: high acceptance means the random
    walk is too small and is aggressively increased; very low acceptance is
    decreased more gently.  For delayed-acceptance timing moves, a near-zero
    stage-1 rejection fraction is also evidence that the timing proposal is too
    small or the surrogate is ineffective.
    """
    acc = _safe_float(acceptance)
    if not math.isfinite(acc):
        return 1.0, "keep_nonfinite_acceptance"

    if move == "timing_da" or move.startswith("timing"):
        if stage1_fraction is not None and math.isfinite(float(stage1_fraction)):
            if stage1_fraction < 1.0e-3:
                return 10.0, "increase_timing_da_stage1_filter_absent"
            if stage1_fraction < 1.0e-2:
                return 5.0, "increase_timing_da_stage1_filter_weak"
        if acc >= 0.98:
            return 8.0, "increase_timing_acceptance_extreme"
        if acc >= 0.90:
            return 5.0, "increase_timing_acceptance_very_high"
        if acc > target_high:
            return 2.0, "increase_timing_acceptance_high"
        if acc < 0.05:
            return 0.35, "decrease_timing_acceptance_too_low"
        if acc < target_low:
            return 0.7, "decrease_timing_acceptance_low"
        return 1.0, "keep_timing_acceptance_in_range"

    if acc >= 0.95:
        return 6.0, "increase_acceptance_extreme"
    if acc >= 0.80:
        return 4.0, "increase_acceptance_very_high"
    if acc > target_high:
        return 2.0, "increase_acceptance_high"
    if acc < 0.05:
        return 0.35, "decrease_acceptance_too_low"
    if acc < target_low:
        return 0.7, "decrease_acceptance_low"
    return 1.0, "keep_acceptance_in_range"


def tune_config_from_report(
    config: dict[str, Any],
    report: dict[str, Any],
    *,
    target_low: float = 0.20,
    target_high: float = 0.60,
    min_scale: float = 1.0e-8,
    max_scale: float = 2.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = deepcopy(config)
    start_scales = _current_scales(cfg)
    acc = dict(report.get("acceptance_by_move", {}) or {})
    stages = dict(report.get("stage_counts", {}) or {})
    da = da_efficiency(stages)
    stage1_fraction = da.get("stage1_fraction")
    updates: list[dict[str, Any]] = []

    for move, acceptance in sorted(acc.items()):
        block = _move_to_block(str(move))
        old = start_scales.get(block)
        if old is None or not math.isfinite(old):
            # Use package defaults as a fallback.
            old = 5.0e-4 if block == "timing" else 0.02
        factor, reason = scale_factor_for_move(str(move), float(acceptance), stage1_fraction=stage1_fraction, target_low=target_low, target_high=target_high)
        new = min(float(max_scale), max(float(min_scale), float(old) * float(factor)))
        _set_scale(cfg, block, new)
        updates.append({
            "move": str(move),
            "block": block,
            "acceptance": float(acceptance),
            "old_scale": float(old),
            "factor": float(factor),
            "new_scale": float(new),
            "reason": reason,
        })

    # Persist tuning policy into config so future runs keep adaptive guardrails.
    sampler = cfg.setdefault("sampler", {})
    sampler.setdefault("adapt", {})
    sampler["adapt"].setdefault("enabled", True)
    sampler["adapt"].setdefault("target_acceptance", 0.30)
    sampler["adapt"].setdefault("min_scale", min_scale)
    sampler["adapt"].setdefault("max_scale", max_scale)

    final_scales = _current_scales(cfg)
    summary = {
        "start_scales": start_scales,
        "final_scales": final_scales,
        "updates": updates,
        "acceptance_by_move": acc,
        "stage_counts": stages,
        "da_efficiency": da,
        "target_low": float(target_low),
        "target_high": float(target_high),
        "min_scale": float(min_scale),
        "max_scale": float(max_scale),
    }
    return cfg, summary


def tune_from_diagnostics_file(
    config_path: str | Path,
    diagnostics_path: str | Path,
    *,
    out_config: str | Path,
    out_report: str | Path | None = None,
    target_low: float = 0.20,
    target_high: float = 0.60,
    min_scale: float = 1.0e-8,
    max_scale: float = 2.0,
) -> dict[str, Any]:
    from .config import load_config, write_config

    cfg = load_config(config_path)
    report = json.loads(Path(diagnostics_path).read_text())
    tuned, summary = tune_config_from_report(cfg, report, target_low=target_low, target_high=target_high, min_scale=min_scale, max_scale=max_scale)
    write_config(tuned, out_config)
    summary.update({
        "mode": "from_diagnostics",
        "config": str(config_path),
        "diagnostics": str(diagnostics_path),
        "out_config": str(out_config),
    })
    if out_report:
        Path(out_report).parent.mkdir(parents=True, exist_ok=True)
        Path(out_report).write_text(json.dumps(summary, indent=2, default=str))
    return summary


def tune_with_pilots(
    config_path: str | Path,
    *,
    rounds: int = 2,
    niter: int = 1000,
    out_config: str | Path,
    out_report: str | Path | None = None,
    outdir_root: str | Path | None = None,
    target_low: float = 0.20,
    target_high: float = 0.60,
    min_scale: float = 1.0e-8,
    max_scale: float = 2.0,
    progress: bool = False,
) -> dict[str, Any]:
    from .config import load_config, write_config
    from .run import run_config

    cfg = load_config(config_path)
    base_outdir = Path(outdir_root) if outdir_root else Path(str(cfg.get("run", {}).get("outdir", "ptablox_tune"))).with_name(Path(str(cfg.get("run", {}).get("outdir", "ptablox_tune"))).name + "_tune")
    round_reports: list[dict[str, Any]] = []
    current = deepcopy(cfg)
    for r in range(1, int(rounds) + 1):
        trial = deepcopy(current)
        trial.setdefault("run", {})["niter"] = int(niter)
        trial["run"]["burn"] = max(0, int(niter) // 5)
        trial["run"]["outdir"] = str(base_outdir / f"round_{r:02d}")
        trial["run"]["write_csv"] = False
        trial_config = base_outdir / f"round_{r:02d}.json"
        write_config(trial, trial_config)
        diag = run_config(trial_config, progress=progress)
        current, update = tune_config_from_report(current, diag, target_low=target_low, target_high=target_high, min_scale=min_scale, max_scale=max_scale)
        round_reports.append({"round": r, "trial_config": str(trial_config), "diagnostics": diag, "update": update})
    write_config(current, out_config)
    summary = {
        "mode": "pilot_rounds",
        "config": str(config_path),
        "rounds": int(rounds),
        "niter_per_round": int(niter),
        "out_config": str(out_config),
        "round_reports": round_reports,
        "final_scales": _current_scales(current),
    }
    if out_report:
        Path(out_report).parent.mkdir(parents=True, exist_ok=True)
        Path(out_report).write_text(json.dumps(summary, indent=2, default=str))
    return summary
