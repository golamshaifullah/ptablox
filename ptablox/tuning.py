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


# --- v0.9.5 self-tuning / prepare-run workflow -------------------------------

def acceptance_status(
    report: dict[str, Any],
    *,
    target_low: float = 0.20,
    target_high: float = 0.60,
    target_stage1_min: float = 0.10,
) -> dict[str, Any]:
    """Classify sampler mechanics for a short pilot run.

    This deliberately ignores ESS.  Short pilot chains are usually burn-in
    dominated; the goal here is to decide whether the proposal mechanics are
    sane enough to start a longer run.
    """
    acc = dict(report.get("acceptance_by_move", {}) or {})
    stages = dict(report.get("stage_counts", {}) or {})
    da = da_efficiency(stages)
    issues: list[dict[str, Any]] = []

    finite = bool(report.get("finite_logpost", True))
    sync = bool(report.get("sync_ok", True))
    if not finite:
        issues.append({"level": "fail", "code": "nonfinite_logpost", "message": "Pilot produced non-finite log posterior values."})
    if not sync:
        issues.append({"level": "fail", "code": "sync_failed", "message": "Pilot final likelihood synchronization check failed."})

    for move, val in sorted(acc.items()):
        try:
            aval = float(val)
        except Exception:
            issues.append({"level": "fail", "code": "nonfinite_acceptance", "move": str(move), "acceptance": val})
            continue
        if not math.isfinite(aval):
            issues.append({"level": "fail", "code": "nonfinite_acceptance", "move": str(move), "acceptance": val})
            continue
        if aval < target_low:
            issues.append({"level": "warn", "code": "acceptance_low", "move": str(move), "acceptance": aval, "target_low": float(target_low)})
        elif aval > target_high:
            issues.append({"level": "warn", "code": "acceptance_high", "move": str(move), "acceptance": aval, "target_high": float(target_high)})

    # Delayed-acceptance timing needs a working stage-1 filter.  If no DA moves
    # were attempted, do not fail; some configs may not have timing DA.
    da_total = int(da.get("da_total") or 0)
    sf = da.get("stage1_fraction")
    if da_total > 0:
        sfv = float(sf) if sf is not None and math.isfinite(float(sf)) else 0.0
        if sfv < float(target_stage1_min):
            issues.append({
                "level": "warn",
                "code": "da_stage1_filter_weak",
                "stage1_fraction": sfv,
                "target_stage1_min": float(target_stage1_min),
                "message": "Delayed-acceptance stage-1 filtering is weak for this pilot.",
            })

    ok = bool(finite and sync and not any(x.get("level") == "fail" for x in issues) and not any(x.get("code") in {"acceptance_low", "acceptance_high", "da_stage1_filter_weak"} for x in issues))
    return {
        "ok": ok,
        "acceptance_by_move": acc,
        "stage_counts": stages,
        "da_efficiency": da,
        "target_low": float(target_low),
        "target_high": float(target_high),
        "target_stage1_min": float(target_stage1_min),
        "issues": issues,
    }


def _prepare_final_config(
    cfg: dict[str, Any],
    *,
    final_outdir: str | Path | None = None,
    final_name: str | None = None,
    final_niter: int | None = None,
    final_burn: int | None = None,
) -> dict[str, Any]:
    out = deepcopy(cfg)
    run = out.setdefault("run", {})
    if final_outdir is not None:
        run["outdir"] = str(final_outdir)
    if final_name is not None:
        run["name"] = str(final_name)
    elif final_outdir is not None and not run.get("name"):
        run["name"] = Path(str(final_outdir)).name
    if final_niter is not None:
        run["niter"] = int(final_niter)
    if final_burn is not None:
        run["burn"] = int(final_burn)
    # Make the chosen scales explicit and persistent.
    out.setdefault("sampler", {}).setdefault("self_tuning", {})
    out["sampler"]["self_tuning"].update({
        "prepared": True,
        "note": "Scales were prepared by ptablox prepare-run; ESS still requires long-chain diagnostics.",
    })
    return out


def prepare_run_with_pilots(
    config_path: str | Path,
    *,
    rounds: int = 5,
    pilot_niter: int = 1000,
    out_config: str | Path,
    out_report: str | Path | None = None,
    outdir_root: str | Path | None = None,
    final_outdir: str | Path | None = None,
    final_name: str | None = None,
    final_niter: int | None = None,
    final_burn: int | None = None,
    target_low: float = 0.20,
    target_high: float = 0.60,
    target_stage1_min: float = 0.10,
    min_scale: float = 1.0e-8,
    max_scale: float = 2.0,
    progress: bool = False,
    stop_when_ready: bool = True,
    clean_round_dirs: bool = False,
) -> dict[str, Any]:
    """Run short pilots and write a mechanics-tuned production config.

    This is the higher-level self-tuning entry point.  It tunes acceptance and
    delayed-acceptance filtering; it does *not* attempt to make short pilot ESS
    pass, because short pilots are typically burn-in dominated.
    """
    from .config import load_config, write_config
    from .run import run_config
    import shutil

    cfg0 = load_config(config_path)
    current = deepcopy(cfg0)
    base_outdir = Path(outdir_root) if outdir_root else Path(str(current.get("run", {}).get("outdir", "ptablox_run"))).with_name(Path(str(current.get("run", {}).get("outdir", "ptablox_run"))).name + "_prepare")
    base_outdir.mkdir(parents=True, exist_ok=True)

    round_reports: list[dict[str, Any]] = []
    accepted = False
    final_status: dict[str, Any] | None = None

    for r in range(1, int(rounds) + 1):
        trial = deepcopy(current)
        run = trial.setdefault("run", {})
        run["niter"] = int(pilot_niter)
        run["burn"] = max(0, int(pilot_niter) // 5)
        run["outdir"] = str(base_outdir / f"round_{r:02d}")
        run["name"] = f"prepare_round_{r:02d}"
        run["write_csv"] = False
        trial_config = base_outdir / f"round_{r:02d}.json"
        if clean_round_dirs and Path(run["outdir"]).exists():
            shutil.rmtree(run["outdir"])
        write_config(trial, trial_config)

        diag = run_config(trial_config, progress=progress)
        status = acceptance_status(
            diag,
            target_low=target_low,
            target_high=target_high,
            target_stage1_min=target_stage1_min,
        )
        final_status = status
        accepted = bool(status.get("ok"))

        if accepted and stop_when_ready:
            update = {
                "accepted_without_further_scale_change": True,
                "reason": "pilot_mechanics_in_target",
                "final_scales": _current_scales(current),
            }
            round_reports.append({"round": r, "trial_config": str(trial_config), "diagnostics": diag, "status": status, "update": update})
            break

        next_cfg, update = tune_config_from_report(
            current,
            diag,
            target_low=target_low,
            target_high=target_high,
            min_scale=min_scale,
            max_scale=max_scale,
        )
        round_reports.append({"round": r, "trial_config": str(trial_config), "diagnostics": diag, "status": status, "update": update})
        current = next_cfg

    prepared = _prepare_final_config(
        current,
        final_outdir=final_outdir,
        final_name=final_name,
        final_niter=final_niter,
        final_burn=final_burn,
    )
    # Store provenance in the config itself.
    prepared.setdefault("sampler", {}).setdefault("self_tuning", {})
    prepared["sampler"]["self_tuning"].update({
        "version": "0.9.5",
        "accepted": bool(accepted),
        "rounds_run": len(round_reports),
        "target_low": float(target_low),
        "target_high": float(target_high),
        "target_stage1_min": float(target_stage1_min),
        "final_status": final_status,
    })
    write_config(prepared, out_config)

    summary = {
        "mode": "prepare_run",
        "version_target": "0.9.5",
        "config": str(config_path),
        "out_config": str(out_config),
        "accepted": bool(accepted),
        "rounds_requested": int(rounds),
        "rounds_run": len(round_reports),
        "pilot_niter": int(pilot_niter),
        "target_low": float(target_low),
        "target_high": float(target_high),
        "target_stage1_min": float(target_stage1_min),
        "final_scales": _current_scales(prepared),
        "final_run": dict(prepared.get("run", {}) or {}),
        "final_status": final_status,
        "round_reports": round_reports,
        "note": "Self-tuning targets sampler mechanics only. Run diagnose after the production chain for ESS/convergence.",
    }
    if out_report:
        Path(out_report).parent.mkdir(parents=True, exist_ok=True)
        Path(out_report).write_text(json.dumps(summary, indent=2, default=str))
    return summary

