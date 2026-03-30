from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np

from .plotting import simple_ess, load_plot_data


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _block_for_name(name: str, diagnostics: dict[str, Any]) -> str:
    meta = diagnostics.get("metadata", {}) if isinstance(diagnostics, dict) else {}
    blocks = meta.get("blocks", {}) if isinstance(meta, dict) else {}
    for block, names in blocks.items():
        if name in set(map(str, names)):
            return str(block)
    low = name.lower()
    if "timing model_tmparams" in low or low.endswith("_f0") or low.endswith("_f1"):
        return "timing"
    if "red_noise" in low:
        return "red"
    if "dm" in low:
        return "dm"
    if "efac" in low or "equad" in low or "tnequad" in low:
        return "white"
    return "other"


def timing_aliases(names: list[str], diagnostics: dict[str, Any]) -> dict[str, str]:
    meta = diagnostics.get("metadata", {}) if isinstance(diagnostics, dict) else {}
    timing_params = list(meta.get("timing_params", []) or []) if isinstance(meta, dict) else []
    pulsar = str(meta.get("pulsar", "")).strip() if isinstance(meta, dict) else ""
    out: dict[str, str] = {}
    tm_names = [n for n in names if "timing model_tmparams_" in n]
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


def display_name(name: str, diagnostics: dict[str, Any]) -> str:
    return timing_aliases([name], diagnostics).get(name, timing_aliases([name], diagnostics).get(name, name))


def diagnose_run_dir(
    run_dir: str | Path,
    *,
    burn: int | None = None,
    thin: int = 1,
    ess_warn: float = 100.0,
    ess_fail: float = 50.0,
    target_acceptance_low: float = 0.15,
    target_acceptance_high: float = 0.65,
    da_stage1_min: float = 0.05,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    data = load_plot_data(run_dir, allow_checkpoint=False)
    diagnostics = data.diagnostics or _read_json(run_dir / "diagnostics.json")
    if burn is None:
        burn = int(diagnostics.get("run", {}).get("burn", diagnostics.get("burn", 0)) or 0)
        if burn == 0:
            burn = int(_read_json(run_dir / "posterior_summary.json").get("burn", 0) or 0)
    burn = max(0, int(burn or 0))
    thin = max(1, int(thin or 1))
    chain = np.asarray(data.chain[burn::thin], dtype=float)
    logpost = np.asarray(data.logpost, dtype=float)
    names = list(data.names)

    issues: list[dict[str, Any]] = []
    suggestions: list[str] = []
    def add_issue(level: str, code: str, message: str, **extra):
        issues.append({"level": level, "code": code, "message": message, **extra})

    summary = diagnostics.get("summary", {}) if isinstance(diagnostics, dict) else {}
    lp0 = summary.get("logpost_initial")
    lpmax = summary.get("logpost_max")
    lpfinal = summary.get("logpost_final")
    climb = None
    if lp0 is not None and lpmax is not None:
        climb = float(lpmax) - float(lp0)
        if climb > 100 and burn < int(0.25 * data.n_samples):
            add_issue("fail", "burn_too_small_for_large_logpost_climb", "Large log-posterior climb but small burn-in fraction.", logpost_climb=climb, burn=burn, n_samples=data.n_samples)
            suggestions.append("Re-summarize/replot with a larger burn, then rerun if ESS is still poor.")

    if chain.shape[0] < 10:
        add_issue("fail", "too_few_postburn_samples", "Too few samples remain after burn/thin.", n_postburn=int(chain.shape[0]))

    ess_by_param: dict[str, dict[str, Any]] = {}
    if chain.shape[0] >= 4:
        aliases = timing_aliases(names, diagnostics)
        for i, name in enumerate(names):
            ess = simple_ess(chain[:, i])
            label = aliases.get(name, name)
            block = _block_for_name(name, diagnostics)
            ess_by_param[label] = {"ess": float(ess), "raw_name": name, "block": block}
        min_ess = min(v["ess"] for v in ess_by_param.values()) if ess_by_param else 0.0
        med_ess = float(np.median([v["ess"] for v in ess_by_param.values()])) if ess_by_param else 0.0
        if min_ess < ess_fail:
            add_issue("fail", "ess_below_fail_threshold", "At least one parameter has very low single-chain ESS.", min_ess=min_ess, threshold=ess_fail)
        elif min_ess < ess_warn:
            add_issue("warn", "ess_below_warning_threshold", "At least one parameter has low single-chain ESS.", min_ess=min_ess, threshold=ess_warn)
        if med_ess < ess_warn:
            add_issue("warn", "median_ess_low", "Median parameter ESS is low.", median_ess=med_ess, threshold=ess_warn)

    acc = diagnostics.get("acceptance_by_move", {}) if isinstance(diagnostics, dict) else {}
    for move, val in acc.items():
        a = float(val)
        if a < target_acceptance_low:
            add_issue("warn", "acceptance_too_low", f"Move {move} acceptance is low.", move=move, acceptance=a)
            suggestions.append(f"Decrease proposal scale for {move}.")
        if a > target_acceptance_high:
            add_issue("warn", "acceptance_too_high", f"Move {move} acceptance is high; proposal likely too small.", move=move, acceptance=a)
            suggestions.append(f"Increase proposal scale for {move}.")

    stages = diagnostics.get("stage_counts", {}) if isinstance(diagnostics, dict) else {}
    stage1 = int(stages.get("stage1", 0) or 0)
    stage2 = int(stages.get("stage2", 0) or 0)
    da_total = stage1 + stage2
    if da_total:
        stage1_frac = stage1 / da_total
        if stage1_frac < da_stage1_min:
            add_issue("warn", "da_stage1_filter_weak", "Delayed-acceptance stage-1 filter is rejecting too few proposals.", stage1_fraction=stage1_frac, stage1=stage1, stage2=stage2)
            suggestions.append("Increase timing proposal scale and/or improve the timing surrogate; current DA is mostly overhead.")
    else:
        stage1_frac = None

    sync_ok = diagnostics.get("sync_ok") if isinstance(diagnostics, dict) else None
    if sync_ok is False:
        add_issue("fail", "sync_failed", "Final cached/recomputed likelihood synchronization failed.")

    # Metadata sanity: white tnequad config versus active parameter names.
    meta = diagnostics.get("metadata", {}) if isinstance(diagnostics, dict) else {}
    component_kwargs = meta.get("component_kwargs", []) if isinstance(meta, dict) else []
    names_have_t2 = any("log10_t2equad" in n or "log10_tnequad" in n for n in names)
    if names_have_t2:
        active_white = meta.get("active_white_noise", {}) if isinstance(meta, dict) else {}
        # v0.9.4: prefer actual PTA parameter-name metadata over the
        # enterprise_extensions white_noise_block factory argument.  Some EPTA
        # builds expose log10_t2equad even when the factory kwarg is named
        # tnequad=False, so the old warning was misleading.
        if not isinstance(active_white, dict) or not (active_white.get("has_t2equad") or active_white.get("has_tnequad") or active_white.get("has_equad")):
            for kw in component_kwargs:
                if isinstance(kw, dict) and "tnequad" in kw and kw.get("tnequad") is False:
                    add_issue("warn", "metadata_tnequad_confusing", "Metadata reports tnequad=false while T2EQUAD parameters are active.")
                    break

    status = "pass"
    if any(i["level"] == "fail" for i in issues):
        status = "fail"
    elif issues:
        status = "warn"
    return {
        "ok": status == "pass",
        "status": status,
        "run_dir": str(run_dir),
        "burn": burn,
        "thin": thin,
        "n_samples_total": data.n_samples,
        "n_samples_used": int(chain.shape[0]),
        "n_dim": data.n_dim,
        "logpost_initial": lp0,
        "logpost_final": lpfinal,
        "logpost_max": lpmax,
        "logpost_climb": climb,
        "acceptance_by_move": acc,
        "stage_counts": stages,
        "da_stage1_fraction": stage1_frac,
        "ess_by_parameter": ess_by_param,
        "issues": issues,
        "suggestions": sorted(set(suggestions)),
    }
