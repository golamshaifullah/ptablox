from __future__ import annotations
from collections import defaultdict
import numpy as np

def acceptance_by_move(stats) -> dict[str, float]:
    counts = defaultdict(int)
    accepts = defaultdict(int)
    for s in stats:
        counts[s.name] += 1
        accepts[s.name] += int(bool(s.accepted))
    return {name: accepts[name] / counts[name] for name in counts}

def stage_counts(stats) -> dict[str, int]:
    out = defaultdict(int)
    for s in stats:
        out[s.stage] += 1
    return dict(out)


def stage_counts_by_move(stats) -> dict[str, dict[str, int]]:
    out = defaultdict(lambda: defaultdict(int))
    for s in stats:
        out[str(s.name)][str(s.stage)] += 1
    return {name: dict(counts) for name, counts in out.items()}


def da_efficiency_report(stage_counts_dict: dict[str, int] | None) -> dict[str, float | int | None]:
    stage_counts_dict = {} if stage_counts_dict is None else dict(stage_counts_dict)
    stage1 = int(stage_counts_dict.get("stage1", 0) or 0)
    stage2 = int(stage_counts_dict.get("stage2", 0) or 0)
    exact = int(stage_counts_dict.get("exact", 0) or 0)
    prior = int(stage_counts_dict.get("prior", 0) or 0)
    total = stage1 + stage2
    return {
        "stage1": stage1,
        "stage2": stage2,
        "exact": exact,
        "prior": prior,
        "da_total": total,
        "stage1_fraction": None if total == 0 else float(stage1 / total),
        "stage2_fraction": None if total == 0 else float(stage2 / total),
        "exact_calls_per_da_attempt": None if total == 0 else float(exact / total),
        "filtering_effective": None if total == 0 else bool((stage1 / total) >= 0.01),
    }


def summarize_chain(chain: np.ndarray, logpost: np.ndarray) -> dict[str, float | int]:
    chain = np.asarray(chain)
    logpost = np.asarray(logpost)
    return {
        "n_samples": int(chain.shape[0]),
        "n_dim": int(chain.shape[1]) if chain.ndim == 2 else 0,
        "logpost_initial": float(logpost[0]),
        "logpost_final": float(logpost[-1]),
        "logpost_max": float(np.nanmax(logpost)),
    }


def autocorr_1d(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return np.ones(1)
    if max_lag is None:
        max_lag = min(n - 1, 1000)
    x = x - np.mean(x)
    var = np.dot(x, x)
    if var <= 0:
        return np.ones(max_lag + 1)
    ac = np.empty(max_lag + 1)
    ac[0] = 1.0
    for lag in range(1, max_lag + 1):
        ac[lag] = np.dot(x[:-lag], x[lag:]) / var
    return ac


def ess_1d(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3 or np.nanstd(x) == 0:
        return float(n)
    ac = autocorr_1d(x, max_lag=min(n - 1, 1000))
    tau = 1.0
    for k in range(1, len(ac)):
        if ac[k] <= 0:
            break
        tau += 2.0 * ac[k]
    return float(max(1.0, n / tau))


def posterior_summary(chain: np.ndarray, names: list[str], burn: int = 0, thin: int = 1) -> dict[str, dict[str, float]]:
    arr = np.asarray(chain, dtype=float)
    arr = arr[int(burn)::int(max(1, thin))]
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        x = arr[:, j]
        out[name] = {
            'mean': float(np.mean(x)),
            'std': float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
            'q05': float(np.quantile(x, 0.05)),
            'q16': float(np.quantile(x, 0.16)),
            'q50': float(np.quantile(x, 0.50)),
            'q84': float(np.quantile(x, 0.84)),
            'q95': float(np.quantile(x, 0.95)),
            'ess': ess_1d(x),
        }
    return out


def tune_suggestions(acceptance: dict[str, float], current_scales: dict[str, float] | None = None, target: float = 0.30) -> dict[str, dict[str, float | str]]:
    current_scales = current_scales or {}
    out = {}
    for name, acc in acceptance.items():
        scale = float(current_scales.get(name.replace('timing_da', 'timing'), current_scales.get(name, np.nan)))
        if acc < max(0.02, target / 3):
            factor = 0.5
            action = 'decrease'
        elif acc > min(0.95, target * 2.2):
            factor = 1.5
            action = 'increase'
        else:
            factor = 1.0
            action = 'keep'
        out[name] = {'acceptance': float(acc), 'current_scale': scale, 'suggested_factor': factor, 'action': action, 'suggested_scale': float(scale * factor) if np.isfinite(scale) else float('nan')}
    return out


def compare_summaries(current: dict, baseline: dict, tolerance_sigma: float = 0.5) -> dict:
    cur = current.get('posterior', current)
    base = baseline.get('posterior', baseline)
    rows = []
    ok = True
    for name, c in cur.items():
        if name not in base:
            continue
        b = base[name]
        cstd = float(c.get('std', 0.0))
        bstd = float(b.get('std', 0.0))
        denom = max(1e-12, (cstd**2 + bstd**2)**0.5)
        z = abs(float(c.get('mean', 0.0)) - float(b.get('mean', 0.0))) / denom
        status = 'ok' if z <= tolerance_sigma else 'mismatch'
        ok = ok and (status == 'ok')
        rows.append({'name': name, 'current_mean': c.get('mean'), 'baseline_mean': b.get('mean'), 'z_like': z, 'status': status})
    return {'ok': bool(ok), 'tolerance_sigma': tolerance_sigma, 'n_compared': len(rows), 'rows': rows}
