from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import time
import numpy as np

from .config import load_config, write_config
from .io import ensure_dir, write_json, write_chain_npz, write_chain_csv, load_chain_npz
from .diagnostics import acceptance_by_move, stage_counts, summarize_chain, posterior_summary, tune_suggestions, compare_summaries
from .sampler import BlockedMetropolisWithinGibbs
from .proposals.gaussian import GaussianBlockProposal


@dataclass
class BuiltRun:
    model: Any
    pv: Any
    target: Any
    sampler: BlockedMetropolisWithinGibbs
    timing_fast: Any | None
    metadata: dict[str, Any]


class CountingTarget:
    def __init__(self, target):
        self.target = target
        self.n_loglike = 0
        self.n_logprior = 0

    def loglike(self, x):
        self.n_loglike += 1
        return self.target.loglike(x)

    def logprior(self, x):
        self.n_logprior += 1
        return self.target.logprior(x)

    def counts(self) -> dict[str, int]:
        return {'loglike': int(self.n_loglike), 'logprior': int(self.n_logprior)}


def build_full_timing_components_run(config: dict[str, Any]) -> BuiltRun:
    import libstempo as T
    from .enterprise.components import full_timing_component_suite
    from .enterprise.model_builder import build_component_pulsar_pta
    from .enterprise.vector import EnterpriseVectorLogPosterior
    from .parameters import parameter_vector_from_enterprise
    from .likelihood.enterprise_fast import QuadraticBlockFastLogLike

    data = config.get('data', {})
    model_cfg = config.get('model', {})
    sampler_cfg = config.get('sampler', {})
    run_cfg = config.get('run', {})
    par = data.get('par')
    tim = data.get('tim')
    if not par or not tim:
        raise ValueError('config.data.par and config.data.tim are required')
    maxobs = int(data.get('maxobs', 5000))
    t2p = T.tempopulsar(parfile=par, timfile=tim, maxobs=maxobs)
    available = {str(p) for p in t2p.pars()}
    requested = list(model_cfg.get('timing_params', ['F0', 'F1']))
    tmparams = [p for p in requested if p in available]
    if not tmparams:
        raise ValueError(f'None of requested timing parameters are available: {requested}')
    comps = full_timing_component_suite(
        timing_params=tmparams,
        nfreq=int(model_cfg.get('nfreq', 5)),
        include_ecorr=bool(model_cfg.get('include_ecorr', False)),
        include_solar_wind_gp=bool(model_cfg.get('include_solar_wind_gp', False)),
        expdip_tmin=float(model_cfg.get('expdip_tmin', 54000.0)),
        expdip_tmax=float(model_cfg.get('expdip_tmax', 55000.0)),
        include_expdip=bool(model_cfg.get('include_expdip', True)),
    )
    model = build_component_pulsar_pta(t2p, comps, keep_t2pulsar=True, label=str(model_cfg.get('label', 'ptablox_full_timing_components')))
    pv = parameter_vector_from_enterprise(model.pta)
    base_target = EnterpriseVectorLogPosterior(model.pta, pv)
    target = CountingTarget(base_target)
    rng = np.random.default_rng(int(run_cfg.get('seed', 314159)))
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=rng)

    timing_idx = pv.block_indices('timing')
    timing_fast = None
    if len(timing_idx):
        timing_fast = QuadraticBlockFastLogLike.from_exact(target.loglike, pv.x0, timing_idx, step=float(sampler_cfg.get('quad_step', 1e-3)))
        sampler.add_delayed_acceptance_move('timing_da', GaussianBlockProposal(timing_idx, np.eye(len(timing_idx)), scale=float(sampler_cfg.get('timing_scale', 5e-4))), timing_fast)

    scales = dict(sampler_cfg.get('scales', {}))
    defaults = {'white': 0.02, 'ecorr': 0.02, 'red': 0.05, 'dm': 0.05, 'scattering': 0.05, 'solar_wind': 0.05, 'expdip': 0.02, 'glitch': 5e-4, 'other': 0.02}
    for k, v in defaults.items():
        scales.setdefault(k, v)
    for block, idx in pv.blocks().items():
        if block == 'timing' or len(idx) == 0:
            continue
        sampler.add_mh_move(block, GaussianBlockProposal(idx, np.eye(len(idx)), scale=float(scales.get(block, scales.get('other', 0.02)))))

    metadata = {
        'par': par,
        'tim': tim,
        'nobs': int(len(t2p.toas())),
        'component_kinds': [c.kind for c in comps],
        'component_kwargs': [c.kwargs for c in comps],
        'timing_params': tmparams,
        'names': pv.names,
        'blocks': {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()},
        'block_counts': {k: int(len(idx)) for k, idx in pv.blocks().items()},
        'initial_scales': proposal_scales(sampler),
    }
    return BuiltRun(model=model, pv=pv, target=target, sampler=sampler, timing_fast=timing_fast, metadata=metadata)


def build_run(config: dict[str, Any]) -> BuiltRun:
    kind = config.get('model', {}).get('kind', 'full_timing_components')
    if kind != 'full_timing_components':
        raise ValueError(f'Unsupported v0.5 model kind: {kind!r}. Supported: full_timing_components')
    return build_full_timing_components_run(config)


def proposal_scales(sampler: BlockedMetropolisWithinGibbs) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, proposal, delayed, fast in sampler.moves:
        if hasattr(proposal, 'scale'):
            out[name] = float(proposal.scale)
    return out


def set_proposal_scale(sampler: BlockedMetropolisWithinGibbs, name: str, value: float) -> None:
    for move_name, proposal, delayed, fast in sampler.moves:
        if move_name == name and hasattr(proposal, 'scale'):
            proposal.scale = float(value)


def adapt_proposals_from_chain(sampler: BlockedMetropolisWithinGibbs, chain: np.ndarray, config: dict[str, Any]) -> None:
    adapt = config.get('sampler', {}).get('adapt', {})
    if not adapt.get('enabled', False):
        return
    if chain.shape[0] < 5:
        return
    acc = acceptance_by_move(sampler.stats)
    target = float(adapt.get('target_acceptance', 0.30))
    min_scale = float(adapt.get('min_scale', 1e-6))
    max_scale = float(adapt.get('max_scale', 1.0))
    for name, proposal, delayed, fast in sampler.moves:
        if not hasattr(proposal, 'scale'):
            continue
        a = acc.get(name)
        if a is None:
            continue
        if a < max(0.02, target / 3):
            proposal.scale = max(min_scale, proposal.scale * 0.7)
        elif a > min(0.95, target * 2.2):
            proposal.scale = min(max_scale, proposal.scale * 1.25)
        # Covariance adaptation: use warm-up empirical block covariance where possible.
        idx = getattr(proposal, 'idx', None)
        if idx is not None and len(idx) > 1 and chain.shape[0] >= int(adapt.get('window', 25)):
            arr = chain[:, np.asarray(idx, dtype=int)]
            cov = np.cov(arr, rowvar=False)
            if np.all(np.isfinite(cov)):
                proposal.cov = cov + 1e-8 * np.eye(len(idx))


def save_checkpoint(outdir: Path, chain: np.ndarray, logpost: np.ndarray, names: list[str], sampler: BlockedMetropolisWithinGibbs, config: dict[str, Any], metadata: dict[str, Any], completed: int) -> None:
    ckpt_dir = ensure_dir(outdir / 'checkpoints')
    payload = {
        'chain': chain,
        'logpost': logpost,
        'names': np.array(names, dtype=object),
        'rng_state': np.array(json.dumps(sampler.rng.bit_generator.state), dtype=object),
        'completed': np.array(int(completed)),
        'config': np.array(json.dumps(config, default=str), dtype=object),
        'metadata': np.array(json.dumps(metadata, default=str), dtype=object),
        'proposal_scales': np.array(json.dumps(proposal_scales(sampler)), dtype=object),
    }
    latest = ckpt_dir / 'checkpoint_latest.npz'
    tmp = latest.with_suffix('.npz.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **payload)
    tmp.replace(latest)
    numbered = ckpt_dir / f'checkpoint_{completed:08d}.npz'
    with open(numbered, 'wb') as f:
        np.savez(f, **payload)


def _load_checkpoint(path: str | Path) -> dict[str, Any]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def run_config(config_path: str | Path, resume_checkpoint: str | Path | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    run_cfg = config.get('run', {})
    outdir = ensure_dir(run_cfg.get('outdir', '/mnt/data/ptablox_runs/run'))
    write_config(config, outdir / 'config.resolved.json')
    built = build_run(config)
    niter = int(run_cfg.get('niter', 1000))
    checkpoint_interval = int(run_cfg.get('checkpoint_interval', 100))
    write_csv = bool(run_cfg.get('write_csv', True))

    if resume_checkpoint is not None:
        ck = _load_checkpoint(resume_checkpoint)
        prev_chain = np.asarray(ck['chain'], dtype=float)
        prev_logpost = np.asarray(ck['logpost'], dtype=float)
        x0 = prev_chain[-1].copy()
        completed = int(ck.get('completed', np.array(prev_chain.shape[0] - 1)))
        try:
            built.sampler.rng.bit_generator.state = json.loads(str(ck['rng_state'].item()))
        except Exception:
            pass
        chain = prev_chain
        logpost = prev_logpost
    else:
        x0 = built.pv.x0
        completed = 0
        chain = None
        logpost = None

    start = time.time()
    remaining = max(0, niter - completed)
    current_x = x0
    while remaining > 0:
        chunk = min(checkpoint_interval, remaining)
        local_chain, local_logpost, final = built.sampler.run(current_x, chunk, start_iter=completed)
        if chain is None:
            chain = local_chain
            logpost = local_logpost
        else:
            chain = np.vstack([chain, local_chain[1:]])
            logpost = np.concatenate([logpost, local_logpost[1:]])
        completed += chunk
        current_x = final.x.copy()
        warmup = int(config.get('sampler', {}).get('adapt', {}).get('warmup', 0))
        if completed <= warmup:
            adapt_proposals_from_chain(built.sampler, chain, config)
        save_checkpoint(outdir, chain, logpost, built.pv.names, built.sampler, config, built.metadata, completed)
        remaining = max(0, niter - completed)

    assert chain is not None and logpost is not None
    write_chain_npz(outdir / 'chain.npz', chain, logpost, built.pv.names, config=config, metadata=built.metadata)
    if write_csv:
        write_chain_csv(outdir / 'chain.csv', chain, logpost, built.pv.names)

    final_lp = float(built.target.logprior(chain[-1]))
    final_ll = float(built.target.loglike(chain[-1])) if np.isfinite(final_lp) else float('-inf')
    final_ll_repeat = float(built.target.loglike(chain[-1])) if np.isfinite(final_lp) else float('-inf')
    acc = acceptance_by_move(built.sampler.stats)
    scales = proposal_scales(built.sampler)
    summary = summarize_chain(chain, logpost)
    burn = int(run_cfg.get('burn', max(0, chain.shape[0] // 5)))
    posterior = posterior_summary(chain, built.pv.names, burn=burn)
    diagnostics = {
        'version_target': '0.5.0',
        'status': 'single-pulsar science beta, not production 1.0',
        'outdir': str(outdir),
        'niter_requested': niter,
        'niter_completed': int(chain.shape[0] - 1),
        'elapsed_seconds': float(time.time() - start),
        'finite_logpost': bool(np.all(np.isfinite(logpost))),
        'final_logprior': final_lp,
        'final_loglike': final_ll,
        'final_loglike_repeat': final_ll_repeat,
        'final_repeat_absdiff': abs(final_ll_repeat - final_ll) if np.isfinite(final_ll) else float('inf'),
        'sync_ok': bool(np.isfinite(final_ll) and abs(final_ll_repeat - final_ll) <= 1e-9),
        'likelihood_calls': built.target.counts(),
        'acceptance_by_move': acc,
        'stage_counts': stage_counts(built.sampler.stats),
        'proposal_scales_final': scales,
        'tune_suggestions': tune_suggestions(acc, scales),
        'summary': summary,
        'metadata': built.metadata,
        'chain_file': str(outdir / 'chain.npz'),
        'csv_file': str(outdir / 'chain.csv') if write_csv else None,
        'checkpoint_latest': str(outdir / 'checkpoints' / 'checkpoint_latest.npz'),
    }
    write_json(outdir / 'diagnostics.json', diagnostics)
    write_json(outdir / 'posterior_summary.json', {'burn': burn, 'posterior': posterior})
    readme = f"""PTABlox run directory\n\nStatus: {diagnostics['status']}\nCompleted iterations: {diagnostics['niter_completed']}\nFinite log posterior: {diagnostics['finite_logpost']}\nSynchronization check: {diagnostics['sync_ok']}\n\nPrimary files:\n- config.resolved.json\n- chain.npz\n- chain.csv\n- diagnostics.json\n- posterior_summary.json\n- checkpoints/checkpoint_latest.npz\n\nThis is a v0.5.0 beta workflow. Use diagnostics and baseline comparison before scientific interpretation.\n"""
    (outdir / 'README_RUN.txt').write_text(readme)
    return diagnostics


def summarize_run_dir(run_dir: str | Path, burn: int | None = None, thin: int = 1) -> dict[str, Any]:
    run_dir = Path(run_dir)
    ch = load_chain_npz(run_dir / 'chain.npz')
    chain = np.asarray(ch['chain'], dtype=float)
    logpost = np.asarray(ch['logpost'], dtype=float)
    names = [str(x) for x in ch['names'].tolist()]
    if burn is None:
        burn = max(0, chain.shape[0] // 5)
    out = {'run_dir': str(run_dir), 'burn': int(burn), 'thin': int(thin), 'summary': summarize_chain(chain, logpost), 'posterior': posterior_summary(chain, names, burn=burn, thin=thin)}
    write_json(run_dir / 'posterior_summary.json', out)
    return out


def compare_run_to_baseline(run_dir: str | Path, baseline_path: str | Path, tolerance_sigma: float = 0.5) -> dict[str, Any]:
    run_dir = Path(run_dir)
    current = summarize_run_dir(run_dir)
    baseline = json.loads(Path(baseline_path).read_text())
    comp = compare_summaries(current, baseline, tolerance_sigma=tolerance_sigma)
    out = {'run_dir': str(run_dir), 'baseline': str(baseline_path), 'comparison': comp}
    write_json(run_dir / 'baseline_comparison.json', out)
    return out
