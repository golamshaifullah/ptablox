from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import time
import numpy as np

from .config import load_config, write_config
from .io import ensure_dir, write_json, write_chain_npz, write_chain_csv, load_chain_npz
from .diagnostics import acceptance_by_move, stage_counts, stage_counts_by_move, summarize_chain, posterior_summary, tune_suggestions, compare_summaries, da_efficiency_report
from .sampler import BlockedMetropolisWithinGibbs
from .proposals.gaussian import GaussianBlockProposal
from .libstempo_utils import libstempo_kwargs_from_config, libstempo_loader_report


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


def _active_white_noise_metadata(names: list[str]) -> dict[str, Any]:
    lower = [str(n).lower() for n in names]
    return {
        'has_efac': any('efac' in n for n in lower),
        'has_equad': any('equad' in n for n in lower),
        'has_tnequad': any('tnequad' in n for n in lower),
        'has_t2equad': any('t2equad' in n for n in lower),
        'active_white_parameter_names': [str(n) for n in names if any(tok in str(n).lower() for tok in ('efac','equad','tnequad','t2equad'))],
        'note': 'derived from actual PTA parameter names, not only enterprise_extensions white_noise_block factory kwargs',
    }


def _timing_manifold_config_report(config: dict[str, Any], tmparams: list[str]) -> dict[str, Any] | None:
    """Optional no-fit timing-manifold calibration metadata for run reports.

    This does not replace the enterprise-backed sampler yet.  It records the
    calibrated local timing trust region so tune/proposal code can make an
    informed choice instead of using a blind fixed step.
    """
    sampler_cfg = config.get('sampler', {})
    tm_cfg = sampler_cfg.get('timing_manifold', {})
    if not isinstance(tm_cfg, dict) or not tm_cfg.get('enabled', False):
        return None
    data = config.get('data', {})
    par = data.get('par') or data.get('parfile')
    tim = data.get('tim') or data.get('timfile')
    if not par or not tim or not tmparams:
        return {'enabled': True, 'ok': False, 'reason': 'missing par/tim/timing_params'}
    try:
        from .timing import LibstempoResidualEngine
        from .likelihood.woodbury import WoodburyGPLikelihood
        from .likelihood.timing_manifold import TimingManifoldLikelihood
        engine = LibstempoResidualEngine(par, tim, tmparams, maxobs=int(data.get('maxobs', 5000)))
        r0 = engine.reference_residuals()
        var = max(float(np.var(r0)), 1e-24)
        noise = WoodburyGPLikelihood.diagonal(np.full(r0.size, var))
        jac_eps = None
        auto_eps_report = None
        if bool(tm_cfg.get('auto_eps', True)):
            jac_eps, auto_eps_report = engine.calibrate_eps(
                initial_eps=tm_cfg.get('eps', None),
                min_rms_delta_residual=float(tm_cfg.get('auto_eps_min_rms', 1e-11)),
                max_eps=float(tm_cfg.get('auto_eps_max', 1.0)),
                growth=float(tm_cfg.get('auto_eps_growth', 10.0)),
            )
        like = TimingManifoldLikelihood(engine, noise, jac_eps=jac_eps)
        steps = tm_cfg.get('trust_steps', [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2])
        trust = like.calibrate_trust_region(steps=steps, max_local_loglike_error=float(tm_cfg.get('max_local_loglike_error', 1.0)))
        return {
            'enabled': True,
            'ok': bool(trust.get('accepted') and not like.report().get('metric_rank_deficient')),
            'auto_eps_report': auto_eps_report,
            'trust_region': trust,
            'manifold': like.report(),
            'parameter_scales': engine.parameter_scale_report(),
            'engine_fit_count': int(getattr(engine, 'fit_count', 0)),
        }
    except Exception as exc:
        return {'enabled': True, 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}


def build_full_timing_components_run(config: dict[str, Any]) -> BuiltRun:
    import libstempo as T
    from .enterprise.components import full_timing_component_suite
    from .enterprise.model_builder import build_component_pulsar_pta
    from .parameters import parameter_vector_from_enterprise
    from .timing_selection import resolve_timing_parameters

    data = config.get('data', {})
    model_cfg = config.get('model', {})
    par = data.get('par')
    tim = data.get('tim')
    if not par or not tim:
        raise ValueError('config.data.par and config.data.tim are required')
    maxobs = int(data.get('maxobs', 5000))
    t2p = T.tempopulsar(parfile=par, timfile=tim, maxobs=maxobs)
    selection = resolve_timing_parameters(t2p, model_cfg.get('timing_params', ['F0', 'F1']))
    tmparams = list(selection.selected)
    comps = full_timing_component_suite(
        timing_params=tmparams,
        nfreq=int(model_cfg.get('nfreq', 5)),
        include_ecorr=bool(model_cfg.get('include_ecorr', False)),
        include_solar_wind_gp=bool(model_cfg.get('include_solar_wind_gp', False)),
        expdip_tmin=float(model_cfg.get('expdip_tmin', 54000.0)),
        expdip_tmax=float(model_cfg.get('expdip_tmax', 55000.0)),
        include_expdip=bool(model_cfg.get('include_expdip', True)),
    )
    model = build_component_pulsar_pta(
        t2p,
        comps,
        keep_t2pulsar=True,
        label=str(model_cfg.get('label', 'ptablox_full_timing_components')),
    )
    pv = parameter_vector_from_enterprise(model.pta)
    metadata = {
        'par': par,
        'tim': tim,
        'nobs': int(len(t2p.toas())),
        'component_kinds': [c.kind for c in comps],
        'component_kwargs': [c.kwargs for c in comps],
        'timing_params': tmparams,
        'timing_parameter_selection': selection.report(),
    }
    return _build_sampler_from_model(config, model, pv, metadata)


def _timing_scale_for_block(sampler_cfg: dict[str, Any], block: str) -> float:
    block_scales = sampler_cfg.get('timing_scales', {})
    if isinstance(block_scales, dict):
        if block in block_scales:
            return float(block_scales[block])
        base = block.split("_", 1)[0]
        if base in block_scales:
            return float(block_scales[base])
    scales = sampler_cfg.get('scales', {})
    if isinstance(scales, dict):
        if f'timing:{block}' in scales:
            return float(scales[f'timing:{block}'])
        if 'timing' in scales:
            return float(scales['timing'])
    return float(sampler_cfg.get('timing_scale', 0.05))


def _split_large_timing_blocks(blocks: dict[str, np.ndarray], max_size: int) -> dict[str, np.ndarray]:
    max_size = int(max_size)
    if max_size < 1:
        raise ValueError('sampler.timing_da.max_block_size must be >= 1')
    out: dict[str, np.ndarray] = {}
    for name, idx in blocks.items():
        idx = np.asarray(idx, dtype=int)
        if idx.size <= max_size:
            out[name] = idx
            continue
        for start in range(0, idx.size, max_size):
            number = start // max_size + 1
            out[f'{name}_{number}'] = idx[start:start + max_size]
    return out


def _build_sampler_from_model(config: dict[str, Any], model, pv, extra_metadata: dict[str, Any]) -> BuiltRun:
    """Build exact Enterprise/TEMPO2 sampling with optional stage-one screening.

    Timing delayed acceptance always performs the exact stage-two likelihood.
    The frozen quadratic is only a proposal screen and is shared by all timing
    blocks so every block sees one deterministic approximate target.
    """
    from .enterprise.vector import EnterpriseVectorLogPosterior, RollbackSafeEnterpriseVectorLogPosterior
    from .likelihood.frozen_timing import FrozenBlockQuadraticLogLike
    from .timing_selection import resolve_timing_blocks
    from .kernels.random_scan import RandomScanTimingMove

    sampler_cfg = config.get('sampler', {})
    run_cfg = config.get('run', {})
    timing_names = [str(x) for x in extra_metadata.get('timing_params', [])]
    psr = getattr(model, 'pulsar', None)
    live_t2pulsar = getattr(psr, 't2pulsar', None)
    timing_reference = getattr(psr, 'tmparams_orig', None)
    if timing_names and live_t2pulsar is not None and timing_reference is not None:
        guard_interval = int(
            (sampler_cfg.get('timing_da', {}) or {}).get('state_guard_interval', 100)
        )
        base_target = RollbackSafeEnterpriseVectorLogPosterior(
            model.pta,
            pv,
            t2pulsar=live_t2pulsar,
            timing_reference=timing_reference,
            timing_names=timing_names,
            verify_interval=guard_interval,
        )
    else:
        base_target = EnterpriseVectorLogPosterior(model.pta, pv)
    target = CountingTarget(base_target)
    rng = np.random.default_rng(int(run_cfg.get('seed', 314159)))
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=rng)

    hybrid_cfg = sampler_cfg.get('hybrid', {}) or {}
    use_hybrid = bool(isinstance(hybrid_cfg, dict) and hybrid_cfg.get('enabled', False))
    timing_idx = pv.blocks().get('timing', np.asarray([], dtype=int))
    timing_blocks: dict[str, np.ndarray] = {}
    use_da = False
    timing_fast = None
    timing_metadata: dict[str, Any] = {
        'enabled': False,
        'exact_stage_two': True,
        'timing_params': timing_names,
    }
    if len(timing_idx):
        if len(timing_names) != len(timing_idx):
            raise ValueError(
                f"Nonlinear timing metadata mismatch: {len(timing_names)} TEMPO2 names "
                f"for {len(timing_idx)} Enterprise timing coordinates"
            )
        da_cfg = sampler_cfg.get('timing_da', {})
        if not isinstance(da_cfg, dict):
            raise ValueError('sampler.timing_da must be a mapping')
        timing_blocks = resolve_timing_blocks(
            timing_names,
            timing_idx,
            da_cfg.get('blocks', 'auto'),
        )
        timing_blocks = _split_large_timing_blocks(
            timing_blocks,
            int(da_cfg.get('max_block_size', 4)),
        )
        use_da = bool(da_cfg.get('enabled', True))
        if use_da:
            timing_fast = FrozenBlockQuadraticLogLike.from_exact(
                target.loglike,
                pv.x0,
                timing_idx,
                timing_names,
                timing_blocks,
                step=da_cfg.get('fd_step', sampler_cfg.get('quad_step', 0.05)),
                hessian=str(da_cfg.get('hessian', 'auto')),
                max_full_block_size=int(da_cfg.get('max_full_block_size', 3)),
                max_abs_element=da_cfg.get('max_abs_hessian_element', 1.0e12),
            )
        timing_proposals = {
            block_name: GaussianBlockProposal(
                idx,
                np.eye(len(idx)),
                scale=_timing_scale_for_block(sampler_cfg, block_name),
                name=f'timing_{block_name}',
            )
            for block_name, idx in timing_blocks.items()
        }
        weights_cfg = da_cfg.get('block_weights', {})
        if weights_cfg is not None and not isinstance(weights_cfg, dict):
            raise ValueError('sampler.timing_da.block_weights must be a mapping')
        random_scan = RandomScanTimingMove(
            timing_proposals,
            fast_loglike=timing_fast if use_da else None,
            weights=weights_cfg or None,
        )
        if not use_hybrid:
            sampler.add_custom_move('timing_random_scan', random_scan)
        timing_metadata = {
            'enabled': bool(use_da),
            'exact_stage_two': True,
            'exact_target': 'enterprise_pta_get_lnlikelihood_with_live_tempo2_timing_block',
            'surrogate_role': 'stage_one_screen_only' if use_da else None,
            'timing_params': timing_names,
            'blocks': {
                name: [timing_names[list(timing_idx).index(int(i))] for i in idx]
                for name, idx in timing_blocks.items()
            },
            'proposal_scales': {
                name: _timing_scale_for_block(sampler_cfg, name) for name in timing_blocks
            },
            'schedule': random_scan.report(),
            'surrogate': None if timing_fast is None else timing_fast.report(),
            'scope_note': (
                'All selected scalar parameters are exposed by libstempo.pars() and evaluated by '
                'the exact enterprise_extensions TEMPO2 timing signal, including JUMPn parameters '
                'when the installed libstempo exposes them.'
            ),
        }

    scales = dict(sampler_cfg.get('scales', {}))
    defaults = {
        'white': 0.02,
        'ecorr': 0.02,
        'red': 0.05,
        'dm': 0.05,
        'scattering': 0.05,
        'solar_wind': 0.05,
        'expdip': 0.02,
        'glitch': 5e-4,
        'other': 0.02,
    }
    for k, v in defaults.items():
        scales.setdefault(k, v)
    hybrid_metadata = None
    if use_hybrid:
        from .hybrid_blocks import build_hybrid_blocks
        from .proposals.hybrid import HybridBlockProposal
        from .kernels.hybrid import HybridRandomScanMove
        block_specs, delayed_blocks, block_weights = build_hybrid_blocks(
            pv.names, pv.blocks(), timing_names, timing_blocks, hybrid_cfg
        )
        adapt_cfg = sampler_cfg.get('adapt', {}) or {}
        mix = hybrid_cfg.get('proposal_mixture', {}) or {}
        overrides = hybrid_cfg.get('block_overrides', {}) or {}
        if not isinstance(overrides, dict):
            raise ValueError('sampler.hybrid.block_overrides must be a mapping')
        proposals = {}
        for block_name, idx in block_specs.items():
            if block_name.startswith('timing:'):
                base = block_name.split(':', 1)[1]
                initial_scale = _timing_scale_for_block(sampler_cfg, base)
                target_acc = float(hybrid_cfg.get('targets', {}).get('timing', 0.35))
            elif block_name.startswith('white:'):
                initial_scale = float(scales.get('white', 0.05)); target_acc = float(hybrid_cfg.get('targets', {}).get('white', 0.35))
            elif block_name.startswith('ecorr:'):
                initial_scale = float(scales.get('ecorr', 0.05)); target_acc = float(hybrid_cfg.get('targets', {}).get('ecorr', 0.40))
            elif 'red' in block_name:
                initial_scale = float(scales.get('red', 0.1)); target_acc = float(hybrid_cfg.get('targets', {}).get('red', 0.35))
            else:
                initial_scale = float(scales.get('other', 0.05)); target_acc = float(hybrid_cfg.get('targets', {}).get('other', 0.30))
            override = overrides.get(block_name, {}) or {}
            if not isinstance(override, dict):
                raise ValueError(f'sampler.hybrid.block_overrides[{block_name!r}] must be a mapping')
            block_mix = override.get('proposal_mixture', mix) or {}
            initial_scale = float(override.get('initial_scale', initial_scale))
            target_acc = float(override.get('target_acceptance', target_acc))
            proposals[block_name] = HybridBlockProposal(
                idx=np.asarray(idx, dtype=int), name=block_name, scale=initial_scale,
                weights=block_mix or {
                    'adaptive': 0.45, 'scam': 0.25, 'fixed': 0.15,
                    'wide': 0.0, 'de': 0.15,
                },
                warmup=int(adapt_cfg.get('warmup', 0)) if adapt_cfg.get('enabled', False) else 0,
                target_acceptance=target_acc,
                adapt_interval=int(override.get('adapt_interval', adapt_cfg.get('interval', adapt_cfg.get('window', 100)))),
                window=int(override.get('window', adapt_cfg.get('window', 1000))),
                min_scale=float(adapt_cfg.get('min_scale', 1e-6)),
                max_scale=float(adapt_cfg.get('max_scale', 10.0)),
                shrink=float(override.get('covariance_shrinkage', adapt_cfg.get('covariance_shrinkage', 0.15))),
                fixed_scale=(None if 'fixed_scale' not in override else float(override['fixed_scale'])),
                wide_scale=float(override.get('wide_scale', hybrid_cfg.get('wide_scale', 5.0))),
            )
        hybrid_move = HybridRandomScanMove(
            proposals=proposals, delayed_blocks=delayed_blocks if use_da else set(),
            fast_loglike=timing_fast if use_da else None, weights=block_weights,
        )
        sampler.add_custom_move('hybrid_random_scan', hybrid_move)
        hybrid_metadata = hybrid_move.report()
    else:
        for block, idx in pv.blocks().items():
            if block == 'timing' or len(idx) == 0:
                continue
            sampler.add_mh_move(
                block,
                GaussianBlockProposal(
                    idx,
                    np.eye(len(idx)),
                    scale=float(scales.get(block, scales.get('other', 0.02))),
                ),
            )

    from .naming import parameter_output_names
    output_names, parameter_name_map = parameter_output_names(
        pv.names, timing_names, timing_idx
    )
    metadata = dict(extra_metadata)
    metadata.update({
        'names': output_names,
        'display_names': output_names,
        'raw_names': list(pv.names),
        'parameter_name_map': parameter_name_map,
        'blocks': {
            k: [output_names[int(i)] for i in idx]
            for k, idx in pv.blocks().items()
        },
        'block_counts': {k: int(len(idx)) for k, idx in pv.blocks().items()},
        'initial_scales': proposal_scales(sampler),
        'active_white_noise': _active_white_noise_metadata(pv.names),
        'timing_delayed_acceptance': timing_metadata,
        'hybrid_sampler': hybrid_metadata,
        'scientific_target': 'exact Enterprise/TEMPO2 posterior; no surrogate-only acceptance',
        'tempo2_state_guard': (
            base_target.guard_report() if hasattr(base_target, 'guard_report') else {'enabled': False}
        ),
    })
    return BuiltRun(
        model=model,
        pv=pv,
        target=target,
        sampler=sampler,
        timing_fast=timing_fast,
        metadata=metadata,
    )


def _none_or_int(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {'none', 'null', 'off', 'false', ''}:
        return None
    return int(value)


def build_component_config_run(config: dict[str, Any]) -> BuiltRun:
    """Build a single-pulsar enterprise-backed model from explicit component switches.

    This is the DR2/noisefile-aware runner added after v0.5.0. It does not add
    DM/chromatic/scattering/solar-wind/expdip unless the config explicitly
    enables them. It also passes the provided noise JSON to enterprise as default
    parameters and uses it as PTABlox's initial vector where matching parameters
    exist.
    """
    import libstempo as T
    from .enterprise.components import spec
    from .enterprise.model_builder import build_component_pulsar_pta
    from .parameters import parameter_vector_from_enterprise
    from .timing_selection import resolve_timing_parameters

    data = config.get('data', {})
    model_cfg = config.get('model', {})
    comps_cfg = model_cfg.get('components', {})
    par = data.get('par') or data.get('parfile')
    tim = data.get('tim') or data.get('timfile')
    if not par or not tim:
        raise ValueError('config.data.par/config.data.tim are required')
    load_kwargs = libstempo_kwargs_from_config(data, default_maxobs=5000, default_dofit=True)
    maxobs = int(load_kwargs.get('maxobs', data.get('maxobs', 5000)))
    noise_json = data.get('noise_json') or data.get('noise')
    default_params: dict[str, Any] = {}
    if noise_json:
        default_params = json.loads(Path(noise_json).read_text())

    t2p = T.tempopulsar(parfile=par, timfile=tim, **load_kwargs)
    enterprise_loader_report = libstempo_loader_report(
        parfile=par,
        timfile=tim,
        call_kwargs=load_kwargs,
        t2pulsar=t2p,
        loader_label='enterprise_reference_component_config',
    )
    # Generic DR2/noisefile-aware frequency-bin support.  This means users do
    # not need a PTABlox code patch per pulsar: red/dm/chromatic Fourier-bin
    # counts can come from one combined JSON or from explicit config values.
    pulsar_name = str(data.get('pulsar') or model_cfg.get('pulsar') or getattr(t2p, 'name', ''))
    freqbins = {'red': None, 'dm': None, 'chrom': None}
    if data.get('freqbins_json'):
        try:
            from .config import _read_freqbins
            freqbins = _read_freqbins(data.get('freqbins_json'), pulsar_name)
        except Exception as exc:
            raise ValueError(f"Failed to read freqbins_json={data.get('freqbins_json')!r} for pulsar={pulsar_name!r}: {exc}") from exc

    comps_cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in comps_cfg.items()}
    if freqbins.get('red') is not None:
        red_cfg = dict(comps_cfg.get('red', {}))
        red_cfg.setdefault('enabled', True)
        red_cfg.setdefault('nfreq', freqbins.get('red'))
        comps_cfg['red'] = red_cfg
    if freqbins.get('dm') is not None:
        dm_cfg = dict(comps_cfg.get('dm', {}))
        dm_cfg.setdefault('enabled', True)
        dm_cfg.setdefault('nfreq', freqbins.get('dm'))
        comps_cfg['dm'] = dm_cfg
    if freqbins.get('chrom') is not None:
        scat_cfg = dict(comps_cfg.get('scattering', comps_cfg.get('chromatic', {})))
        scat_cfg.setdefault('enabled', True)
        scat_cfg.setdefault('nfreq', freqbins.get('chrom'))
        comps_cfg['scattering'] = scat_cfg

    specs = []
    nl = comps_cfg.get('nonlinear_timing', {})
    timing_selection = None
    if nl.get('enabled', True):
        requested = nl.get('params', model_cfg.get('timing_params', ['F0', 'F1']))
        timing_selection = resolve_timing_parameters(t2p, requested)
        tmparams = list(timing_selection.selected)
        specs.append(spec('nonlinear_timing', tmparam_list=tmparams))
    else:
        tmparams = []

    linear = comps_cfg.get('linear_timing', {})
    if linear.get('enabled', False):
        specs.append(spec('timing', use_svd=bool(linear.get('use_svd', False))))

    white = comps_cfg.get('white', {})
    if white.get('enabled', True):
        specs.append(spec(
            'white',
            vary=bool(white.get('vary', True)),
            inc_ecorr=bool(white.get('ecorr', False)),
            gp_ecorr=bool(white.get('gp_ecorr', True)),
            tnequad=bool(white.get('tnequad_arg', False)),
            select=str(white.get('select', 'backend')),
        ))

    red = comps_cfg.get('red', {})
    red_nfreq = _none_or_int(red.get('nfreq', red.get('components', None)))
    if red.get('enabled', red_nfreq is not None) and red_nfreq is not None:
        specs.append(spec('rn', psd=red.get('psd', 'powerlaw'), prior=red.get('prior', 'log-uniform'), components=int(red_nfreq)))

    dm = comps_cfg.get('dm', {})
    dm_nfreq = _none_or_int(dm.get('nfreq', dm.get('components', None)))
    if dm.get('enabled', dm_nfreq is not None) and dm_nfreq is not None:
        specs.append(spec('dm', gp_kernel=dm.get('gp_kernel', 'diag'), psd=dm.get('psd', 'powerlaw'), prior=dm.get('prior', 'log-uniform'), components=int(dm_nfreq)))

    scat = comps_cfg.get('scattering', comps_cfg.get('chromatic', {}))
    scat_nfreq = _none_or_int(scat.get('nfreq', scat.get('components', None)))
    if scat.get('enabled', scat_nfreq is not None) and scat_nfreq is not None:
        specs.append(spec('scattering', gp_kernel=scat.get('gp_kernel', 'diag'), psd=scat.get('psd', 'powerlaw'), prior=scat.get('prior', 'log-uniform'), components=int(scat_nfreq), idx=int(scat.get('idx', 4)), name=str(scat.get('name', 'scattering'))))

    sw = comps_cfg.get('solar_wind', {})
    if sw.get('enabled', False):
        specs.append(spec('solar_wind', include_swgp=bool(sw.get('include_swgp', False)), swgp_basis=sw.get('swgp_basis', 'powerlaw')))

    exp = comps_cfg.get('expdip', comps_cfg.get('exponential_dip', {}))
    if exp.get('enabled', False):
        specs.append(spec('expdip', tmin=float(exp['tmin']), tmax=float(exp['tmax']), idx=int(exp.get('idx', 2)), sign=str(exp.get('sign', 'negative')), name=str(exp.get('name', 'dmexp'))))

    if not specs:
        raise ValueError('No model components enabled')

    model = build_component_pulsar_pta(
        t2p,
        specs,
        default_params=default_params,
        keep_t2pulsar=True,
        label=str(model_cfg.get('label', 'ptablox_component_config')),
    )
    pv = parameter_vector_from_enterprise(model.pta, initial_params=default_params)
    metadata = {
        'model_kind': model_cfg.get('kind', 'component_config'),
        'par': par,
        'tim': tim,
        'libstempo_load_kwargs': dict(load_kwargs),
        'libstempo_loader_report': enterprise_loader_report,
        'noise_json': noise_json,
        'nobs': int(len(t2p.toas())),
        'pulsar': pulsar_name,
        'freqbins_json': data.get('freqbins_json'),
        'frequency_bins': model_cfg.get('frequency_bins', {k: (None if v is None else int(v)) for k, v in freqbins.items()}),
        'component_kinds': [c.kind for c in specs],
        'component_kwargs': [c.kwargs for c in specs],
        'timing_params': tmparams,
        'timing_parameter_selection': None if timing_selection is None else timing_selection.report(),
        'default_param_names': sorted(default_params.keys()),
    }
    tm_report = _timing_manifold_config_report(config, tmparams)
    if tm_report is not None:
        metadata['timing_manifold_calibration'] = tm_report
    return _build_sampler_from_model(config, model, pv, metadata)


def build_fast_single_pulsar_woodbury_run(config: dict[str, Any]) -> BuiltRun:
    """Build the v0.11 fast single-pulsar white+RN+timing sampler.

    This backend is intentionally narrow and bypasses enterprise inside the
    likelihood loop.  It supports one pulsar with backend EFAC+T2EQUAD, red
    noise powerlaw Fourier GP, and scaled nonlinear timing offsets.  Enterprise
    remains the reference backend for unsupported components.
    """
    from .custom_backend import FastSinglePulsarWoodburyTarget, calibrate_fast_target_from_built

    data = config.get('data', {})
    model_cfg = config.get('model', {})
    sampler_cfg = config.get('sampler', {})
    run_cfg = config.get('run', {})
    par = data.get('par') or data.get('parfile')
    tim = data.get('tim') or data.get('timfile')
    noise_json = data.get('noise_json') or data.get('noise')
    if not par or not tim:
        raise ValueError('fast backend requires config.data.par and config.data.tim')
    pulsar = str(data.get('pulsar') or model_cfg.get('pulsar') or 'J0030+0451')
    comps = model_cfg.get('components', {})
    nl = comps.get('nonlinear_timing', {}) if isinstance(comps, dict) else {}
    requested = list(nl.get('params', model_cfg.get('timing_params', ['F0', 'F1'])))
    red_cfg = comps.get('red', {}) if isinstance(comps, dict) else {}
    nfreq = red_cfg.get('nfreq', red_cfg.get('components', None))
    if nfreq is None:
        fb = model_cfg.get('frequency_bins', {}) if isinstance(model_cfg.get('frequency_bins', {}), dict) else {}
        nfreq = fb.get('red', None)
    if nfreq is None:
        nfreq = int(model_cfg.get('nfreq', 10))
    fast_load_kwargs = libstempo_kwargs_from_config(data, default_maxobs=data.get('maxobs', None), default_dofit=True)
    target0 = FastSinglePulsarWoodburyTarget.from_files(
        par=par,
        tim=tim,
        noise_json=noise_json,
        pulsar=pulsar,
        nfreq=int(nfreq),
        timing_params=requested,
        maxobs=fast_load_kwargs.get('maxobs', data.get('maxobs', None)),
        dofit=bool(fast_load_kwargs.get('dofit', True)),
    )
    prior_source = 'fast_internal_uniforms'
    if bool(sampler_cfg.get('fast_use_enterprise_priors', True)):
        try:
            ref_cfg = json.loads(json.dumps(config, default=str))
            ref_cfg.setdefault('model', {})['kind'] = 'dr2_single_pulsar'
            ref_cfg.pop('likelihood_backend', None)
            ref_cfg.get('model', {}).pop('likelihood_backend', None)
            ref_built = build_component_config_run(ref_cfg)
            if list(ref_built.pv.names) == list(target0.pv.names):
                target0.pv = ref_built.pv
                target0._idx = {name: i for i, name in enumerate(target0.pv.names)}
                prior_source = 'enterprise_parameter_vector'
                calibrate_fast_target_from_built(
                    target0,
                    ref_built,
                    eps=float(sampler_cfg.get('enterprise_delay_eps', 1.0e-4)),
                    mode=str(sampler_cfg.get('enterprise_delay_mode', 'fd_jacobian')),
                    ndiag_mode=str(sampler_cfg.get('enterprise_ndiag_mode', 'calibrated_local')),
                    ndiag_guard_draws=int(sampler_cfg.get('enterprise_ndiag_guard_draws', 4)),
                    ndiag_guard_tol=float(sampler_cfg.get('enterprise_ndiag_guard_tol', 1.0e-8)),
                )
            else:
                prior_source = 'fast_internal_uniforms_name_mismatch'
        except Exception as exc:
            prior_source = f'fast_internal_uniforms_enterprise_prior_unavailable:{type(exc).__name__}'
    pv = target0.pv
    target = CountingTarget(target0)
    rng = np.random.default_rng(int(run_cfg.get('seed', 314159)))
    sampler = BlockedMetropolisWithinGibbs(target.loglike, target.logprior, rng=rng)
    scales = dict(sampler_cfg.get('scales', {}))
    defaults = {'timing': float(sampler_cfg.get('timing_scale', 0.10)), 'white': 0.112, 'red': 0.9, 'other': 0.05}
    for k, v in defaults.items():
        scales.setdefault(k, v)
    for block, idx in pv.blocks().items():
        if len(idx) == 0:
            continue
        sampler.add_mh_move(block, GaussianBlockProposal(idx, np.eye(len(idx)), scale=float(scales.get(block, scales.get('other', 0.05)))))
    metadata = {
        'model_kind': 'fast_single_pulsar_woodbury',
        'likelihood_backend': 'fast_single_pulsar_woodbury',
        'backend_scope': 'single pulsar; backend EFAC+T2EQUAD; red-noise powerlaw; nonlinear timing offsets; no ECORR/DM/chrom/GWB',
        'par': par,
        'tim': tim,
        'libstempo_load_kwargs': dict(fast_load_kwargs),
        'libstempo_loader_report': target0.report().get('libstempo_loader_report'),
        'noise_json': noise_json,
        'pulsar': pulsar,
        'nobs': int(target0.toa_table.nobs),
        'frequency_bins': {'red': int(nfreq), 'dm': None, 'chrom': None},
        'component_kinds': ['nonlinear_timing', 'white', 'rn'],
        'timing_params': list(requested),
        'names': pv.names,
        'blocks': {k: [pv.names[int(i)] for i in idx] for k, idx in pv.blocks().items()},
        'block_counts': {k: int(len(idx)) for k, idx in pv.blocks().items()},
        'initial_scales': proposal_scales(sampler),
        'active_white_noise': _active_white_noise_metadata(pv.names),
        'fast_backend_report_initial': target0.report(),
        'fast_prior_source': prior_source,
    }
    return BuiltRun(model=target0, pv=pv, target=target, sampler=sampler, timing_fast=None, metadata=metadata)

def build_run(config: dict[str, Any]) -> BuiltRun:
    kind = config.get('model', {}).get('kind', 'full_timing_components')
    backend = config.get('likelihood_backend') or config.get('model', {}).get('likelihood_backend') or config.get('sampler', {}).get('likelihood_backend')
    if kind in {'fast_single_pulsar_woodbury'} or backend in {'fast_single_pulsar_woodbury', 'fast'}:
        return build_fast_single_pulsar_woodbury_run(config)
    if kind in {'full_timing_components'}:
        return build_full_timing_components_run(config)
    if kind in {'component_config', 'dr2_single_pulsar', 'j0030_dr2_redonly'}:
        return build_component_config_run(config)
    raise ValueError(
        f'Unsupported model kind/backend: kind={kind!r}, backend={backend!r}. Supported: '
        'full_timing_components, component_config, dr2_single_pulsar, j0030_dr2_redonly, fast_single_pulsar_woodbury'
    )


def _named_proposals(sampler: BlockedMetropolisWithinGibbs):
    for move_name, proposal, delayed, fast in sampler.moves:
        sub = getattr(proposal, 'proposals', None)
        if isinstance(sub, dict):
            if proposal.__class__.__name__ == 'HybridRandomScanMove':
                for sub_name, sub_proposal in sub.items():
                    yield f'hybrid:{sub_name}', sub_proposal
            else:
                prefix = 'timing_da' if getattr(proposal, 'fast_loglike', None) is not None else 'timing_exact'
                for sub_name, sub_proposal in sub.items():
                    yield f'{prefix}:{sub_name}', sub_proposal
        else:
            yield move_name, proposal


def proposal_scales(sampler: BlockedMetropolisWithinGibbs) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, proposal in _named_proposals(sampler):
        if hasattr(proposal, 'scale'):
            out[name] = float(proposal.scale)
    return out


def proposal_reports(sampler: BlockedMetropolisWithinGibbs) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, proposal in _named_proposals(sampler):
        report = getattr(proposal, 'report', None)
        if callable(report):
            value = report()
            if isinstance(value, dict):
                out[name] = value
    return out


def set_proposal_scale(sampler: BlockedMetropolisWithinGibbs, name: str, value: float) -> None:
    for move_name, proposal in _named_proposals(sampler):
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
    for name, proposal in _named_proposals(sampler):
        if proposal.__class__.__name__ == 'HybridBlockProposal':
            continue
        if not hasattr(proposal, 'scale'):
            continue
        a = acc.get(name)
        if a is None:
            continue
        if a < max(0.02, target / 3):
            proposal.scale = max(min_scale, proposal.scale * 0.7)
        elif a > min(0.95, target * 2.2):
            proposal.scale = min(max_scale, proposal.scale * 1.25)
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
        'sampler_state': np.array(json.dumps({name: move.state_dict() for name, move, delayed, fast in sampler.moves if hasattr(move, 'state_dict')}, default=str), dtype=object),
        'checkpoint_schema_version': np.array(2),
        'ptablox_version': np.array(__import__('ptablox').__version__, dtype=object),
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


def run_config(config_path: str | Path, resume_checkpoint: str | Path | None = None, *, progress: bool | None = None, extra_niter: int | None = None, target_niter: int | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    run_cfg = config.get('run', {})
    outdir = ensure_dir(run_cfg.get('outdir', '/mnt/data/ptablox_runs/run'))
    write_config(config, outdir / 'config.resolved.json')
    built = build_run(config)
    niter = int(run_cfg.get('niter', 1000))
    requested_config_niter = niter
    checkpoint_interval = int(run_cfg.get('checkpoint_interval', 100))
    write_csv = bool(run_cfg.get('write_csv', True))
    if progress is None:
        progress = bool(run_cfg.get('progress', True))

    if resume_checkpoint is not None:
        ck = _load_checkpoint(resume_checkpoint)
        prev_chain = np.asarray(ck['chain'], dtype=float)
        prev_logpost = np.asarray(ck['logpost'], dtype=float)
        x0 = prev_chain[-1].copy()
        completed = int(ck.get('completed', np.array(prev_chain.shape[0] - 1)))
        if 'rng_state' in ck:
            try:
                built.sampler.rng.bit_generator.state = json.loads(str(ck['rng_state'].item()))
            except Exception as exc:
                raise RuntimeError(f"failed to restore checkpoint RNG state: {exc}") from exc
        if 'sampler_state' in ck:
            try:
                saved_sampler_state = json.loads(str(ck['sampler_state'].item()))
                for move_name, move, delayed, fast in built.sampler.moves:
                    if move_name in saved_sampler_state and hasattr(move, 'load_state_dict'):
                        move.load_state_dict(saved_sampler_state[move_name])
            except Exception as exc:
                raise RuntimeError(f"failed to restore checkpoint sampler state: {exc}") from exc
        chain = prev_chain
        logpost = prev_logpost
        if extra_niter is not None:
            niter = completed + int(extra_niter)
        if target_niter is not None:
            niter = int(target_niter)
    else:
        x0 = built.pv.x0
        completed = 0
        chain = None
        logpost = None

    start = time.time()
    remaining = max(0, niter - completed)
    current_x = x0
    final = None
    pbar = None
    if progress and niter > 0:
        try:
            from tqdm.auto import tqdm
            pbar = tqdm(total=niter, initial=min(completed, niter), unit='iter', desc='PTABlox', dynamic_ncols=True)
        except Exception:
            pbar = None

    no_op_resume = False
    if remaining == 0 and chain is not None and logpost is not None:
        # Explicit no-op resume path: checkpoint has already reached target niter.
        no_op_resume = True
        final = built.sampler.initial_state(current_x)
    elif remaining == 0 and chain is None:
        final = built.sampler.initial_state(current_x)
        chain = final.x.reshape(1, -1)
        logpost = np.array([final.logpost], dtype=float)

    try:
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
            if pbar is not None:
                pbar.update(chunk)
                try:
                    pbar.set_postfix(logpost=float(logpost[-1]))
                except Exception:
                    pass
            remaining = max(0, niter - completed)
    finally:
        if pbar is not None:
            pbar.close()

    assert chain is not None and logpost is not None and final is not None
    output_names = list(built.metadata.get('display_names', built.pv.names))
    write_chain_npz(
        outdir / 'chain.npz',
        chain,
        logpost,
        output_names,
        raw_names=list(built.pv.names),
        config=config,
        metadata=built.metadata,
    )
    if write_csv:
        write_chain_csv(outdir / 'chain.csv', chain, logpost, output_names)

    final_lp = float(built.target.logprior(chain[-1]))
    final_ll = float(built.target.loglike(chain[-1])) if np.isfinite(final_lp) else float('-inf')
    final_ll_repeat = float(built.target.loglike(chain[-1])) if np.isfinite(final_lp) else float('-inf')
    acc = acceptance_by_move(built.sampler.stats)
    scales = proposal_scales(built.sampler)
    summary = summarize_chain(chain, logpost)
    burn = int(run_cfg.get('burn', max(0, chain.shape[0] // 5)))
    posterior = posterior_summary(chain, output_names, burn=burn)
    diagnostics = {
        'version_target': __import__('ptablox').__version__,
        'status': 'single-pulsar beta; diagnostics/plotting/harness stabilization release, not production 1.0',
        'outdir': str(outdir),
        'niter_requested': niter,
        'niter_requested_from_config': requested_config_niter,
        'resume_checkpoint': str(resume_checkpoint) if resume_checkpoint is not None else None,
        'extra_niter': int(extra_niter) if extra_niter is not None else None,
        'target_niter': int(target_niter) if target_niter is not None else None,
        'no_op_resume': bool(no_op_resume),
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
        'stage_counts_by_move': stage_counts_by_move(built.sampler.stats),
        'da_efficiency': da_efficiency_report(stage_counts(built.sampler.stats)),
        'proposal_scales_final': scales,
        'proposal_reports_final': proposal_reports(built.sampler),
        'tune_suggestions': tune_suggestions(acc, scales),
        'summary': summary,
        'metadata': built.metadata,
        'chain_file': str(outdir / 'chain.npz'),
        'csv_file': str(outdir / 'chain.csv') if write_csv else None,
        'checkpoint_latest': str(outdir / 'checkpoints' / 'checkpoint_latest.npz'),
        'tempo2_state_guard_final': (
            built.target.target.guard_report()
            if hasattr(getattr(built.target, 'target', None), 'guard_report')
            else {'enabled': False}
        ),
    }
    write_json(outdir / 'diagnostics.json', diagnostics)
    write_json(outdir / 'posterior_summary.json', {'burn': burn, 'posterior': posterior})
    readme = f"""PTABlox run directory\n\nStatus: {diagnostics['status']}\nCompleted iterations: {diagnostics['niter_completed']}\nFinite log posterior: {diagnostics['finite_logpost']}\nSynchronization check: {diagnostics['sync_ok']}\n\nPrimary files:\n- config.resolved.json\n- chain.npz\n- chain.csv\n- diagnostics.json\n- posterior_summary.json\n- checkpoints/checkpoint_latest.npz\n\nThis is a v0.7.0 beta workflow. Use diagnostics and baseline comparison before scientific interpretation.\n"""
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
