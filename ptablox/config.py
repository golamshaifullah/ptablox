from __future__ import annotations

from pathlib import Path
from typing import Any
import ast
import json


def _strip_comment(line: str) -> str:
    in_quote = False
    quote = ''
    out = []
    for ch in line:
        if ch in ('"', "'"):
            if not in_quote:
                in_quote = True
                quote = ch
            elif quote == ch:
                in_quote = False
        if ch == '#' and not in_quote:
            break
        out.append(ch)
    return ''.join(out).rstrip()


def _parse_scalar(text: str) -> Any:
    text = text.strip()
    if text == '':
        return ''
    low = text.lower()
    if low in {'true', 'yes', 'on'}:
        return True
    if low in {'false', 'no', 'off'}:
        return False
    if low in {'null', 'none', '~'}:
        return None
    try:
        return ast.literal_eval(text)
    except Exception:
        pass
    # numeric fallback for YAML-ish values such as 1e-3
    try:
        if any(c in text for c in '.eE'):
            return float(text)
        return int(text)
    except Exception:
        return text


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Very small YAML subset parser for PTABlox configs.

    Supports nested dictionaries by indentation, `key: value`, and inline
    Python/JSON-like lists/dicts. This is intentionally conservative so the
    package does not need PyYAML for simple run configs.
    """
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(' '))
        stripped = line.strip()
        if ':' not in stripped:
            raise ValueError(f"Unsupported config line without ':' -> {raw!r}")
        key, val = stripped.split(':', 1)
        key = key.strip()
        val = val.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if val == '':
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(val)
    return root



def normalize_config(data: dict[str, Any], *, base_path: str | Path | None = None) -> dict[str, Any]:
    """Normalize compact/user configs into the canonical PTABlox config schema.

    Accepted compact shape::

        {
          "pulsar": {"name": "J0030+0451", "parfile": "...", "timfile": "...", "noise_json": "..."},
          "frequency_bins": {"red": 10, "dm": null, "chrom": null},
          "scales": {"timing": 0.002, "white": 0.02, "red": 0.2},
          "run": {"niter": 1000, "outdir": "..."}
        }

    Canonical configs pass through with light defaults.
    """
    if not isinstance(data, dict):
        raise ValueError("Config root must be a mapping")
    # Already canonical enough.
    if any(k in data for k in ("data", "model", "sampler")):
        data.setdefault('run', {})
        data.setdefault('data', {})
        data.setdefault('model', {})
        data.setdefault('sampler', {})
        return data

    pulsar_block = data.get('pulsar')
    if not isinstance(pulsar_block, dict):
        data.setdefault('run', {})
        data.setdefault('data', {})
        data.setdefault('model', {})
        data.setdefault('sampler', {})
        return data

    par = pulsar_block.get('par') or pulsar_block.get('parfile')
    tim = pulsar_block.get('tim') or pulsar_block.get('timfile')
    noise = pulsar_block.get('noise_json') or pulsar_block.get('noise')
    name = pulsar_block.get('name') or pulsar_block.get('pulsar')
    if not name:
        # Infer from par/tim parent/name if possible; users should still prefer --pulsar/make-config.
        src = str(par or tim or 'single_pulsar')
        name = Path(src).stem.split('_')[0]
    freq = data.get('frequency_bins', {}) or {}
    red = data.get('red', freq.get('red'))
    dm = data.get('dm', freq.get('dm'))
    chrom = data.get('chrom', freq.get('chrom'))
    run = data.get('run', {}) or {}
    timing_params = data.get('timing_params') or data.get('timing') or ['F0', 'F1']
    if isinstance(timing_params, str):
        timing_params = timing_params.replace(',', ' ').split()
    cfg = make_single_pulsar_config(
        pulsar=str(name),
        par=str(par),
        tim=str(tim),
        noise_json=str(noise),
        freqbins_json=pulsar_block.get('freqbins_json') or data.get('freqbins_json'),
        red_nfreq=red,
        dm_nfreq=dm,
        chrom_nfreq=chrom,
        outdir=run.get('outdir'),
        timing_params=list(timing_params),
        niter=int(run.get('niter', data.get('niter', 10000))),
        burn=int(run.get('burn', data.get('burn', 2000))),
        checkpoint_interval=int(run.get('checkpoint_interval', data.get('checkpoint_interval', 500))),
        seed=int(run.get('seed', data.get('seed', 314159))),
    )
    # Overlay compact scales.
    scales = data.get('scales', {}) or {}
    if isinstance(scales, dict):
        cfg['sampler']['scales'].update(scales)
        if 'timing' in scales:
            cfg['sampler']['timing_scale'] = scales['timing']
    # Overlay explicit sampler/run blocks last.
    if isinstance(data.get('sampler'), dict):
        cfg['sampler'].update(data['sampler'])
        if isinstance(data['sampler'].get('scales'), dict):
            cfg['sampler'].setdefault('scales', {}).update(data['sampler']['scales'])
    if isinstance(run, dict):
        cfg['run'].update(run)
    return cfg

def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() == '.json':
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore
            data = yaml.safe_load(text)
        except Exception:
            data = _parse_simple_yaml(text)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    data = normalize_config(data, base_path=path.parent)
    data.setdefault('run', {})
    data.setdefault('data', {})
    data.setdefault('model', {})
    data.setdefault('sampler', {})
    return data


def write_config(config: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(config, indent=2, default=str))


def default_j0030_config() -> dict[str, Any]:
    return {
        'run': {
            'name': 'j0030_full_components_beta',
            'outdir': '/mnt/data/ptablox_runs/j0030_full_components_beta',
            'seed': 314159,
            'niter': 200,
            'checkpoint_interval': 50,
            'write_csv': True,
        },
        'data': {
            'par': '/mnt/data/j0030/J0030+0451/J0030+0451.par',
            'tim': '/mnt/data/j0030/J0030+0451/J0030+0451_all.tim',
            'maxobs': 5000,
        },
        'model': {
            'kind': 'full_timing_components',
            'timing_params': ['F0', 'F1'],
            'nfreq': 5,
            'include_ecorr': False,
            'include_solar_wind_gp': False,
            'include_expdip': True,
            'expdip_tmin': 54000.0,
            'expdip_tmax': 55000.0,
        },
        'sampler': {
            'timing_scale': 5e-4,
            'quad_step': 0.05,
            'timing_da': {
                'enabled': True,
                'blocks': 'auto',
                'hessian': 'auto',
                'max_full_block_size': 3,
                'max_block_size': 4,
                'fd_step': 0.05,
                'exact_stage_two_required': True,
            },
            'timing_scales': {
                'spin': 0.08,
                'astrometry': 0.08,
                'dispersion': 0.08,
                'binary': 0.05,
                'glitch': 0.03,
                'jump': 0.03,
                'other': 0.05,
            },
            'scales': {
                'white': 0.02,
                'ecorr': 0.02,
                'red': 0.05,
                'dm': 0.05,
                'scattering': 0.05,
                'solar_wind': 0.05,
                'expdip': 0.02,
                'glitch': 5e-4,
                'other': 0.02,
            },
            'adapt': {
                'enabled': True,
                'warmup': 100,
                'target_acceptance': 0.30,
                'window': 25,
                'min_scale': 1e-6,
                'max_scale': 1.0,
            },
        },
    }


def write_default_j0030_config(path: str | Path) -> None:
    write_config(default_j0030_config(), path)


def _none_or_int_config(value):
    if value is None:
        return None
    if isinstance(value, str) and value.lower() in {'none', 'null', 'off', 'false', ''}:
        return None
    return int(value)


def _read_freqbins(freqbins_json: str | Path | None, pulsar: str) -> dict[str, Any]:
    """Read a DR2-style frequency-bin JSON for one pulsar.

    Supported formats:

    1. Combined file:
       {"red_dict": {"J0030+0451": 10}, "dm_dict": {...}, "chrom_dict": {...}}

    2. Flat one-pulsar file:
       {"red": 10, "dm": null, "chrom": null}
    """
    if not freqbins_json:
        return {'red': None, 'dm': None, 'chrom': None}
    data = json.loads(Path(freqbins_json).read_text())
    if 'red_dict' in data or 'dm_dict' in data or 'chrom_dict' in data:
        return {
            'red': data.get('red_dict', {}).get(pulsar),
            'dm': data.get('dm_dict', {}).get(pulsar),
            'chrom': data.get('chrom_dict', {}).get(pulsar),
        }
    return {
        'red': data.get('red'),
        'dm': data.get('dm'),
        'chrom': data.get('chrom'),
    }


def make_single_pulsar_config(
    *,
    pulsar: str,
    par: str,
    tim: str,
    noise_json: str,
    freqbins_json: str | None = None,
    red_nfreq: Any = None,
    dm_nfreq: Any = None,
    chrom_nfreq: Any = None,
    outdir: str | None = None,
    timing_params: list[str] | str | None = None,
    niter: int = 10000,
    burn: int = 2000,
    checkpoint_interval: int = 500,
    seed: int = 314159,
) -> dict[str, Any]:
    """Create a generic single-pulsar PTABlox config from DR2-style inputs.

    This is intentionally not J0030-specific. Frequency-bin counts come from
    either explicit red/dm/chrom values or from a DR2 combined freqbins JSON.
    """
    freq = _read_freqbins(freqbins_json, pulsar) if freqbins_json else {'red': red_nfreq, 'dm': dm_nfreq, 'chrom': chrom_nfreq}
    if red_nfreq is not None:
        freq['red'] = red_nfreq
    if dm_nfreq is not None:
        freq['dm'] = dm_nfreq
    if chrom_nfreq is not None:
        freq['chrom'] = chrom_nfreq
    red = _none_or_int_config(freq.get('red'))
    dm = _none_or_int_config(freq.get('dm'))
    chrom = _none_or_int_config(freq.get('chrom'))
    timing_params = ['F0', 'F1'] if timing_params is None else timing_params
    if outdir is None:
        safe = pulsar.replace('+', 'p').replace('-', 'm')
        outdir = f'./ptablox_runs/{safe}_single_pulsar'
    return {
        'run': {
            'name': f'{pulsar}_single_pulsar',
            'outdir': outdir,
            'seed': int(seed),
            'niter': int(niter),
            'burn': int(burn),
            'checkpoint_interval': int(checkpoint_interval),
            'write_csv': True,
        },
        'data': {
            'pulsar': pulsar,
            'par': par,
            'tim': tim,
            'noise_json': noise_json,
            'freqbins_json': freqbins_json,
            'maxobs': 5000,
        },
        'model': {
            'kind': 'dr2_single_pulsar',
            'label': f'{pulsar}_dr2_single_pulsar',
            'pulsar': pulsar,
            'components': {
                'nonlinear_timing': {
                    'enabled': True,
                    'params': timing_params,
                },
                'linear_timing': {
                    'enabled': False,
                },
                'white': {
                    'enabled': True,
                    'vary': True,
                    'efac': True,
                    'tnequad': True,
                    'ecorr': False,
                    'select': 'backend',
                },
                'red': {
                    'enabled': red is not None,
                    'nfreq': red,
                    'psd': 'powerlaw',
                    'prior': 'log-uniform',
                },
                'dm': {
                    'enabled': dm is not None,
                    'nfreq': dm,
                },
                'scattering': {
                    'enabled': chrom is not None,
                    'nfreq': chrom,
                    'idx': 4,
                    'name': 'scattering',
                },
                'solar_wind': {
                    'enabled': False,
                },
                'expdip': {
                    'enabled': False,
                },
            },
            'frequency_bins': {
                'red': red,
                'dm': dm,
                'chrom': chrom,
            },
        },
        'sampler': {
            'timing_scale': 5e-4,
            'quad_step': 0.05,
            'timing_da': {
                'enabled': True,
                'blocks': 'auto',
                'hessian': 'auto',
                'max_full_block_size': 3,
                'max_block_size': 4,
                'fd_step': 0.05,
                'exact_stage_two_required': True,
            },
            'timing_scales': {
                'spin': 0.08,
                'astrometry': 0.08,
                'dispersion': 0.08,
                'binary': 0.05,
                'glitch': 0.03,
                'jump': 0.03,
                'other': 0.05,
            },
            'scales': {
                'timing': 5e-4,
                'white': 0.02,
                'ecorr': 0.02,
                'red': 0.05,
                'dm': 0.05,
                'scattering': 0.05,
                'solar_wind': 0.05,
                'expdip': 0.02,
                'glitch': 5e-4,
                'other': 0.02,
            },
            'adapt': {
                'enabled': True,
                'warmup': min(2000, max(0, int(niter) // 5)),
                'target_acceptance': 0.30,
                'window': 250,
                'min_scale': 1e-6,
                'max_scale': 2.0,
            },
            'timing_manifold': {
                'enabled': True,
                'auto_eps': True,
                'auto_trust_region': True,
                'max_local_loglike_error': 1.0,
                'trust_steps': [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2],
                'note': 'Calibration metadata only in v0.9.4; use ptablox tune for sampler scale updates.',
            },
        },
    }
