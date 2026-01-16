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
            'quad_step': 1e-3,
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
