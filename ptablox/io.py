from __future__ import annotations
from pathlib import Path
from typing import Any
import csv
import json
import numpy as np


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def write_chain_npz(
    path: str | Path,
    chain: np.ndarray,
    logpost: np.ndarray,
    names: list[str],
    *,
    raw_names: list[str] | None = None,
    **metadata: Any,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'chain': chain,
        'logpost': logpost,
        'names': np.array(names, dtype=object),
        'metadata': np.array(json.dumps(metadata, default=str), dtype=object),
    }
    if raw_names is not None:
        payload['raw_names'] = np.array(raw_names, dtype=object)
    np.savez(path, **payload)


def write_chain_csv(path: str | Path, chain: np.ndarray, logpost: np.ndarray, names: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['iter', 'logpost', *names])
        for i, row in enumerate(chain):
            w.writerow([i, float(logpost[i]), *[float(v) for v in row]])


def load_chain_npz(path: str | Path) -> dict[str, Any]:
    d = np.load(path, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    if 'metadata' in out:
        try:
            out['metadata_json'] = json.loads(str(out['metadata'].item()))
        except Exception:
            out['metadata_json'] = {}
    return out
