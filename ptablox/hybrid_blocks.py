from __future__ import annotations
from collections import defaultdict
from typing import Any
import re
import numpy as np

_WHITE_TOKENS = ("_log10_tnequad", "_log10_t2equad", "_log10_equad", "_tnequad", "_t2equad", "_equad", "_efac")
_ECORR_TOKENS = ("_log10_ecorr", "_ecorr")


def _prefix_before(name: str, tokens: tuple[str, ...]) -> str | None:
    low = name.lower()
    positions = [(low.find(tok), tok) for tok in tokens if tok in low]
    if not positions: return None
    pos, _ = min(positions)
    return name[:pos]


def _family(name: str) -> str:
    low = name.lower()
    if any(t in low for t in _WHITE_TOKENS): return "white"
    if "ecorr" in low: return "ecorr"
    if "red_noise" in low or "_rn_" in low: return "red"
    if "dm_gp" in low or "dm_noise" in low: return "dm_gp"
    if "chrom" in low: return "chromatic"
    if "solar_wind" in low or "n_earth" in low: return "solar_wind"
    if "expdip" in low: return "expdip"
    if "glitch" in low: return "glitch"
    return "other"


def build_hybrid_blocks(names: list[str], pv_blocks: dict[str, np.ndarray], timing_names: list[str], timing_blocks: dict[str, np.ndarray], cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], set[str], dict[str, float]]:
    """Construct overlapping atomic and structural bridge blocks.

    Uses actual sampled names. Selection-mask metadata can replace the prefix
    heuristic later without changing the scheduler API.
    """
    blocks: dict[str, np.ndarray] = {}
    delayed: set[str] = set()
    weights: dict[str, float] = {}

    # Timing atomic groups.
    for label, idx in timing_blocks.items():
        key = f"timing:{label}"
        blocks[key] = np.asarray(idx, dtype=int)
        delayed.add(key)
        weights[key] = float((cfg.get("weights", {}) or {}).get(key, 1.0))

    # Diagonal white pairs by parameter selection prefix.
    white_groups: dict[str, list[int]] = defaultdict(list)
    ecorr_groups: dict[str, list[int]] = defaultdict(list)
    family_groups: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(names):
        prefix = _prefix_before(name, _WHITE_TOKENS)
        if prefix is not None:
            white_groups[prefix].append(i); continue
        eprefix = _prefix_before(name, _ECORR_TOKENS)
        if eprefix is not None:
            ecorr_groups[eprefix].append(i); continue
        fam = _family(name)
        if fam not in {"white", "ecorr", "other"}:
            family_groups[fam].append(i)

    for label, idx in sorted(white_groups.items()):
        key = f"white:{label}"
        blocks[key] = np.asarray(idx, dtype=int)
        weights[key] = float((cfg.get("weights", {}) or {}).get(key, 1.0))
    for label, idx in sorted(ecorr_groups.items()):
        key = f"ecorr:{label}"
        blocks[key] = np.asarray(idx, dtype=int)
        weights[key] = float((cfg.get("weights", {}) or {}).get(key, 0.8))

    # GP/process hyperparameter atomic blocks.
    for fam, idx in sorted(family_groups.items()):
        if idx:
            key = f"process:{fam}"
            blocks[key] = np.asarray(idx, dtype=int)
            weights[key] = float((cfg.get("weights", {}) or {}).get(key, 1.0 if fam != "red" else 0.7))

    # ECORR-aware bridges by prefix overlap; exact MH.
    if bool(cfg.get("ecorr_bridges", True)):
        for eprefix, eidx in ecorr_groups.items():
            matches = [(wprefix, widx) for wprefix, widx in white_groups.items() if wprefix.startswith(eprefix) or eprefix.startswith(wprefix)]
            for wprefix, widx in matches:
                key = f"bridge:white_ecorr:{wprefix}|{eprefix}"
                blocks[key] = np.asarray(sorted(set(widx + eidx)), dtype=int)
                weights[key] = float((cfg.get("weights", {}) or {}).get(key, 0.35))

    # Structural timing/noise bridges.
    red_idx = family_groups.get("red", [])
    spin_idx = None
    dispersion_idx = None
    for label, idx in timing_blocks.items():
        root = label.split("_", 1)[0]
        if root == "spin" and spin_idx is None:
            spin_idx = list(map(int, idx))
        elif root == "dispersion" and dispersion_idx is None:
            dispersion_idx = list(map(int, idx))
    if bool(cfg.get("spin_red_bridge", True)) and spin_idx and red_idx:
        key = "bridge:spin_red"
        blocks[key] = np.asarray(spin_idx + list(red_idx), dtype=int)
        weights[key] = float((cfg.get("weights", {}) or {}).get(key, 0.25))
    if bool(cfg.get("spin_dispersion_bridge", False)) and spin_idx and dispersion_idx:
        key = "bridge:spin_dispersion"
        blocks[key] = np.asarray(spin_idx + dispersion_idx, dtype=int)
        weights[key] = float((cfg.get("weights", {}) or {}).get(key, 0.5))

    # Timing blocks can be forced to exact MH when a frozen delayed-acceptance
    # surrogate appears to inhibit global exploration. Accept either the short
    # physical family name (e.g. ``dispersion``) or the full block key.
    exact_timing = {str(x) for x in (cfg.get("exact_timing_blocks", []) or [])}
    for key in list(delayed):
        short = key.split(":", 1)[1] if ":" in key else key
        root = short.split("_", 1)[0]
        if key in exact_timing or short in exact_timing or root in exact_timing:
            delayed.remove(key)

    # Ensure any uncategorized non-timing parameters remain reachable.
    covered = set(int(i) for idx in blocks.values() for i in idx)
    timing_all = set(int(i) for i in pv_blocks.get("timing", []))
    for block_name, idx in pv_blocks.items():
        if block_name == "timing": continue
        missing = [int(i) for i in idx if int(i) not in covered]
        if missing:
            key = f"fallback:{block_name}"
            blocks[key] = np.asarray(missing, dtype=int)
            weights[key] = float((cfg.get("weights", {}) or {}).get(key, 0.5))
    return blocks, delayed, weights
