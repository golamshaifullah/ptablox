from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Sequence

import numpy as np


_MODE_ALIASES = {
    "all": "all_fit",
    "all-fit": "all_fit",
    "all_fit": "all_fit",
    "fit": "all_fit",
    "all-set": "all_set",
    "all_set": "all_set",
    "set": "all_set",
    "all-with-error": "all_with_error",
    "all_with_error": "all_with_error",
    "with-error": "all_with_error",
}


@dataclass(frozen=True)
class TimingSelection:
    requested: Any
    mode: str
    selected: tuple[str, ...]
    skipped_zero_error: tuple[str, ...]
    skipped_nonfinite_error: tuple[str, ...]
    unavailable: tuple[str, ...]

    def report(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "mode": self.mode,
            "selected": list(self.selected),
            "n_selected": len(self.selected),
            "skipped_zero_error": list(self.skipped_zero_error),
            "skipped_nonfinite_error": list(self.skipped_nonfinite_error),
            "unavailable": list(self.unavailable),
            "selection_rule": (
                "TEMPO2 parameters exposed through libstempo.pars(); automatic modes "
                "require finite non-zero par-file errors because enterprise_extensions "
                "uses dimensionless sigma-scaled coordinates"
            ),
        }


def _names(t2pulsar: Any, which: str | None = None) -> list[str]:
    try:
        values = t2pulsar.pars() if which is None else t2pulsar.pars(which=which)
    except TypeError:
        values = t2pulsar.pars()
    return [str(v) for v in values]


def _error(t2pulsar: Any, name: str) -> float:
    return float(t2pulsar[str(name)].err)


def _requested_mode(requested: str | Sequence[str] | None) -> tuple[str | None, list[str] | None]:
    if requested is None:
        return "all_fit", None
    if isinstance(requested, str):
        key = requested.strip().lower().replace(" ", "_")
        if key in _MODE_ALIASES:
            return _MODE_ALIASES[key], None
        values = [x for x in requested.replace(",", " ").split() if x]
        return None, values
    values = [str(x) for x in requested]
    if len(values) == 1:
        key = values[0].strip().lower().replace(" ", "_")
        if key in _MODE_ALIASES:
            return _MODE_ALIASES[key], None
    return None, values


def resolve_timing_parameters(
    t2pulsar: Any,
    requested: str | Sequence[str] | None,
    *,
    strict_explicit: bool = True,
) -> TimingSelection:
    """Resolve explicit or automatic nonlinear TEMPO2 timing parameters.

    Automatic modes select only parameters with finite non-zero par-file errors,
    because ``enterprise_extensions.timing.tm_delay`` maps sampled coordinates as
    ``value + z * error``. A zero error would make the coordinate inert.
    """
    mode, explicit = _requested_mode(requested)
    available = _names(t2pulsar)
    available_set = set(available)

    if mode == "all_fit":
        candidates = _names(t2pulsar, "fit")
    elif mode == "all_set":
        candidates = _names(t2pulsar, "set")
    elif mode == "all_with_error":
        candidates = available
    else:
        mode = "explicit"
        candidates = [] if explicit is None else explicit

    selected: list[str] = []
    zero: list[str] = []
    nonfinite: list[str] = []
    unavailable: list[str] = []
    for name in candidates:
        if name not in available_set:
            unavailable.append(name)
            continue
        err = _error(t2pulsar, name)
        if not np.isfinite(err):
            nonfinite.append(name)
            continue
        if err == 0.0:
            zero.append(name)
            continue
        if name not in selected:
            selected.append(name)

    if strict_explicit and mode == "explicit" and (unavailable or zero or nonfinite):
        parts = []
        if unavailable:
            parts.append(f"unavailable={unavailable}")
        if zero:
            parts.append(f"zero_error={zero}")
        if nonfinite:
            parts.append(f"nonfinite_error={nonfinite}")
        raise ValueError("Invalid explicit nonlinear timing parameters: " + ", ".join(parts))
    if not selected:
        raise ValueError(
            f"No usable nonlinear timing parameters resolved from {requested!r}; "
            "parameters must be exposed by libstempo.pars() with finite non-zero errors"
        )
    return TimingSelection(
        requested=requested,
        mode=mode,
        selected=tuple(selected),
        skipped_zero_error=tuple(zero),
        skipped_nonfinite_error=tuple(nonfinite),
        unavailable=tuple(unavailable),
    )


_SPIN_RE = re.compile(r"^F\d+$", re.IGNORECASE)
_DM_RE = re.compile(r"^(DM($|\d+)|DMX_|DMOFF|CM\d*)", re.IGNORECASE)
_GLITCH_RE = re.compile(r"^(GL|GLEP|GLF|GLPH|GLTD|GLF0D|GLF0D2)", re.IGNORECASE)
_JUMP_RE = re.compile(r"^(JUMP|FDJUMP)", re.IGNORECASE)

_ASTROMETRY = {
    "RAJ", "DECJ", "ELONG", "ELAT", "PMRA", "PMDEC", "PMELONG", "PMELAT",
    "PX", "POSEPOCH",
}
_BINARY_PREFIXES = (
    "PB", "FB", "A1", "A1DOT", "XDOT", "ECC", "EDOT", "EPS1", "EPS2",
    "EPS1DOT", "EPS2DOT", "T0", "TASC", "OM", "OMDOT", "PBDOT", "XPBDOT",
    "GAMMA", "M2", "MTOT", "SINI", "KIN", "KOM", "H3", "H4", "STIG",
    "SHAPMAX", "DR", "DTHETA", "A0", "B0", "BP", "BPP", "AFAC",
)


def timing_physics_block(name: str) -> str:
    upper = str(name).upper()
    if _SPIN_RE.match(upper) or upper == "PEPOCH":
        return "spin"
    if upper in _ASTROMETRY:
        return "astrometry"
    if _DM_RE.match(upper) or upper == "DMEPOCH":
        return "dispersion"
    if _GLITCH_RE.match(upper):
        return "glitch"
    if _JUMP_RE.match(upper):
        return "jump"
    if upper.startswith(_BINARY_PREFIXES):
        return "binary"
    return "other"


def automatic_timing_blocks(names: Iterable[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        out.setdefault(timing_physics_block(str(name)), []).append(i)
    return out


def resolve_timing_blocks(
    timing_names: Sequence[str],
    timing_indices: Sequence[int],
    specification: str | dict[str, Sequence[str]] | None = "auto",
) -> dict[str, np.ndarray]:
    """Map physical timing groups to flat PTABlox vector indices."""
    timing_names = [str(x) for x in timing_names]
    timing_indices = np.asarray(timing_indices, dtype=int)
    if timing_indices.size != len(timing_names):
        raise ValueError(
            f"timing parameter/index mismatch: {len(timing_names)} names, "
            f"{timing_indices.size} vector indices"
        )
    if specification is None or specification == "auto":
        local = automatic_timing_blocks(timing_names)
        return {k: timing_indices[np.asarray(v, dtype=int)] for k, v in local.items()}
    if specification in {"single", "all"}:
        return {"all": timing_indices.copy()}
    if not isinstance(specification, dict):
        raise ValueError("sampler.timing_da.blocks must be 'auto', 'single', or a mapping")

    name_to_position = {name: i for i, name in enumerate(timing_names)}
    used: set[str] = set()
    out: dict[str, np.ndarray] = {}
    for block, members in specification.items():
        positions: list[int] = []
        for member in members:
            member = str(member)
            if member not in name_to_position:
                raise ValueError(f"Unknown timing parameter {member!r} in block {block!r}")
            if member in used:
                raise ValueError(f"Timing parameter {member!r} appears in more than one block")
            used.add(member)
            positions.append(name_to_position[member])
        if positions:
            out[str(block)] = timing_indices[np.asarray(positions, dtype=int)]
    missing = [name for name in timing_names if name not in used]
    if missing:
        raise ValueError(f"Timing block specification omitted parameters: {missing}")
    return out
