from __future__ import annotations

import re
from typing import Iterable

_TM_RE = re.compile(r"^(?P<prefix>.*)_timing model_tmparams_(?P<index>\d+)$")


def parameter_output_names(
    raw_names: Iterable[str],
    timing_params: Iterable[str] | None = None,
    timing_indices: Iterable[int] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Return stable user-facing parameter names and a raw-to-display map.

    Enterprise exposes nonlinear timing coordinates as ``tmparams_i``.  PTABlox
    knows the corresponding TEMPO2 ordering, so completed chain products should
    use physical labels such as ``J0030+0451_F0`` and retain the original
    Enterprise names separately for reproducibility.
    """
    raw = [str(x) for x in raw_names]
    out = list(raw)
    mapping: dict[str, str] = {}
    # Do not use ``values or []`` here: NumPy arrays deliberately reject
    # scalar truth-value testing when they contain more than one element.
    # Model builders normally supply timing indices as ndarray objects.
    params = [] if timing_params is None else [str(x) for x in timing_params]
    indices = [] if timing_indices is None else [int(x) for x in timing_indices]
    if len(params) != len(indices):
        raise ValueError(
            f"timing label mismatch: {len(params)} labels for {len(indices)} indices"
        )
    for idx, physical in zip(indices, params):
        if idx < 0 or idx >= len(raw):
            raise IndexError(f"timing parameter index out of range: {idx}")
        current = raw[idx]
        match = _TM_RE.match(current)
        prefix = match.group('prefix') if match else ''
        display = f"{prefix}_{physical}" if prefix else physical
        if display in out and display != current:
            display = f"{prefix}_timing_{physical}" if prefix else f"timing_{physical}"
        out[idx] = display
        mapping[current] = display
    if len(set(out)) != len(out):
        raise ValueError("parameter output labels are not unique")
    return out, mapping
