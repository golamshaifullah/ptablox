from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Sequence
import re
import numpy as np

Array = np.ndarray

@dataclass(frozen=True)
class ParameterSpec:
    """One scalar coordinate in the flat sampler vector.

    `name` is the PTABlox scalar name.  For enterprise vector-valued parameters,
    `enterprise_name` stores the base enterprise parameter name and
    `element_index` stores which vector element this scalar represents.  For
    scalar enterprise parameters, `enterprise_name == name` and `element_index`
    is None.
    """
    name: str
    lower: float
    upper: float
    initial: float
    block: str = "default"
    enterprise_name: str | None = None
    element_index: int | None = None

    def __post_init__(self):
        if self.enterprise_name is None:
            object.__setattr__(self, "enterprise_name", self.name)

    def contains(self, value: float) -> bool:
        return bool(self.lower <= float(value) <= self.upper)

    def logprior(self, value: float) -> float:
        value = float(value)
        if not self.contains(value):
            return -np.inf
        return -float(np.log(self.upper - self.lower))


class ParameterVector:
    """Bidirectional mapping between named parameters and flat vectors.

    The flat vector is always scalar-valued.  `to_dict()` reconstructs the
    dictionary format expected by enterprise, including vector-valued parameters.
    """

    def __init__(self, specs: Sequence[ParameterSpec]):
        if not specs:
            raise ValueError("ParameterVector requires at least one parameter")
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValueError("Parameter names must be unique")
        self.specs = list(specs)
        self.names = names
        self.index = {name: i for i, name in enumerate(names)}

    def __len__(self) -> int:
        return len(self.specs)

    @property
    def x0(self) -> Array:
        return np.array([s.initial for s in self.specs], dtype=float)

    def to_dict(self, x: Array) -> dict[str, float | np.ndarray]:
        x = np.asarray(x, dtype=float)
        if x.size != len(self.specs):
            raise ValueError(f"Expected {len(self.specs)} parameters, got {x.size}")
        out: dict[str, float | np.ndarray] = {}
        grouped: dict[str, list[tuple[int, float]]] = {}
        for i, spec in enumerate(self.specs):
            ename = spec.enterprise_name or spec.name
            if spec.element_index is None:
                out[ename] = float(x[i])
            else:
                grouped.setdefault(ename, []).append((int(spec.element_index), float(x[i])))
        for ename, values in grouped.items():
            n = max(idx for idx, _ in values) + 1
            arr = np.empty(n, dtype=float)
            arr.fill(np.nan)
            for idx, value in values:
                arr[idx] = value
            if np.any(~np.isfinite(arr)):
                raise ValueError(f"Incomplete vector-valued enterprise parameter {ename!r}")
            out[ename] = arr
        return out

    def from_dict(self, values: dict[str, float | Sequence[float]], *, fill_initial: bool = True) -> Array:
        x = self.x0 if fill_initial else np.empty(len(self.specs), dtype=float)
        for name, value in values.items():
            if name in self.index:
                x[self.index[name]] = float(value)  # scalar PTABlox name
                continue
            # Enterprise vector-valued parameter name.
            matched = False
            arr = np.atleast_1d(np.asarray(value, dtype=float))
            for i, spec in enumerate(self.specs):
                if spec.enterprise_name == name and spec.element_index is not None:
                    x[i] = float(arr[int(spec.element_index)])
                    matched = True
            if not matched:
                raise KeyError(f"Unknown parameter {name!r}")
        return x

    def logprior(self, x: Array) -> float:
        x = np.asarray(x, dtype=float)
        if x.size != len(self.specs):
            return -np.inf
        total = 0.0
        for value, spec in zip(x, self.specs):
            lp = spec.logprior(float(value))
            if not np.isfinite(lp):
                return -np.inf
            total += lp
        return float(total)

    def block_indices(self, block: str) -> np.ndarray:
        idx = [i for i, spec in enumerate(self.specs) if spec.block == block]
        if not idx:
            raise KeyError(f"No parameters in block {block!r}")
        return np.asarray(idx, dtype=int)

    def blocks(self) -> dict[str, np.ndarray]:
        out: dict[str, list[int]] = {}
        for i, spec in enumerate(self.specs):
            out.setdefault(spec.block, []).append(i)
        return {k: np.asarray(v, dtype=int) for k, v in out.items()}


def tutorial_single_psr_parameter_vector(psrname: str = "J0030+0451") -> ParameterVector:
    """Five-parameter vector used in the uploaded single-pulsar tutorial."""
    return ParameterVector([
        ParameterSpec(f"{psrname}_efac", 0.1, 5.0, 1.0, block="white"),
        ParameterSpec(f"{psrname}_red_noise_log10_A", -18.0, -10.0, -15.0, block="red"),
        ParameterSpec(f"{psrname}_red_noise_gamma", 0.0, 7.0, 3.0, block="red"),
        ParameterSpec(f"{psrname}_dm_gp_log10_A", -18.0, -10.0, -14.0, block="dm"),
        ParameterSpec(f"{psrname}_dm_gp_gamma", 0.0, 7.0, 3.0, block="dm"),
    ])


_UNIFORM_RE = re.compile(r"Uniform\(pmin=([^,]+),\s*pmax=([^\)]+)\)")
_LINEAREXP_RE = re.compile(r"LinearExp\(pmin=([^,]+),\s*pmax=([^\)]+)\)")
_NORMAL_RE = re.compile(r"Normal\(mu=([^,]+),\s*sigma=([^\)]+)\)")


def _floatish(text: str) -> float:
    return float(text.strip())


def bounds_from_enterprise_parameter(param, *, normal_width: float = 5.0) -> tuple[float, float, float]:
    """Infer finite bounds and a deterministic initial value from an enterprise parameter."""
    typ = str(getattr(param, "_typename", ""))
    for regex in (_UNIFORM_RE, _LINEAREXP_RE):
        m = regex.search(typ)
        if m:
            lo = _floatish(m.group(1)); hi = _floatish(m.group(2))
            mid = 0.5 * (lo + hi)
            return lo, hi, mid
    m = _NORMAL_RE.search(typ)
    if m:
        mu = _floatish(m.group(1)); sig = abs(_floatish(m.group(2)))
        lo = mu - normal_width * sig
        hi = mu + normal_width * sig
        return lo, hi, mu
    try:
        mid = float(param.get_ppf(0.5))
        lo = float(param.get_ppf(1.0e-6))
        hi = float(param.get_ppf(1.0 - 1.0e-6))
        if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
            return lo, hi, mid
    except Exception:
        pass
    try:
        mid = float(np.atleast_1d(param.sample())[0])
    except Exception:
        mid = 0.0
    width = max(1.0, abs(mid) + 1.0)
    return mid - width, mid + width, mid


def _enterprise_param_size(par) -> int:
    size = getattr(par, "size", None)
    if size is None:
        size = getattr(par, "_size", None)
    if size is None:
        try:
            sample = par.sample()
            arr = np.asarray(sample)
            if arr.shape != ():
                return int(arr.size)
        except Exception:
            pass
        return 1
    return int(size)


def _vector_scalar_name(base_name: str, i: int) -> str:
    return f"{base_name}_{i}"



def _initial_aliases(name: str) -> list[str]:
    """Equivalent enterprise/noisefile names seen across enterprise helpers."""
    aliases = [name]
    if "_log10_t2equad" in name:
        aliases.append(name.replace("_log10_t2equad", "_log10_tnequad"))
    if "_log10_tnequad" in name:
        aliases.append(name.replace("_log10_tnequad", "_log10_t2equad"))
    if "_red_noise_" in name:
        aliases.append(name.replace("_red_noise_", "_rn_"))
    if "_rn_" in name:
        aliases.append(name.replace("_rn_", "_red_noise_"))
    # Preserve order and uniqueness.
    out = []
    for a in aliases:
        if a not in out:
            out.append(a)
    return out


def _get_initial(initial_params: dict, name: str, default):
    for key in _initial_aliases(name):
        if key in initial_params:
            return initial_params[key]
    return default

def parameter_vector_from_enterprise(
    pta,
    *,
    initial_params: dict[str, float | Sequence[float]] | None = None,
    block_classifier=None,
) -> ParameterVector:
    """Create a PTABlox ParameterVector from enterprise PTA parameters.

    Enterprise exposes vector-valued parameters, e.g. the nonlinear timing
    parameter block created by enterprise_extensions.timing.timing_block(), as
    one Parameter object.  PTABlox expands those into scalar coordinates named
    like enterprise's own `pta.param_names` entries: `<base>_0`, `<base>_1`, ...
    and reconstructs the original vector when calling enterprise.
    """
    if block_classifier is None:
        from ptablox.enterprise.components import classify_parameter_name
        block_classifier = classify_parameter_name
    initial_params = {} if initial_params is None else dict(initial_params)
    specs: list[ParameterSpec] = []
    for par in pta.params:
        base = str(par.name)
        lo, hi, mid = bounds_from_enterprise_parameter(par)
        size = _enterprise_param_size(par)
        if size <= 1:
            init = float(_get_initial(initial_params, base, mid))
            if not (lo <= init <= hi):
                init = min(max(init, lo), hi)
            specs.append(ParameterSpec(name=base, lower=lo, upper=hi, initial=init, block=str(block_classifier(base))))
            continue
        init_value = initial_params.get(base, None)
        init_arr = None if init_value is None else np.atleast_1d(np.asarray(init_value, dtype=float))
        for i in range(size):
            scalar_name = _vector_scalar_name(base, i)
            if _get_initial(initial_params, scalar_name, None) is not None:
                init = float(_get_initial(initial_params, scalar_name, mid))
            elif init_arr is not None and i < init_arr.size:
                init = float(init_arr[i])
            else:
                init = float(mid)
            if not (lo <= init <= hi):
                init = min(max(init, lo), hi)
            specs.append(ParameterSpec(
                name=scalar_name,
                lower=lo,
                upper=hi,
                initial=init,
                block=str(block_classifier(scalar_name)),
                enterprise_name=base,
                element_index=i,
            ))
    return ParameterVector(specs)
