from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

Array = np.ndarray


def _step_vector(
    timing_names: Sequence[str],
    step: float | Sequence[float] | Mapping[str, float],
) -> Array:
    if isinstance(step, Mapping):
        values = [float(step.get(str(name), step.get("default", 0.05))) for name in timing_names]
        out = np.asarray(values, dtype=float)
    else:
        out = np.broadcast_to(np.asarray(step, dtype=float), (len(timing_names),)).copy()
    if np.any(~np.isfinite(out)) or np.any(out <= 0.0):
        raise ValueError("All timing surrogate finite-difference steps must be finite and positive")
    return out


@dataclass(frozen=True)
class FrozenBlockQuadraticLogLike:
    """Fixed block-quadratic approximation to an exact log likelihood.

    The object is a deterministic, frozen approximate target. It may be used in
    stage one of delayed acceptance. It must not replace the exact stage-two
    likelihood.

    Automatic mode retains all within-block cross derivatives, regardless of
    block size. ``max_full_block_size`` is retained for configuration/report
    compatibility only; it no longer silently selects a diagonal screen.
    Explicit ``hessian="diagonal"`` and ``hessian="none"`` remain available.
    """

    x_ref: Array
    timing_idx: Array
    timing_names: tuple[str, ...]
    f0: float
    grad: Array
    local_blocks: dict[str, Array]
    hessians: dict[str, Array]
    step: Array
    hessian_mode: str
    block_hessian_modes: dict[str, str]
    max_full_block_size: int
    n_exact_calibration_calls: int

    @classmethod
    def from_exact(
        cls,
        loglike_exact: Callable[[Array], float],
        x_ref: Array,
        timing_idx: Sequence[int],
        timing_names: Sequence[str],
        blocks: Mapping[str, Sequence[int]],
        *,
        step: float | Sequence[float] | Mapping[str, float] = 0.05,
        hessian: str = "auto",
        max_full_block_size: int = 3,
        max_abs_element: float | None = 1.0e12,
    ) -> "FrozenBlockQuadraticLogLike":
        x_ref = np.asarray(x_ref, dtype=float).copy()
        timing_idx = np.asarray(timing_idx, dtype=int)
        timing_names = tuple(str(x) for x in timing_names)
        if timing_idx.ndim != 1 or timing_idx.size != len(timing_names):
            raise ValueError("timing_idx and timing_names must be one-dimensional and equal length")
        if len(set(timing_idx.tolist())) != timing_idx.size:
            raise ValueError("timing_idx contains duplicates")
        hessian = str(hessian).lower()
        if hessian not in {"auto", "full", "diagonal", "none"}:
            raise ValueError("hessian must be 'auto', 'full', 'diagonal', or 'none'")
        max_full_block_size = int(max_full_block_size)
        if max_full_block_size < 1:
            raise ValueError("max_full_block_size must be >= 1")
        steps = _step_vector(timing_names, step)
        global_to_local = {int(g): i for i, g in enumerate(timing_idx)}
        local_blocks: dict[str, Array] = {}
        seen: set[int] = set()
        for name, global_indices in blocks.items():
            local: list[int] = []
            for g in np.asarray(global_indices, dtype=int):
                gi = int(g)
                if gi not in global_to_local:
                    raise ValueError(f"Timing block {name!r} contains non-timing vector index {gi}")
                li = global_to_local[gi]
                if li in seen:
                    raise ValueError(f"Timing coordinate {timing_names[li]!r} appears in multiple blocks")
                seen.add(li)
                local.append(li)
            if local:
                local_blocks[str(name)] = np.asarray(local, dtype=int)
        if seen != set(range(timing_idx.size)):
            missing = [timing_names[i] for i in sorted(set(range(timing_idx.size)) - seen)]
            raise ValueError(f"Timing blocks do not cover all timing coordinates: {missing}")
        block_hessian_modes = {
            name: ("full" if hessian == "auto" else hessian)
            for name, local in local_blocks.items()
        }

        n_calls = 0

        def evaluate(x: Array) -> float:
            nonlocal n_calls
            value = float(loglike_exact(np.asarray(x, dtype=float)))
            n_calls += 1
            if not np.isfinite(value):
                raise ValueError(f"Exact log likelihood returned non-finite value during surrogate calibration: {value}")
            return value

        f0 = evaluate(x_ref)
        grad = np.empty(timing_idx.size, dtype=float)
        diag = np.zeros(timing_idx.size, dtype=float)
        for local_i, global_i in enumerate(timing_idx):
            h = steps[local_i]
            xp = x_ref.copy(); xp[int(global_i)] += h
            xm = x_ref.copy(); xm[int(global_i)] -= h
            fp = evaluate(xp)
            fm = evaluate(xm)
            grad[local_i] = (fp - fm) / (2.0 * h)
            if hessian != "none":
                diag[local_i] = (fp - 2.0 * f0 + fm) / (h * h)

        hessians: dict[str, Array] = {}
        for block_name, local in local_blocks.items():
            block_mode = block_hessian_modes[block_name]
            H = np.zeros((local.size, local.size), dtype=float)
            if block_mode != "none":
                for a, local_i in enumerate(local):
                    H[a, a] = diag[int(local_i)]
            if block_mode == "full":
                for a in range(local.size):
                    i = int(local[a]); gi = int(timing_idx[i]); hi = steps[i]
                    for b in range(a + 1, local.size):
                        j = int(local[b]); gj = int(timing_idx[j]); hj = steps[j]
                        xpp = x_ref.copy(); xpp[gi] += hi; xpp[gj] += hj
                        xpm = x_ref.copy(); xpm[gi] += hi; xpm[gj] -= hj
                        xmp = x_ref.copy(); xmp[gi] -= hi; xmp[gj] += hj
                        xmm = x_ref.copy(); xmm[gi] -= hi; xmm[gj] -= hj
                        hij = (evaluate(xpp) - evaluate(xpm) - evaluate(xmp) + evaluate(xmm)) / (4.0 * hi * hj)
                        H[a, b] = H[b, a] = hij
            if max_abs_element is not None:
                limit = abs(float(max_abs_element))
                H = np.clip(H, -limit, limit)
            hessians[block_name] = H

        return cls(
            x_ref=x_ref,
            timing_idx=timing_idx,
            timing_names=timing_names,
            f0=float(f0),
            grad=grad,
            local_blocks=local_blocks,
            hessians=hessians,
            step=steps,
            hessian_mode=hessian,
            block_hessian_modes=block_hessian_modes,
            max_full_block_size=max_full_block_size,
            n_exact_calibration_calls=int(n_calls),
        )

    def __call__(self, x: Array) -> float:
        x = np.asarray(x, dtype=float)
        if x.shape != self.x_ref.shape:
            raise ValueError(f"Expected vector shape {self.x_ref.shape}, got {x.shape}")
        d = x[self.timing_idx] - self.x_ref[self.timing_idx]
        value = self.f0 + float(np.dot(self.grad, d))
        for block_name, local in self.local_blocks.items():
            db = d[local]
            value += 0.5 * float(db @ self.hessians[block_name] @ db)
        return float(value)

    def report(self) -> dict[str, Any]:
        return {
            "kind": "frozen_block_quadratic",
            "exact_stage_two_required": True,
            "timing_names": list(self.timing_names),
            "timing_indices": self.timing_idx.tolist(),
            "blocks": {
                name: [self.timing_names[int(i)] for i in local]
                for name, local in self.local_blocks.items()
            },
            "hessian_mode": self.hessian_mode,
            "block_hessian_modes": dict(self.block_hessian_modes),
            "max_full_block_size": int(self.max_full_block_size),
            "max_full_block_size_applied": False,
            "automatic_hessian_policy": "full_within_each_block",
            "finite_difference_steps": {
                name: float(self.step[i]) for i, name in enumerate(self.timing_names)
            },
            "n_exact_calibration_calls": int(self.n_exact_calibration_calls),
            "f0": float(self.f0),
            "gradient": self.grad.tolist(),
            "hessians": {name: H.tolist() for name, H in self.hessians.items()},
            "warning": "surrogate is a stage-one screen only; exact Enterprise/TEMPO2 correction is mandatory",
        }
