from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Any
import numpy as np

Array = np.ndarray


def _regularize_cov(cov: Array, dim: int, ridge: float = 1e-8, shrink: float = 0.15) -> Array:
    cov = np.asarray(cov, dtype=float)
    if cov.ndim == 0:
        cov = np.asarray([[float(cov)]])
    if cov.shape != (dim, dim) or not np.all(np.isfinite(cov)):
        return np.eye(dim)
    diag = np.diag(np.maximum(np.diag(cov), ridge))
    out = (1.0 - shrink) * cov + shrink * diag + ridge * np.eye(dim)
    vals, vecs = np.linalg.eigh(out)
    vals = np.maximum(vals, ridge)
    return vecs @ np.diag(vals) @ vecs.T


@dataclass
class HybridBlockProposal:
    """Symmetric proposal mixture for one block.

    The initial ``scale`` is an absolute fallback step while the covariance is
    unknown. Once a recent-state empirical covariance is available, adaptive
    and SCAM kernels switch to dimensionless covariance multipliers. This avoids
    multiplying an empirical posterior covariance by the very small absolute
    initialization scale, which previously double-shrank learned proposals.

    Adaptation is warm-up only. Adaptive and SCAM multipliers are tuned
    separately; the fixed Gaussian remains a non-adaptive local fallback.
    """
    idx: Array
    name: str
    scale: float = 0.1
    init_cov: Array | None = None
    weights: dict[str, float] = field(default_factory=lambda: {
        "adaptive": 0.45, "scam": 0.25, "fixed": 0.15, "wide": 0.0, "de": 0.15,
    })
    warmup: int = 0
    target_acceptance: float = 0.35
    adapt_interval: int = 100
    window: int = 1000
    min_scale: float = 1e-6
    max_scale: float = 10.0
    ridge: float = 1e-8
    shrink: float = 0.15
    de_gamma: float | None = None
    fixed_scale: float | None = None
    scam_scale: float | None = None
    wide_scale: float = 5.0

    symmetric: bool = True

    def __post_init__(self):
        self.idx = np.asarray(self.idx, dtype=int)
        if self.idx.size == 0:
            raise ValueError("HybridBlockProposal requires at least one index")
        self.scale = float(self.scale)
        self._initial_scale = float(self.scale)
        self.fixed_scale = float(
            max(self.min_scale, 0.5 * self._initial_scale)
            if self.fixed_scale is None else self.fixed_scale
        )
        self.scam_scale = float(self.scale if self.scam_scale is None else self.scam_scale)
        self.wide_scale = float(self.wide_scale)
        if not np.isfinite(self.wide_scale) or self.wide_scale <= 0:
            raise ValueError("wide_scale must be finite and positive")
        self.cov = _regularize_cov(
            np.eye(self.idx.size) if self.init_cov is None else self.init_cov,
            self.idx.size, self.ridge, self.shrink,
        )
        self.cov_ready = self.init_cov is not None

        keys = ("adaptive", "scam", "fixed", "wide", "de")
        vals = np.asarray([float(self.weights.get(k, 0.0)) for k in keys])
        if np.any(vals < 0) or vals.sum() <= 0:
            raise ValueError("proposal mixture weights must be non-negative and non-zero")
        self._kernel_names = keys
        self._kernel_probs = vals / vals.sum()

        self._states = deque(maxlen=max(20, int(self.window)))
        self._history = deque(maxlen=max(100, int(self.window) * 2))
        recent_len = max(20, int(self.adapt_interval) * 2)
        self._recent_accept = {
            key: deque(maxlen=recent_len) for key in self._kernel_names
        }
        self._adapt_updates = {"adaptive": 0, "scam": 0}
        self.n_proposed = 0
        self.n_accepted = 0
        self.last_kernel = "adaptive"
        self.frozen = self.warmup <= 0

    def set_iteration(self, iteration: int) -> None:
        self.iteration = int(iteration)
        if self.warmup > 0 and self.iteration > self.warmup:
            self.frozen = True

    def _gaussian(self, rng: np.random.Generator, cov: Array, scale: float) -> Array:
        return rng.multivariate_normal(np.zeros(self.idx.size), scale * scale * cov)

    def draw(self, x: Array, rng: np.random.Generator) -> Array:
        y = np.asarray(x, dtype=float).copy()
        kernel = str(rng.choice(self._kernel_names, p=self._kernel_probs))
        self.last_kernel = kernel
        if kernel == "scam":
            vals, vecs = np.linalg.eigh(self.cov)
            j = int(rng.integers(self.idx.size))
            step = vecs[:, j] * rng.normal(
                0.0,
                self.scam_scale * np.sqrt(max(vals[j], self.ridge)),
            )
        elif kernel == "fixed":
            step = self._gaussian(rng, np.eye(self.idx.size), self.fixed_scale)
        elif kernel == "wide":
            if self.cov_ready:
                step = self._gaussian(rng, self.cov, self.wide_scale)
            else:
                step = self._gaussian(
                    rng, np.eye(self.idx.size), self.wide_scale * self._initial_scale
                )
        elif kernel == "de" and len(self._history) >= 4:
            a, b = rng.choice(len(self._history), size=2, replace=False)
            gamma = self.de_gamma
            if gamma is None:
                gamma = 2.38 / np.sqrt(2.0 * self.idx.size)
            step = gamma * (self._history[a] - self._history[b])
            step = step + rng.normal(0.0, 1e-6, self.idx.size)
        else:
            step = self._gaussian(rng, self.cov, self.scale)
        y[self.idx] += step
        self.n_proposed += 1
        return y

    def _adapt_multiplier(self, attr: str, kernel: str, target: float) -> None:
        recent = self._recent_accept[kernel]
        if len(recent) < 10:
            return
        count = int(self._adapt_updates[kernel]) + 1
        # Strong enough to recover from poor absolute initialization during a
        # short random-scan warm-up, while still diminishing with updates.
        eta = min(0.25, max(0.02, count ** -0.6))
        acc = float(np.mean(recent))
        current = float(getattr(self, attr))
        updated = float(np.clip(
            np.exp(np.log(max(current, self.min_scale)) + eta * (acc - target)),
            self.min_scale,
            self.max_scale,
        ))
        setattr(self, attr, updated)
        self._adapt_updates[kernel] = count

    def observe(self, x: Array, accepted: bool) -> None:
        block = np.asarray(x, dtype=float)[self.idx].copy()
        self._states.append(block)
        self._history.append(block)
        self._recent_accept[self.last_kernel].append(bool(accepted))
        self.n_accepted += int(bool(accepted))
        if self.frozen or self.warmup <= 0:
            return
        iteration = int(getattr(self, "iteration", self.n_proposed))
        if iteration > self.warmup:
            self.frozen = True
            return
        if self.n_proposed % max(1, self.adapt_interval) != 0:
            return

        if len(self._states) >= max(20, 5 * self.idx.size):
            arr = np.vstack(self._states)
            self.cov = _regularize_cov(
                np.cov(arr, rowvar=False),
                self.idx.size,
                self.ridge,
                self.shrink,
            )
            if not self.cov_ready:
                # Standard random-walk multipliers once the covariance carries
                # the parameter units. The previous absolute scale must not be
                # applied on top of the empirical covariance.
                self.scale = float(np.clip(
                    2.38 / np.sqrt(float(self.idx.size)),
                    self.min_scale,
                    self.max_scale,
                ))
                self.scam_scale = float(np.clip(2.38, self.min_scale, self.max_scale))
                self.cov_ready = True

        if self.cov_ready:
            adaptive_target = 0.44 if self.idx.size == 1 else self.target_acceptance
            self._adapt_multiplier("scale", "adaptive", adaptive_target)
            self._adapt_multiplier("scam_scale", "scam", 0.44)

    def report(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "indices": self.idx.tolist(),
            "dimension": int(self.idx.size),
            "scale": float(self.scale),
            "scam_scale": float(self.scam_scale),
            "fixed_scale": float(self.fixed_scale),
            "wide_scale": float(self.wide_scale),
            "covariance_ready": bool(self.cov_ready),
            "covariance": self.cov.tolist(),
            "n_proposed": int(self.n_proposed),
            "n_accepted": int(self.n_accepted),
            "acceptance": float(self.n_accepted / self.n_proposed) if self.n_proposed else None,
            "adapt_updates": {k: int(v) for k, v in self._adapt_updates.items()},
            "last_kernel": self.last_kernel,
            "frozen": bool(self.frozen),
            "mixture": {k: float(p) for k, p in zip(self._kernel_names, self._kernel_probs)},
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "scale": float(self.scale),
            "scam_scale": float(self.scam_scale),
            "fixed_scale": float(self.fixed_scale),
            "wide_scale": float(self.wide_scale),
            "initial_scale": float(self._initial_scale),
            "cov_ready": bool(self.cov_ready),
            "cov": self.cov.tolist(),
            "n_proposed": int(self.n_proposed),
            "n_accepted": int(self.n_accepted),
            "states": [x.tolist() for x in self._states],
            "history": [x.tolist() for x in self._history],
            "recent_accept": {
                key: list(values) for key, values in self._recent_accept.items()
            },
            "adapt_updates": {k: int(v) for k, v in self._adapt_updates.items()},
            "frozen": bool(self.frozen),
            "iteration": int(getattr(self, "iteration", 0)),
            "last_kernel": str(self.last_kernel),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.scale = float(state.get("scale", self.scale))
        self.scam_scale = float(state.get("scam_scale", self.scam_scale))
        self.fixed_scale = float(state.get("fixed_scale", self.fixed_scale))
        self.wide_scale = float(state.get("wide_scale", self.wide_scale))
        self._initial_scale = float(state.get("initial_scale", self._initial_scale))
        self.cov_ready = bool(state.get("cov_ready", self.cov_ready))

        # A checkpoint covariance is already the regularized covariance used by
        # the running proposal. Re-regularizing it changes the transition kernel
        # after resume and breaks deterministic continuation.
        saved_cov = np.asarray(state.get("cov", self.cov), dtype=float)
        if saved_cov.shape != (self.idx.size, self.idx.size):
            raise ValueError(
                f"checkpoint covariance shape {saved_cov.shape} does not match "
                f"block dimension {self.idx.size} for {self.name!r}"
            )
        if not np.all(np.isfinite(saved_cov)):
            raise ValueError(f"checkpoint covariance is non-finite for {self.name!r}")
        if not np.allclose(saved_cov, saved_cov.T, rtol=0.0, atol=1e-14):
            raise ValueError(f"checkpoint covariance is not symmetric for {self.name!r}")
        self.cov = saved_cov.copy()

        self.n_proposed = int(state.get("n_proposed", 0))
        self.n_accepted = int(state.get("n_accepted", 0))
        self._states.clear()
        self._history.clear()
        for values in self._recent_accept.values():
            values.clear()
        for x in state.get("states", []):
            self._states.append(np.asarray(x, dtype=float))
        for x in state.get("history", []):
            self._history.append(np.asarray(x, dtype=float))

        recent = state.get("recent_accept", {})
        # Backward-compatible load of the old single recent-acceptance list.
        if isinstance(recent, list):
            for value in recent:
                self._recent_accept["adaptive"].append(bool(value))
        elif isinstance(recent, dict):
            for key, values in recent.items():
                if key in self._recent_accept:
                    for value in values:
                        self._recent_accept[key].append(bool(value))

        updates = state.get("adapt_updates", {})
        for key in self._adapt_updates:
            self._adapt_updates[key] = int(updates.get(key, 0))
        self.frozen = bool(state.get("frozen", self.frozen))
        self.iteration = int(state.get("iteration", getattr(self, "iteration", 0)))
        self.last_kernel = str(state.get("last_kernel", self.last_kernel))
