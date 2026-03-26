"""Timing residual engines, parameter registry, and manifold tools.

The timing backend deliberately separates residual evaluation from fitting.  A
Tempo2/libstempo fit may be performed outside PTABlox, or once before
construction, but the sampler-facing engines in this package never call a fit
inside likelihood evaluation.
"""
from .residual_engine import ArrayResidualEngine, LibstempoResidualEngine, TimingParameterScale
from .registry import TimingParameterRule, timing_parameter_rule, default_timing_scale, default_timing_eps

__all__ = [
    "ArrayResidualEngine",
    "LibstempoResidualEngine",
    "TimingParameterScale",
    "TimingParameterRule",
    "timing_parameter_rule",
    "default_timing_scale",
    "default_timing_eps",
]
