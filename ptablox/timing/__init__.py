"""Timing residual engines and manifold tools.

The timing backend deliberately separates residual evaluation from fitting.  A
Tempo2/libstempo fit may be performed outside PTABlox, or once before
construction, but the sampler-facing engines in this package never call a fit
inside likelihood evaluation.
"""
from .residual_engine import ArrayResidualEngine, LibstempoResidualEngine, TimingParameterScale

__all__ = ["ArrayResidualEngine", "LibstempoResidualEngine", "TimingParameterScale"]
