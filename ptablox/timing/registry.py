from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any


@dataclass(frozen=True)
class TimingParameterRule:
    """Numerical/topological metadata for a Tempo2 timing parameter.

    scale is a physical parameter scale. eps is a finite-difference step in
    scaled coordinates. topology controls how physical proposals are mapped
    before they are passed to libstempo/Tempo2.
    """

    name_pattern: str
    category: str
    scale: float
    eps: float
    topology: str = "linear"
    period: float | None = None
    lower: float | None = None
    upper: float | None = None
    description: str = ""

    def matches(self, name: str) -> bool:
        return re.fullmatch(self.name_pattern, name, flags=re.IGNORECASE) is not None


# Numerical defaults are deliberately conservative.  They are not priors; they
# are step sizes for stable residual finite differences and manifold proposals.
# Unknown parameters fall back to a relative scale with linear topology.
TIMING_PARAMETER_RULES: tuple[TimingParameterRule, ...] = (
    # Spin frequency and derivatives.
    TimingParameterRule(r"F0", "spin", 1.0e-10, 1.0e-2, description="spin frequency"),
    TimingParameterRule(r"F1", "spin", 1.0e-18, 1.0e-2, description="spin-frequency derivative"),
    TimingParameterRule(r"F[2-9][0-9]*", "spin", 1.0e-30, 1.0e-2, description="higher spin-frequency derivative"),
    TimingParameterRule(r"PEPOCH", "epoch", 1.0e-6, 1.0e-3, description="spin reference epoch"),

    # Dispersion measure and derivatives.
    TimingParameterRule(r"DM", "dispersion", 1.0e-4, 1.0e-3, lower=0.0, description="dispersion measure"),
    TimingParameterRule(r"DM1", "dispersion", 1.0e-6, 1.0e-3, description="DM derivative"),
    TimingParameterRule(r"DM[2-9][0-9]*", "dispersion", 1.0e-8, 1.0e-3, description="higher DM derivative"),
    TimingParameterRule(r"DMEPOCH", "epoch", 1.0e-6, 1.0e-3, description="DM reference epoch"),

    # Equatorial and ecliptic astrometry. libstempo usually exposes angular
    # values numerically in radians; wrap cyclic longitudes around the reference.
    TimingParameterRule(r"RAJ", "astrometry", 1.0e-9, 1.0e-3, topology="cyclic_angle", period=2.0 * math.pi, description="right ascension"),
    TimingParameterRule(r"DECJ", "astrometry", 1.0e-9, 1.0e-3, lower=-0.5 * math.pi, upper=0.5 * math.pi, description="declination"),
    TimingParameterRule(r"ELONG", "astrometry", 1.0e-6, 1.0e-3, topology="cyclic_angle", period=2.0 * math.pi, description="ecliptic longitude"),
    TimingParameterRule(r"ELAT", "astrometry", 1.0e-6, 1.0e-3, lower=-0.5 * math.pi, upper=0.5 * math.pi, description="ecliptic latitude"),
    TimingParameterRule(r"PMRA", "astrometry", 1.0e-3, 1.0e-3, description="proper motion in RA"),
    TimingParameterRule(r"PMDEC", "astrometry", 1.0e-3, 1.0e-3, description="proper motion in DEC"),
    TimingParameterRule(r"PMELONG", "astrometry", 1.0e-3, 1.0e-3, description="proper motion in ecliptic longitude"),
    TimingParameterRule(r"PMELAT", "astrometry", 1.0e-3, 1.0e-3, description="proper motion in ecliptic latitude"),
    TimingParameterRule(r"PX", "astrometry", 1.0e-3, 1.0e-3, lower=0.0, description="parallax"),
    TimingParameterRule(r"POSEPOCH", "epoch", 1.0e-6, 1.0e-3, description="astrometric reference epoch"),

    # Binary orbital parameters. Epoch-like orbital phases are cyclic if PB is
    # available in the parfile; the engine fills the period dynamically.
    TimingParameterRule(r"A1", "binary", 1.0e-6, 1.0e-3, lower=0.0, description="projected semi-major axis"),
    TimingParameterRule(r"A1DOT", "binary", 1.0e-14, 1.0e-3, description="projected semi-major-axis derivative"),
    TimingParameterRule(r"PB", "binary", 1.0e-9, 1.0e-3, lower=0.0, description="binary orbital period"),
    TimingParameterRule(r"PBDOT", "binary", 1.0e-14, 1.0e-3, description="orbital-period derivative"),
    TimingParameterRule(r"FB[0-9]+", "binary", 1.0e-12, 1.0e-3, description="binary orbital frequency derivative"),
    TimingParameterRule(r"T0", "binary_epoch", 1.0e-6, 1.0e-3, topology="cyclic_epoch", description="epoch of periastron"),
    TimingParameterRule(r"TASC", "binary_epoch", 1.0e-6, 1.0e-3, topology="cyclic_epoch", description="epoch of ascending node"),
    TimingParameterRule(r"ECC", "binary", 1.0e-8, 1.0e-3, lower=0.0, upper=1.0, description="eccentricity"),
    TimingParameterRule(r"E", "binary", 1.0e-8, 1.0e-3, lower=0.0, upper=1.0, description="eccentricity alias"),
    TimingParameterRule(r"EDOT", "binary", 1.0e-16, 1.0e-3, description="eccentricity derivative"),
    TimingParameterRule(r"OM", "binary_angle", 1.0e-6, 1.0e-3, topology="cyclic_angle", period=360.0, description="longitude of periastron"),
    TimingParameterRule(r"OMDOT", "binary", 1.0e-6, 1.0e-3, description="periastron-advance rate"),
    TimingParameterRule(r"EPS1", "binary", 1.0e-8, 1.0e-3, description="ELL1 epsilon1"),
    TimingParameterRule(r"EPS2", "binary", 1.0e-8, 1.0e-3, description="ELL1 epsilon2"),
    TimingParameterRule(r"EPS1DOT", "binary", 1.0e-16, 1.0e-3, description="ELL1 epsilon1 derivative"),
    TimingParameterRule(r"EPS2DOT", "binary", 1.0e-16, 1.0e-3, description="ELL1 epsilon2 derivative"),
    TimingParameterRule(r"SINI", "binary", 1.0e-3, 1.0e-3, lower=0.0, upper=1.0, description="sine of inclination"),
    TimingParameterRule(r"KIN", "binary_angle", 1.0e-4, 1.0e-3, topology="cyclic_angle", period=180.0, lower=0.0, upper=180.0, description="inclination angle"),
    TimingParameterRule(r"KOM", "binary_angle", 1.0e-4, 1.0e-3, topology="cyclic_angle", period=360.0, description="longitude of ascending node"),
    TimingParameterRule(r"M2", "binary", 1.0e-4, 1.0e-3, lower=0.0, description="companion mass"),
    TimingParameterRule(r"MASS_FUNC", "binary", 1.0e-8, 1.0e-3, lower=0.0, description="binary mass function"),
    TimingParameterRule(r"GAMMA", "binary", 1.0e-6, 1.0e-3, description="Einstein delay amplitude"),

    # Glitch-like terms. Epoch is not globally cyclic unless a period is known;
    # treat it as an epoch rather than wrapping blindly.
    TimingParameterRule(r"GLEP_[0-9]+", "glitch_epoch", 1.0e-6, 1.0e-3, description="glitch epoch"),
    TimingParameterRule(r"GLF0_[0-9]+", "glitch", 1.0e-10, 1.0e-2, description="glitch frequency jump"),
    TimingParameterRule(r"GLF1_[0-9]+", "glitch", 1.0e-18, 1.0e-2, description="glitch spin-down jump"),
    TimingParameterRule(r"GLF2_[0-9]+", "glitch", 1.0e-30, 1.0e-2, description="glitch second derivative jump"),
    TimingParameterRule(r"GLF0D_[0-9]+", "glitch", 1.0e-10, 1.0e-2, description="decaying glitch frequency jump"),
    TimingParameterRule(r"GLTD_[0-9]+", "glitch", 1.0, 1.0e-3, lower=0.0, description="glitch decay timescale"),
)


UNKNOWN_TIMING_PARAMETER_RULE = TimingParameterRule(
    r".*",
    "unknown",
    1.0e-12,
    1.0e-3,
    topology="linear",
    description="unknown timing parameter; using relative/default fallback",
)


def timing_parameter_rule(name: str) -> TimingParameterRule:
    for rule in TIMING_PARAMETER_RULES:
        if rule.matches(name):
            return rule
    return UNKNOWN_TIMING_PARAMETER_RULE


def default_timing_scale(name: str) -> float:
    return timing_parameter_rule(name).scale


def default_timing_eps(name: str) -> float:
    return timing_parameter_rule(name).eps


def default_scale_dict() -> dict[str, float]:
    return {rule.name_pattern: rule.scale for rule in TIMING_PARAMETER_RULES}


def default_eps_dict() -> dict[str, float]:
    return {rule.name_pattern: rule.eps for rule in TIMING_PARAMETER_RULES}


def wrap_near_reference(value: float, reference: float, period: float) -> float:
    if not math.isfinite(period) or period <= 0:
        return float(value)
    return float(reference + ((value - reference + 0.5 * period) % period) - 0.5 * period)


def rule_report(name: str, *, reference_value: float, scale: float, source: str, cyclic_period: float | None = None) -> dict[str, Any]:
    rule = timing_parameter_rule(name)
    return {
        "name": name,
        "reference_value": float(reference_value),
        "scale": float(scale),
        "source": source,
        "category": rule.category,
        "topology": rule.topology,
        "cyclic_period": None if cyclic_period is None else float(cyclic_period),
        "lower": rule.lower,
        "upper": rule.upper,
        "default_eps": float(rule.eps),
        "description": rule.description,
    }
