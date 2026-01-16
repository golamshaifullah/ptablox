from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True)
class ComponentSpec:
    """Declarative enterprise-backed model component.

    PTABlox owns sampler blocks; enterprise/enterprise_extensions still own the
    reference signal implementations.  `kind` chooses the signal factory and
    `kwargs` are passed through with conservative defaults.
    """
    kind: str
    kwargs: dict[str, Any] = field(default_factory=dict)


def spec(kind: str, **kwargs: Any) -> ComponentSpec:
    return ComponentSpec(kind=kind, kwargs=dict(kwargs))


def _normalise_component(obj: str | dict[str, Any] | ComponentSpec) -> ComponentSpec:
    if isinstance(obj, ComponentSpec):
        return obj
    if isinstance(obj, str):
        return ComponentSpec(kind=obj, kwargs={})
    if isinstance(obj, dict):
        data = dict(obj)
        kind = data.pop("kind")
        kwargs = data.pop("kwargs", {})
        kwargs.update(data)
        return ComponentSpec(kind=str(kind), kwargs=kwargs)
    raise TypeError(f"Unsupported component spec {obj!r}")


def _add_signal(current, new):
    return new if current is None else current + new


def enterprise_signal_from_component(component: ComponentSpec):
    """Create one enterprise signal from a ComponentSpec.

    Supported `kind` values:
      - timing (linear marginalized timing model)
      - nonlinear_timing (enterprise_extensions.timing deterministic TEMPO2 block)
      - white, ecorr
      - rn, red_noise
      - dm, dm_gp
      - scattering, chromatic
      - solar_wind
      - expdip, exponential_dip, dm_expdip

    `glitch` is intentionally not implemented here because the uploaded
    enterprise/enterprise_extensions versions contain no standalone glitch
    signal.  Glitch-like TEMPO2 parameters should be sampled through the
    nonlinear timing backend if present in the par file.
    """
    kind = component.kind.lower().replace("-", "_")
    kw = dict(component.kwargs)

    if kind in {"timing", "linear_timing"}:
        from enterprise.signals import gp_signals
        kw.setdefault("use_svd", False)
        return gp_signals.TimingModel(**kw)

    if kind in {"nonlinear_timing", "tempo2_timing", "timing_nonlinear"}:
        from enterprise_extensions.timing import timing_block
        tmparam_list = kw.pop("tmparam_list", kw.pop("params", None))
        if tmparam_list is None:
            tmparam_list = ["RAJ", "DECJ", "F0", "F1", "PMRA", "PMDEC", "PX"]
        return timing_block(tmparam_list=list(tmparam_list))

    if kind in {"white", "ecorr", "white_noise"}:
        from enterprise_extensions.blocks import white_noise_block
        if kind == "ecorr":
            kw.setdefault("inc_ecorr", True)
        return white_noise_block(**kw)

    if kind in {"rn", "red_noise", "red"}:
        from enterprise_extensions.blocks import red_noise_block
        return red_noise_block(**kw)

    if kind in {"dm", "dm_gp", "dm_noise"}:
        from enterprise_extensions.blocks import dm_noise_block
        return dm_noise_block(**kw)

    if kind in {"scattering", "chromatic", "chromatic_noise"}:
        from enterprise_extensions.blocks import chromatic_noise_block
        kw.setdefault("gp_kernel", "diag")
        kw.setdefault("idx", 4)
        kw.setdefault("name", "scattering" if kind == "scattering" else "chromatic")
        return chromatic_noise_block(**kw)

    if kind in {"solar_wind", "solarwind", "sw"}:
        from enterprise_extensions.chromatic.solar_wind import solar_wind_block
        # The reference helper defaults include a deterministic mean and a GP.
        return solar_wind_block(**kw)

    if kind in {"expdip", "exponential_dip", "dm_expdip", "dm_exponential_dip"}:
        from enterprise_extensions.chromatic.chromatic import dm_exponential_dip
        if "tmin" not in kw or "tmax" not in kw:
            raise ValueError("exponential-dip component requires tmin=... and tmax=... in MJD")
        return dm_exponential_dip(**kw)

    if kind == "glitch":
        raise NotImplementedError(
            "No standalone glitch signal exists in the supplied enterprise/enterprise_extensions versions. "
            "Use ptablox.backends.LibstempoBackend with GLITCH-like parfile parameters, or provide a "
            "reference glitch waveform implementation to wrap."
        )

    raise ValueError(f"Unknown enterprise component kind {component.kind!r}")


def assemble_signal(components: Iterable[str | dict[str, Any] | ComponentSpec]):
    """Assemble a summed enterprise signal from component specs."""
    s = None
    for c in components:
        s = _add_signal(s, enterprise_signal_from_component(_normalise_component(c)))
    if s is None:
        raise ValueError("At least one component is required")
    return s


def requires_live_t2pulsar(components: Iterable[str | dict[str, Any] | ComponentSpec]) -> bool:
    """Return True if any component needs psr.t2pulsar at likelihood time."""
    for c in components:
        kind = _normalise_component(c).kind.lower().replace("-", "_")
        if kind in {"nonlinear_timing", "tempo2_timing", "timing_nonlinear"}:
            return True
    return False


def classify_parameter_name(name: str) -> str:
    """Map enterprise parameter names to PTABlox sampler blocks."""
    lower = name.lower()
    if "timing model_tmparams" in lower or "tmparams" in lower:
        return "timing"
    if "ecorr" in lower:
        return "ecorr"
    if "efac" in lower or "equad" in lower or "tnequad" in lower or "t2equad" in lower:
        return "white"
    if "red_noise" in lower or lower.endswith("_rn_log10_a") or "_rn_" in lower:
        return "red"
    if "dm_gp" in lower or "dmx" in lower or "dm_s1yr" in lower:
        return "dm"
    if "scattering" in lower or "chromatic" in lower or "chrom_gp" in lower:
        return "scattering"
    if "n_earth" in lower or "gp_sw" in lower or "solar" in lower:
        return "solar_wind"
    if "dmexp" in lower or "expdip" in lower or "dm_exp" in lower:
        return "expdip"
    if "glitch" in lower or lower.startswith("gl"):
        return "glitch"
    return "other"


def default_component_suite(include_timing: bool = True) -> list[ComponentSpec]:
    """Conservative full single-pulsar component suite.

    Solar wind and exponential dips are not included here by default because
    solar wind requires ephemeris vectors and exponential dips require a time
    search window.  Add them explicitly in configs.
    """
    comps: list[ComponentSpec] = []
    if include_timing:
        comps.append(spec("timing", use_svd=False))
    comps.extend([
        spec("white", vary=True, inc_ecorr=True, gp_ecorr=True, tnequad=False, select="backend"),
        spec("rn", psd="powerlaw", prior="log-uniform", components=30),
        spec("dm", gp_kernel="diag", psd="powerlaw", prior="log-uniform", components=30),
        spec("scattering", gp_kernel="diag", psd="powerlaw", prior="log-uniform", components=30, idx=4, name="scattering"),
    ])
    return comps


def glitch_timing_parameter_names(t2pulsar) -> list[str]:
    """Return GLITCH-like TEMPO2 parameter names available in a libstempo pulsar."""
    out = []
    for p in t2pulsar.pars():
        name = str(p)
        upper = name.upper()
        if upper.startswith("GL") or "GLITCH" in upper:
            out.append(name)
    return out


def full_timing_component_suite(
    *,
    timing_params: list[str] | tuple[str, ...] | None = None,
    nfreq: int = 5,
    include_ecorr: bool = False,
    include_solar_wind_gp: bool = False,
    expdip_tmin: float = 54000.0,
    expdip_tmax: float = 55000.0,
    include_expdip: bool = True,
) -> list[ComponentSpec]:
    """Enterprise-backed nonlinear timing + component-suite spec.

    This is the science-facing single-pulsar model used by the v0.2 series:
    nonlinear TEMPO2 timing parameters plus backend-selected white noise, RN,
    DM GP, scattering/chromatic GP, solar wind, and optional exponential dip.

    ECORR remains off by default for the uploaded EPTA-style J0030 dataset,
    where the enterprise_extensions ECORR helper does not find the expected
    channelized backend masks. Enable it for NANOGrav-style channelized data.
    """
    if timing_params is None:
        timing_params = ["F0", "F1"]
    comps = [
        spec("nonlinear_timing", tmparam_list=list(timing_params)),
        spec("white", vary=True, inc_ecorr=bool(include_ecorr), gp_ecorr=True, tnequad=False, select="backend"),
        spec("rn", components=int(nfreq)),
        spec("dm", components=int(nfreq)),
        spec("scattering", components=int(nfreq), gp_kernel="diag", idx=4, name="scattering"),
        spec("solar_wind", include_swgp=bool(include_solar_wind_gp), swgp_basis="powerlaw"),
    ]
    if include_expdip:
        comps.append(spec("expdip", tmin=float(expdip_tmin), tmax=float(expdip_tmax), idx=2, sign="negative", name="dmexp_test"))
    return comps
