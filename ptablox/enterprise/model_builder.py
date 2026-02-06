from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict
import json
from pathlib import Path
from typing import Any
import numpy as np
from .simple_pulsar import SimpleEnterprisePulsar

@dataclass
class EnterpriseModel:
    """Container around an enterprise single-pulsar model."""
    pta: Any
    pulsar: Any
    default_params: dict[str, float]
    reference_loglike: float | None = None
    reference_lnprior: float | None = None
    label: str = "enterprise_model"

    def loglike(self, params: dict[str, float] | None = None) -> float:
        return float(self.pta.get_lnlikelihood({} if params is None else params))

    def lnprior(self, params: dict[str, float] | None = None) -> float:
        return float(self.pta.get_lnprior({} if params is None else params))

    def reference_report(self, params: dict[str, float] | None = None) -> dict[str, Any]:
        params = {} if params is None else params
        ll = self.loglike(params)
        lp = self.lnprior(params)
        return {
            "label": self.label,
            "loglike": ll,
            "lnprior": lp,
            "reference_loglike": self.reference_loglike,
            "reference_lnprior": self.reference_lnprior,
            "loglike_difference": None if self.reference_loglike is None else ll - self.reference_loglike,
            "lnprior_difference": None if self.reference_lnprior is None else lp - self.reference_lnprior,
            "param_names": list(self.pta.param_names),
            "params_used": dict(params),
        }

# Backwards compatible alias from the initial prototype.
EnterpriseRNModel = EnterpriseModel

def _attach_timing_metadata(psr, t2pulsar) -> None:
    """Attach metadata required by enterprise_extensions.timing.tm_delay."""
    if not hasattr(psr, "t2pulsar"):
        psr.t2pulsar = t2pulsar
    if not hasattr(psr, "tmparams_orig"):
        psr.tmparams_orig = OrderedDict(
            (str(p), (float(t2pulsar[str(p)].val), float(t2pulsar[str(p)].err)))
            for p in t2pulsar.pars()
        )


def _enterprise_psr_from_t2(t2pulsar, prefer_real: bool = True, keep_t2pulsar: bool = False):
    """Build the enterprise pulsar object.

    Prefer enterprise.pulsar.Pulsar when available because it matches enterprise
    reference likelihoods exactly.  When nonlinear timing blocks are used, the
    enterprise_extensions timing signal requires a live `t2pulsar` and a
    `tmparams_orig` dictionary on the pulsar object, so set keep_t2pulsar=True.
    """
    if prefer_real:
        try:
            from enterprise.pulsar import Pulsar
            psr = Pulsar(t2pulsar, drop_t2pulsar=not bool(keep_t2pulsar))
            if keep_t2pulsar:
                _attach_timing_metadata(psr, t2pulsar)
            return psr
        except Exception:
            pass
    psr = SimpleEnterprisePulsar(t2pulsar, keep_t2=True)
    if keep_t2pulsar:
        _attach_timing_metadata(psr, t2pulsar)
    return psr

# Backwards-compatible private alias used in earlier prototypes.
def _simple_psr_from_t2(t2pulsar):
    return _enterprise_psr_from_t2(t2pulsar, prefer_real=False)


def _with_enterprise_param_aliases(pta, params: dict[str, float] | None) -> dict[str, float]:
    """Add harmless aliases so DR2 noisefiles initialise enterprise helper names.

    enterprise_extensions white_noise_block may expose log10_t2equad while DR2
    noisefiles use log10_tnequad.  Likewise RN components may be named rn_* in
    noisefiles and red_noise_* by enterprise_extensions.  Keep original keys and
    add matching aliases only when the PTA actually has such a parameter.
    """
    out = {} if params is None else dict(params)
    try:
        wanted = set(str(n) for n in pta.param_names)
    except Exception:
        wanted = set()
    for key, val in list(out.items()):
        candidates = []
        if "_log10_tnequad" in key:
            candidates.append(key.replace("_log10_tnequad", "_log10_t2equad"))
        if "_log10_t2equad" in key:
            candidates.append(key.replace("_log10_t2equad", "_log10_tnequad"))
        if "_rn_" in key:
            candidates.append(key.replace("_rn_", "_red_noise_"))
        if "_red_noise_" in key:
            candidates.append(key.replace("_red_noise_", "_rn_"))
        for cand in candidates:
            if not wanted or cand in wanted:
                out.setdefault(cand, val)
    return out

def build_single_pulsar_rn_pta(
    t2pulsar,
    noise_json: str | Path,
    nfreq: int = 30,
    timing_model: bool = True,
    use_svd: bool = True,
    tspan: float | None = None,
    combine: bool = True,
    reference_loglike: float | None = None,
    reference_lnprior: float | None = None,
) -> EnterpriseModel:
    """Build a backend-selected EPTA-style single-pulsar RN model.

    This model uses per-backend EFAC + TNEquad constants from a noise JSON and
    a constant red-noise power law. It is useful for validating real EPTA DR2
    data bundles, but it is *not* the same as the tutorial notebook model.
    """
    from enterprise.signals import parameter, selections, white_signals, gp_signals, signal_base, utils

    psr = _enterprise_psr_from_t2(t2pulsar)
    noise = json.load(open(noise_json))
    sel = selections.Selection(selections.by_backend)

    s = white_signals.MeasurementNoise(efac=parameter.Constant(), selection=sel)
    s += white_signals.TNEquadNoise(log10_tnequad=parameter.Constant(), selection=sel)
    pl = utils.powerlaw(log10_A=parameter.Constant(), gamma=parameter.Constant())
    s += gp_signals.FourierBasisGP(pl, components=nfreq, Tspan=tspan, name="rn", combine=combine)
    if timing_model:
        s += gp_signals.TimingModel(use_svd=use_svd)

    pta = signal_base.PTA([s(psr)])
    pta.set_default_params(noise)
    return EnterpriseModel(
        pta=pta,
        pulsar=psr,
        default_params=noise,
        reference_loglike=reference_loglike,
        reference_lnprior=reference_lnprior,
        label="epta_backend_rn",
    )

def tutorial_single_psr_params(psrname: str = "J0030+0451") -> dict[str, float]:
    """Parameter dictionary used by the uploaded tutorial notebook cell.

    The notebook samples five parameters: scalar EFAC, red-noise amplitude/gamma,
    and DM-GP amplitude/gamma. The lnprior of this dictionary is exactly
    -log(4.9) - 2*log(8) - 2*log(7) = -9.63993858658688.
    """
    return {
        f"{psrname}_dm_gp_gamma": 3.0,
        f"{psrname}_dm_gp_log10_A": -14.0,
        f"{psrname}_efac": 1.0,
        f"{psrname}_red_noise_gamma": 3.0,
        f"{psrname}_red_noise_log10_A": -15.0,
    }

def tutorial_single_psr_lnprior_reference() -> float:
    return float(-np.log(4.9) - 2.0 * np.log(8.0) - 2.0 * np.log(7.0))

def build_tutorial_single_pulsar_pta(
    t2pulsar,
    nfreq: int = 30,
    timing_model: bool = True,
    use_svd: bool = False,
    dm_uses_rn_prior_factory: bool = True,
    reference_loglike: float | None = None,
    reference_lnprior: float | None = None,
) -> EnterpriseModel:
    """Build the model used in 02_Enterprise_SinglePSR.ipynb.

    The uploaded tutorial constructs:
      TimingModel()  # default use_svd=False in the tutorial reference
      MeasurementNoise(efac=Uniform(0.1, 5))
      FourierBasisGP(powerlaw(Uniform(-18,-10), Uniform(0,7)), components=30)
      BasisGP(createfourierdesignmatrix_dm(nmodes=30), name='dm_gp')

    The notebook defines DM-specific priors but then reuses the RN prior factory
    when creating the DM power law. In enterprise this still produces the five
    expected prefixed parameters, and the reference prior confirms this exact
    five-parameter model.
    """
    from enterprise.signals import parameter, white_signals, gp_signals, signal_base
    from enterprise.signals.utils import powerlaw, createfourierdesignmatrix_dm

    psr = _enterprise_psr_from_t2(t2pulsar)
    if timing_model:
        s = gp_signals.TimingModel(use_svd=use_svd)
    else:
        # Use the first signal as the starting MetaSignal when timing is disabled.
        s = None

    efac_prior = parameter.Uniform(0.1, 5.0)
    efac_signal = white_signals.MeasurementNoise(efac=efac_prior)
    s = efac_signal if s is None else s + efac_signal

    log10_A_rn_prior = parameter.Uniform(-18.0, -10.0)
    gamma_rn_prior = parameter.Uniform(0.0, 7.0)
    rn_pl = powerlaw(log10_A=log10_A_rn_prior, gamma=gamma_rn_prior)
    s += gp_signals.FourierBasisGP(rn_pl, components=nfreq)

    if dm_uses_rn_prior_factory:
        dm_pl = powerlaw(log10_A=log10_A_rn_prior, gamma=gamma_rn_prior)
    else:
        log10_A_dm_prior = parameter.Uniform(-18.0, -10.0)
        gamma_dm_prior = parameter.Uniform(0.0, 7.0)
        dm_pl = powerlaw(log10_A=log10_A_dm_prior, gamma=gamma_dm_prior)
    dm_basis = createfourierdesignmatrix_dm(nmodes=nfreq)
    s += gp_signals.BasisGP(dm_pl, dm_basis, name="dm_gp")

    pta = signal_base.PTA([s(psr)])
    return EnterpriseModel(
        pta=pta,
        pulsar=psr,
        default_params={},
        reference_loglike=reference_loglike,
        reference_lnprior=reference_lnprior,
        label="tutorial_singlepsr_efac_rn_dm",
    )


def build_component_pulsar_pta(
    t2pulsar,
    components,
    default_params: dict[str, float] | None = None,
    prefer_real_pulsar: bool = True,
    keep_t2pulsar: bool = False,
    reference_loglike: float | None = None,
    reference_lnprior: float | None = None,
    label: str = "component_singlepsr",
) -> EnterpriseModel:
    """Build a single-pulsar enterprise PTA from PTABlox component specs.

    This is the enterprise-backed reference mode for PTABlox. It delegates
    ECORR, red noise, DM, chromatic/scattering, solar wind, and exponential-dip
    terms to enterprise/enterprise_extensions factories, but exposes the final
    PTA to PTABlox samplers through a flat parameter-vector adapter.
    """
    from enterprise.signals import signal_base
    from .components import assemble_signal, requires_live_t2pulsar

    keep_t2pulsar = bool(keep_t2pulsar or requires_live_t2pulsar(components))
    psr = _enterprise_psr_from_t2(t2pulsar, prefer_real=prefer_real_pulsar, keep_t2pulsar=keep_t2pulsar)
    s = assemble_signal(components)
    pta = signal_base.PTA([s(psr)])
    if default_params:
        default_params = _with_enterprise_param_aliases(pta, default_params)
        pta.set_default_params(default_params)
    return EnterpriseModel(
        pta=pta,
        pulsar=psr,
        default_params={} if default_params is None else dict(default_params),
        reference_loglike=reference_loglike,
        reference_lnprior=reference_lnprior,
        label=label,
    )
