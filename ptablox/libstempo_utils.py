from __future__ import annotations

from pathlib import Path
from typing import Any
import os
import re


def _jsonish(value: Any) -> Any:
    """Best-effort conversion of libstempo/Tempo2 values to JSON-safe scalars."""
    try:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if hasattr(value, "item"):
            return _jsonish(value.item())
        if isinstance(value, (list, tuple)):
            return [_jsonish(v) for v in value]
        return str(value)
    except Exception:
        return repr(value)


def parse_parfile_runtime_defaults(parfile: str | Path) -> dict[str, Any]:
    """Parse par-file lines relevant to Tempo2/libstempo load-time behaviour.

    This is deliberately text-based: some of these fields are not exposed as
    sampled timing parameters by libstempo but still affect residual formation.
    """
    path = Path(parfile)
    keys = {
        "EPHEM", "CLK", "CLOCK", "UNITS", "TIMEEPH", "T2CMETHOD", "PLANET_SHAPIRO",
        "CORRECT_TROPOSPHERE", "DILATEFREQ", "NE_SW", "DMDATA", "ECL", "POSEPOCH",
    }
    out: dict[str, Any] = {"path": str(path), "available": False, "values": {}, "raw_lines": []}
    try:
        text = path.read_text(errors="replace").splitlines()
        out["available"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    for line in text:
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("C "):
            continue
        parts = s.split()
        if not parts:
            continue
        key = parts[0].upper()
        if key in keys:
            val = " ".join(parts[1:]) if len(parts) > 1 else ""
            out["values"][key] = val
            out["raw_lines"].append(s)
    return out


def parse_timfile_runtime_defaults(timfile: str | Path) -> dict[str, Any]:
    """Parse TIM-file global directives and flags relevant to loading."""
    path = Path(timfile)
    out: dict[str, Any] = {
        "path": str(path),
        "available": False,
        "format": None,
        "mode": None,
        "includes": [],
        "global_flags": {},
        "directive_lines": [],
    }
    try:
        lines = path.read_text(errors="replace").splitlines()
        out["available"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    for line in lines:
        s = line.strip()
        if not s or s.startswith("C ") or s.startswith("#"):
            continue
        parts = s.split()
        if not parts:
            continue
        key = parts[0].upper()
        if key == "FORMAT" and len(parts) > 1:
            out["format"] = parts[1]
            out["directive_lines"].append(s)
        elif key == "MODE" and len(parts) > 1:
            out["mode"] = parts[1]
            out["directive_lines"].append(s)
        elif key == "INCLUDE" and len(parts) > 1:
            out["includes"].append(" ".join(parts[1:]))
            out["directive_lines"].append(s)
        elif key.startswith("-"):
            # Some TIM files can carry global flags before TOA rows; record the
            # spelling but do not attempt to interpret every Tempo2 option.
            out["global_flags"][key] = " ".join(parts[1:]) if len(parts) > 1 else True
            out["directive_lines"].append(s)
    return out


def libstempo_object_runtime_report(t2pulsar: Any) -> dict[str, Any]:
    """Record t2pulsar-exposed runtime details without relying on one version."""
    out: dict[str, Any] = {"available": t2pulsar is not None}
    if t2pulsar is None:
        return out
    attrs = [
        "name", "filename", "parfile", "timfile", "ephem", "clock", "units", "timeEphemeris",
        "t2cmethod", "planet_shapiro", "nobs", "nfit", "nits", "fitChisq",
    ]
    values: dict[str, Any] = {}
    for a in attrs:
        try:
            if hasattr(t2pulsar, a):
                v = getattr(t2pulsar, a)
                if callable(v):
                    try:
                        v = v()
                    except TypeError:
                        continue
                values[a] = _jsonish(v)
        except Exception as exc:
            values[a] = f"unavailable:{type(exc).__name__}: {exc}"
    out["attributes"] = values
    # Record selected parameters if libstempo exposes them through indexing.
    param_values: dict[str, Any] = {}
    for key in ["EPHEM", "CLK", "CLOCK", "UNITS", "TIMEEPH", "T2CMETHOD", "PLANET_SHAPIRO"]:
        try:
            p = t2pulsar[key]
            param_values[key] = {
                "val": _jsonish(getattr(p, "val", None)),
                "err": _jsonish(getattr(p, "err", None)),
            }
        except Exception:
            pass
    if param_values:
        out["indexed_parameters"] = param_values
    try:
        out["n_toas"] = int(len(t2pulsar.toas()))
    except Exception:
        pass
    return out


def libstempo_loader_report(
    *,
    parfile: str | Path,
    timfile: str | Path,
    call_kwargs: dict[str, Any] | None = None,
    t2pulsar: Any = None,
    loader_label: str = "libstempo",
) -> dict[str, Any]:
    """Build a reproducibility report for par/tim loading semantics."""
    call_kwargs = {} if call_kwargs is None else dict(call_kwargs)
    report = {
        "loader_label": str(loader_label),
        "parfile": str(parfile),
        "timfile": str(timfile),
        "call_kwargs": {str(k): _jsonish(v) for k, v in call_kwargs.items()},
        "explicit_dofit": "dofit" in call_kwargs,
        "explicit_ephem": "ephem" in call_kwargs or "planet_ephemeris" in call_kwargs,
        "explicit_clock": any(k in call_kwargs for k in ("clk", "clock", "clockdir")),
        "parfile_runtime_defaults": parse_parfile_runtime_defaults(parfile),
        "timfile_runtime_defaults": parse_timfile_runtime_defaults(timfile),
        "tempo2_environment": {
            k: os.environ.get(k)
            for k in ["TEMPO2", "TEMPO2_CLOCK_DIR", "TEMPO2_EPHEMERIS", "TEMPO2_RUNTIME"]
            if os.environ.get(k) is not None
        },
        "t2pulsar_runtime": libstempo_object_runtime_report(t2pulsar),
    }
    # Flatten the most important defaults for quick comparison.
    pv = report["parfile_runtime_defaults"].get("values", {}) if isinstance(report.get("parfile_runtime_defaults"), dict) else {}
    report["summary"] = {
        "par_EPHEM": pv.get("EPHEM"),
        "par_CLK": pv.get("CLK") or pv.get("CLOCK"),
        "par_UNITS": pv.get("UNITS"),
        "par_TIMEEPH": pv.get("TIMEEPH"),
        "par_T2CMETHOD": pv.get("T2CMETHOD"),
        "tim_FORMAT": report["timfile_runtime_defaults"].get("format") if isinstance(report.get("timfile_runtime_defaults"), dict) else None,
        "tim_MODE": report["timfile_runtime_defaults"].get("mode") if isinstance(report.get("timfile_runtime_defaults"), dict) else None,
        "call_dofit": call_kwargs.get("dofit", "omitted"),
        "call_maxobs": call_kwargs.get("maxobs", "omitted"),
    }
    return report


def compare_loader_reports(a: dict[str, Any], b: dict[str, Any], *, name_a: str = "enterprise", name_b: str = "fast") -> dict[str, Any]:
    """Compare the stable, high-value parts of two loader reports."""
    keys = ["par_EPHEM", "par_CLK", "par_UNITS", "par_TIMEEPH", "par_T2CMETHOD", "tim_FORMAT", "tim_MODE"]
    out: dict[str, Any] = {"name_a": name_a, "name_b": name_b, "matches": {}, "mismatches": {}}
    sa = a.get("summary", {}) if isinstance(a, dict) else {}
    sb = b.get("summary", {}) if isinstance(b, dict) else {}
    for k in keys:
        va, vb = sa.get(k), sb.get(k)
        if va == vb:
            out["matches"][k] = va
        else:
            out["mismatches"][k] = {name_a: va, name_b: vb}
    kwa = a.get("call_kwargs", {}) if isinstance(a, dict) else {}
    kwb = b.get("call_kwargs", {}) if isinstance(b, dict) else {}
    out["call_kwargs"] = {name_a: kwa, name_b: kwb}
    out["dofit_consistent"] = kwa.get("dofit", "omitted") == kwb.get("dofit", "omitted")
    out["maxobs_consistent"] = kwa.get("maxobs", "omitted") == kwb.get("maxobs", "omitted")
    out["ok_visible_defaults_match"] = not bool(out["mismatches"])
    return out


def libstempo_kwargs_from_config(data: dict[str, Any], *, default_maxobs: int | None = 5000, default_dofit: bool | None = True) -> dict[str, Any]:
    """Build libstempo.tempopulsar kwargs from PTABlox config data.

    Recognised forms:
      data.maxobs
      data.libstempo_dofit / data.dofit
      data.libstempo = {maxobs, dofit, ephem, planets, clk, clock, clockdir}

    Only explicitly configured ephemeris/clock kwargs are passed; otherwise
    Tempo2/libstempo reads EPHEM/CLOCK defaults from the par/tim/runtime.
    """
    data = {} if data is None else dict(data)
    cfg = data.get("libstempo", {}) if isinstance(data.get("libstempo", {}), dict) else {}
    out: dict[str, Any] = {}
    maxobs = cfg.get("maxobs", data.get("maxobs", default_maxobs))
    if maxobs is not None:
        out["maxobs"] = int(maxobs)
    dofit = cfg.get("dofit", data.get("libstempo_dofit", data.get("dofit", default_dofit)))
    if dofit is not None:
        if isinstance(dofit, str):
            dofit = dofit.strip().lower() not in {"0", "false", "no", "off", "none", "null", ""}
        out["dofit"] = bool(dofit)
    # Pass through only when explicitly requested; exact support depends on
    # libstempo version, so this should be used deliberately.
    for key in ["ephem", "planet_ephemeris", "planets", "clk", "clock", "clockdir"]:
        if key in cfg:
            out[key] = cfg[key]
        elif key in data:
            out[key] = data[key]
    return out
