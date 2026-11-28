"""Future fork: copy the live twin's state and run it ahead, faster than real time, at a few throttles.

The live twin is never stepped; each option gets its own coarse (dt=1 s) PistonEngineV5, a deepcopy
of the degradation state, and the same engine-hours clock as UAVEngineTwinV5.step, so faults keep
growing over the horizon.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import physics_v5 as P
import timescale_v4 as TS
from twin_v4 import STATE_FIELDS
from twin_v5 import FAULT_PRESENT_SEV

CHANNELS = ("cht", "egt", "oil_temp", "oil_press")
LABELS = {"cht": "CHT", "egt": "EGT", "oil_temp": "Oil temp", "oil_press": "Oil pressure"}
ALTERNATES = (0.85, 0.75, 0.65, 0.55)


def _range_km(fuel_l: float, fuel_flow_lph: float, speed_ms: float):
    if fuel_flow_lph < 0.1:
        return None
    return fuel_l / fuel_flow_lph * speed_ms * 3.6


def _run(twin, throttle: float, horizon_s: int) -> dict:
    eng = P.PistonEngineV5(twin.engine_model, dt=1.0)
    for f in STATE_FIELDS:
        setattr(eng, f, getattr(twin.eng, f))
    eng.life_used_h = twin.eng.life_used_h
    deg = copy.deepcopy(twin.deg)
    u = dataclasses.replace(twin._inputs(), throttle=throttle)
    breach, min_margin, out = None, 1.0, None
    for t in range(1, horizon_s + 1):
        h = deg.health_at(TS.engine_hours(twin.start_engine_hours, eng.life_used_h))[0]
        out = eng.step(u, h)
        m = eng.margins(out)
        min_margin = min(min_margin, m["health_index"])
        hit = next((c for c in CHANNELS if m[c] <= 0.0), None)
        if hit:
            breach = {"limit": hit, "t_s": t}
            break
    return {"throttle": throttle, "breach": breach, "min_margin": min_margin,
            "fuel_flow_lph": float(out["fuel_flow"]), "thrust": float(out["thrust"]),
            "end": {k: float(out[k]) for k in ("cht", "egt", "oil_temp", "oil_pressure", "engine_rpm")}}


def _tail(o: dict) -> str:
    if o["breach"]:
        m, s = divmod(o["breach"]["t_s"], 60)
        return f"{LABELS[o['breach']['limit']]} redline in {m} min {s} s."
    if o["range_km"] is None:
        return "stays under limit."
    return f"stays under limit, {o['range_km']:.0f} km of range left."


def forecast(twin, throttles=None, horizon_s: int = 1200, fuel_l: float = 60.0) -> dict:
    cur = float(twin.throttle)
    levels = [cur]
    for t in (ALTERNATES if throttles is None else throttles):
        if all(abs(t - x) > 1e-9 for x in levels):
            levels.append(float(t))
    levels = levels[:5]
    options = [_run(twin, t, horizon_s) for t in levels]
    ref_thrust = max(options[0]["thrust"], 1e-6)
    for o in options:
        o["is_current"] = o["throttle"] == cur
        # ponytail: drag ∝ v² speed estimate, replace when aircraft_sim gives a speed solve
        v = twin.airspeed * math.sqrt(max(o["thrust"], 0.0) / ref_thrust)
        v = min(max(v, 0.5 * twin.airspeed), 1.5 * twin.airspeed)
        o["range_km"] = _range_km(fuel_l, o["fuel_flow_lph"], v)
        del o["thrust"]
    safe = [o["throttle"] for o in options if o["breach"] is None]
    rec = max(safe) if safe else None
    divert = bool(options[0]["breach"]) or any(v >= FAULT_PRESENT_SEV for v in twin.severity.values())

    lines = [f"At current throttle: {_tail(options[0])}"]
    for o in options[1:]:
        verb = "Reduce to" if o["throttle"] < cur else "Increase to"
        lines.append(f"{verb} {round(o['throttle'] * 100)}%: {_tail(o)}")
    if rec is None:
        lines.append("Recommended: lowest power, land as soon as possible.")
    else:
        lines.append(f"Recommended: {round(rec * 100)}% power" + (", divert to nearest field." if divert else "."))
    return {"horizon_s": horizon_s, "fuel_l": fuel_l, "current_throttle": cur, "options": options,
            "recommended_throttle": rec, "divert": divert, "lines": lines}
