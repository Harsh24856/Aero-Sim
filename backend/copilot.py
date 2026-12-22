"""'Ask the engine': a short plain-language answer grounded in the live twin's numbers.

SCOPE: advisory prose only, like summary.py. Nothing safety-relevant depends on it. With no
GROQ_API_KEY, no telemetry yet, a Groq error/timeout, or an answer that cites a number the
context does not contain, the caller gets a deterministic local answer with source "local".
(Groq setup mirrors summary.py; summary is not imported because it pulls in db.)
"""

import json
import os
import re
from collections import deque
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

_enabled = bool(GROQ_API_KEY)
_client = None

if _enabled:
    try:
        from groq import Groq
        _client = Groq(api_key=GROQ_API_KEY, max_retries=0)
    except Exception as exc:                      # pragma: no cover - import/credential shape
        print(f"[copilot] Groq client unavailable, using local answers: {exc}")
        _enabled = False
else:
    print("[copilot] GROQ_API_KEY not set - copilot answers use the local template (this is fine).")

CHANNELS = ("oil_pressure", "oil_temp", "cht", "egt", "engine_rpm", "fuel_flow")
TREND_CHANNELS = ("oil_pressure", "oil_temp", "cht", "egt")
UNITS = {"oil_pressure": "bar", "oil_temp": "C", "cht": "C", "egt": "C", "engine_rpm": "rpm", "fuel_flow": "L/h"}
LABEL = {"oil_pressure": "Oil pressure", "oil_temp": "Oil temperature", "cht": "CHT", "egt": "EGT",
         "engine_rpm": "RPM", "fuel_flow": "Fuel flow"}
# limit key -> (channel, True if the channel must stay ABOVE the limit)
LIMIT_CH = {"cht_limit_c": ("cht", False), "egt_limit_c": ("egt", False),
            "oil_temp_limit_c": ("oil_temp", False), "oil_press_min_bar": ("oil_pressure", True)}

_buf: deque = deque(maxlen=3600)   # 1 Hz samples, one hour


def record(sample: dict) -> None:
    """Append one telemetry sample (only when sample_new: the twin repeats the last one between reads)."""
    if sample.get("sample_new"):
        _buf.append({"t": sample.get("time", 0.0), **{c: sample.get(c) for c in CHANNELS}})


def trend(channel: str, minutes: float) -> Optional[dict]:
    """Change of `channel` against the newest sample at least `minutes` old (else the oldest one)."""
    rows = [r for r in _buf if r.get(channel) is not None]
    if len(rows) < 2:
        return None
    now = rows[-1]
    then = next((r for r in reversed(rows[:-1]) if now["t"] - r["t"] >= minutes * 60), rows[0])
    span = (now["t"] - then["t"]) / 60
    pct = (now[channel] - then[channel]) / then[channel] * 100 if then[channel] else 0.0
    return {"now": round(now[channel], 2), "then": round(then[channel], 2), "pct_change": round(pct, 1),
            "minutes": minutes if span >= minutes else round(span, 1)}


def build_context(telemetry, ai, advisory, limits, forecast) -> dict:
    tele = {c: round(float(telemetry[c]), 2) for c in CHANNELS
            if isinstance((telemetry or {}).get(c), (int, float))}
    margins = {}
    lim = dict(limits)
    # The oil-pressure floor is piecewise (same rule as the twin's margins()): the low floor applies below split rpm.
    if "oil_press_min_low_bar" in lim and tele.get("engine_rpm", float("inf")) < lim.get("oil_press_split_rpm", 0):
        lim["oil_press_min_bar"] = lim["oil_press_min_low_bar"]
    for key, (ch, above) in LIMIT_CH.items():
        if key in lim and ch in tele:
            margins[ch] = round(tele[ch] - lim[key] if above else lim[key] - tele[ch], 2)
    ctx: dict[str, Any] = {"telemetry": tele or None, "limits": dict(limits), "margins_to_limit": margins}
    ai = ai or {}
    if ai.get("status") == "ok":
        modes = ai.get("fault_modes") or {}
        ctx["ai"] = {"faults": [{"name": n, "severity": round(float((modes.get(n) or {}).get("severity", 0) or 0), 2)}
                                for n in ai.get("faults_present") or []],
                     **{k: round(float(ai[k]), 1) for k in ("health_percent", "rul_hours")
                        if isinstance(ai.get(k), (int, float))}}
    if advisory:
        items = advisory.get("items") or []
        ctx["advisory"] = {"severity": advisory.get("severity"), "headline": advisory.get("headline"),
                           "top_action": items[0].get("action") if items else None}
    if forecast:
        ctx["forecast"] = {k: forecast.get(k) for k in ("horizon_s", "recommended_throttle", "lines")}
    ctx["trends"] = {f"{c}_{m}min": t for c in TREND_CHANNELS for m in (10, 40) if (t := trend(c, m))}
    return ctx


def _fmt(x: float) -> str:
    return f"{round(x, 2):g}"


def _faults(ctx: dict) -> str:
    f = [x["name"] for x in (ctx.get("ai") or {}).get("faults", [])]
    return f"Active fault: {', '.join(f)}." if f else ""


def _local(question: str, ctx: dict) -> str:
    tele = ctx.get("telemetry")
    if not tele:
        return "There is no live data yet - start a flight and ask again."
    q, parts = question.lower(), []
    tr = ctx.get("trends", {})

    def line(ch):
        if ch not in tele:
            return ""
        s = f"{LABEL[ch]} is {_fmt(tele[ch])} {UNITS[ch]}"
        t = tr.get(f"{ch}_40min") or tr.get(f"{ch}_10min")
        if t and abs(t["pct_change"]) >= 1:
            s += f", {'down' if t['pct_change'] < 0 else 'up'} {abs(t['pct_change']):.0f}% over {_fmt(t['minutes'])} min"
        m = ctx["margins_to_limit"].get(ch)
        return s + (f", {_fmt(m)} {UNITS[ch]} from its limit." if m is not None else ".")

    if "oil" in q:
        parts = [line("oil_pressure"), line("oil_temp")]
    elif re.search(r"cht|temp|hot", q):
        parts = [line("cht"), line("egt"), line("oil_temp")]
    elif re.search(r"fly|today|safe", q):
        adv = ctx.get("advisory") or {}
        parts = [f"Status: {adv['headline']}." if adv.get("headline") else "", _near(ctx)]
    else:
        adv = ctx.get("advisory") or {}
        parts = [f"{adv['headline']}." if adv.get("headline") else "", _near(ctx)]
    parts.append(_faults(ctx))
    act = (ctx.get("advisory") or {}).get("top_action")
    parts.append(f"Action: {act}" if act else "")
    return " ".join(p for p in parts if p) or "Nothing unusual in the data."


def _near(ctx: dict) -> str:
    m = ctx.get("margins_to_limit") or {}
    if not m:
        return ""
    ch = min(m, key=m.get)
    return f"Closest limit: {LABEL[ch]} with {_fmt(m[ch])} {UNITS[ch]} to spare."


_NUM = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?")


def _numbers(x: Any, out: set) -> set:
    if isinstance(x, bool) or x is None:
        return out
    if isinstance(x, (int, float)):
        for d in (0, 1, 2):
            out.update((round(abs(x), d), round(x, d)))
    elif isinstance(x, str):
        out.update(float(n) for n in _NUM.findall(x))
    elif isinstance(x, dict):
        for k, v in x.items():
            _numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numbers(v, out)
    return out


def _grounded(answer: str, question: str, ctx: dict) -> bool:
    ok = _numbers(ctx, set())
    skip = {float(n) for n in _NUM.findall(question)}
    for n in _NUM.findall(answer):
        v = float(n)
        if v in skip or (v == int(v) and 0 <= v <= 10):
            continue
        if not any(abs(v - o) < 1e-9 for o in ok):
            return False
    return True


SYSTEM = ("You are the engine copilot for a UAV Rotax engine digital twin. Answer the pilot in plain pilot "
          "language, at most 4 sentences. Use ONLY numbers present in the JSON context; if something is not "
          "there say 'not in the data'. End with exactly one recommended action.")


def _groq(question: str, ctx: dict) -> Optional[str]:
    if _client is None:
        return None
    try:
        r = _client.chat.completions.create(
            model=GROQ_MODEL, temperature=0.2, timeout=8,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Context:\n{json.dumps(ctx)}\n\nQuestion: {question}"}])
        return (r.choices[0].message.content or "").strip() or None
    except Exception as exc:
        print(f"[copilot] Groq failed, using local answer: {exc}")
        return None


def ask(question: str, context: dict) -> dict:
    text = _groq(question, context) if context.get("telemetry") else None
    if text and _grounded(text, question, context):
        return {"answer": text, "source": "groq", "context": context}
    return {"answer": _local(question, context), "source": "local", "context": context}
