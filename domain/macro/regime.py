from __future__ import annotations
import pandas as pd


def level_percentile(series) -> float | None:
    if series is None or len(series) == 0:
        return None
    cur = float(series.iloc[-1])
    n = len(series)
    below = sum(1 for x in series.values if x <= cur)
    return below / n * 100.0


def trend_signal(series, lookback: int = 6) -> str:
    if series is None or len(series) < 2:
        return "FLAT"
    recent = series.iloc[-min(lookback, len(series)):]
    first = float(recent.iloc[0])
    chg = float(recent.iloc[-1]) - first
    pct = chg / (abs(first) or 1.0)
    if pct > 0.02:
        return "RISING"
    if pct < -0.02:
        return "FALLING"
    return "FLAT"


def indicator_signal(kind: str, value, polarity: str) -> str:
    if kind == "level_pct":
        if value is None:
            return "NEUTRAL"
        hi, lo = value >= 80, value <= 20
        if polarity == "high_risk_off":
            return "RISK_OFF" if hi else "RISK_ON" if lo else "NEUTRAL"
        return "RISK_ON" if hi else "RISK_OFF" if lo else "NEUTRAL"
    # trend
    if value == "FLAT" or value is None:
        return "NEUTRAL"
    rising = value == "RISING"
    if polarity == "high_risk_off":
        return "RISK_OFF" if rising else "RISK_ON"
    return "RISK_ON" if rising else "RISK_OFF"


_MAP = {"RISK_ON": 0.0, "NEUTRAL": 50.0, "RISK_OFF": 100.0}


def family_score(signals) -> float | None:
    vals = [s for s in signals if s in _MAP]
    if not vals:
        return None
    return sum(_MAP[s] for s in vals) / len(vals)


def band(score) -> str:
    if score is None:
        return "UNKNOWN"
    if score >= 66:
        return "HIGH"
    if score <= 33:
        return "LOW"
    return "MID"


def combine(valuation_score, cycle_score) -> dict:
    val, cyc = band(valuation_score), band(cycle_score)
    val_label = {"HIGH": "Expensive", "MID": "Fair", "LOW": "Cheap", "UNKNOWN": "Valuation n/a"}[val]
    cyc_label = {"HIGH": "Contracting", "MID": "Neutral", "LOW": "Expanding", "UNKNOWN": "Cycle n/a"}[cyc]
    if cyc == "HIGH":
        posture = "Defensive" if val == "HIGH" else "Cautious"
    elif cyc == "LOW":
        posture = "Risk-On but fragile" if val == "HIGH" else "Risk-On"
    else:
        posture = "Neutral-Cautious" if val == "HIGH" else "Neutral"
    return {"valuation_band": val, "cycle_band": cyc,
            "headline": f"{val_label} + {cyc_label}", "posture": posture}
