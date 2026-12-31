from __future__ import annotations
import pandas as pd


def rs_series(sec_closes, spy_closes) -> pd.Series:
    sec, spy = sec_closes.align(spy_closes, join="inner")
    spy = spy.replace(0.0, pd.NA)
    return (sec / spy * 100.0).dropna()


def rs_ratio(sec_closes, spy_closes, lookback: int = 63) -> float | None:
    rs = rs_series(sec_closes, spy_closes)
    if len(rs) <= lookback:
        return None
    window = rs.iloc[-lookback:]
    mean = float(window.mean())
    if mean == 0.0:
        return None
    return float(rs.iloc[-1]) / mean * 100.0


def rs_momentum(sec_closes, spy_closes, mom_window: int = 10) -> float | None:
    rs = rs_series(sec_closes, spy_closes)
    if len(rs) <= mom_window:
        return None
    prev = float(rs.iloc[-1 - mom_window])
    if prev == 0.0:
        return None
    return (float(rs.iloc[-1]) / prev - 1.0) * 100.0


def quadrant(ratio, momentum) -> str:
    if ratio is None or momentum is None:
        return "UNKNOWN"
    if ratio >= 100.0:
        return "LEADING" if momentum >= 0.0 else "WEAKENING"
    return "IMPROVING" if momentum >= 0.0 else "LAGGING"


def rotation_score(ratio, momentum) -> float | None:
    if ratio is None or momentum is None:
        return None
    return (ratio - 100.0) + momentum
