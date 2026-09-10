"""Relative volume (RVOL) at a time-of-day: today's cumulative session volume
vs the trailing median of the same open->same-time cumulative. Pure."""
from __future__ import annotations

from typing import Optional

import pandas as pd


def _cum_to_time(day_bars: pd.DataFrame, hhmm: tuple) -> float:
    """Cumulative volume of `day_bars` up to and including the (hour, minute) of day."""
    h, m = hhmm
    mask = [(ts.hour, ts.minute) <= (h, m) for ts in day_bars.index]
    return float(day_bars.loc[mask, "volume"].sum())


def rvol_at(bars_5m: pd.DataFrame, as_of: pd.Timestamp,
            lookback_days: int = 20) -> Optional[float]:
    if bars_5m is None or len(bars_5m) == 0:
        return None
    idx = bars_5m.index
    day = pd.Timestamp(as_of).tz_convert(idx.tz) if idx.tz else pd.Timestamp(as_of)
    hhmm = (day.hour, day.minute)
    dates = idx.normalize()
    today = day.normalize()

    today_bars = bars_5m[dates == today]
    if len(today_bars) == 0:
        return None
    today_cum = _cum_to_time(today_bars, hhmm)
    if today_cum <= 0.0:
        return None

    prior_days = sorted({d for d in dates[dates < today]})
    prior_days = prior_days[-lookback_days:]
    if len(prior_days) < 10:
        return None
    cums = []
    for d in prior_days:
        db = bars_5m[dates == d]
        c = _cum_to_time(db, hhmm)
        if c > 0:
            cums.append(c)
    if len(cums) < 10:
        return None
    med = float(pd.Series(cums).median())
    return (today_cum / med) if med > 0 else None


def rvol_curve(bars_5m: pd.DataFrame, as_of: pd.Timestamp,
               lookback_days: int = 20) -> list:
    """Per-5min-slot today-vs-normal cumulative-volume curve up to `as_of`.

    Returns a list of dicts (one per today slot up to as_of):
        {time, today_cum, median_cum, p25, p75, ratio}
    where median/p25/p75 are across the prior `lookback_days` sessions'
    cumulative-to-same-time-of-day. Empty list if < 10 prior sessions.
    """
    if bars_5m is None or len(bars_5m) == 0:
        return []
    idx = bars_5m.index
    day = pd.Timestamp(as_of).tz_convert(idx.tz) if idx.tz else pd.Timestamp(as_of)
    dates = idx.normalize()
    today = day.normalize()

    today_bars = bars_5m[(dates == today) & (idx <= day)]
    if len(today_bars) == 0:
        return []
    prior_days = sorted({d for d in dates[dates < today]})[-lookback_days:]
    if len(prior_days) < 10:
        return []
    prior_frames = {d: bars_5m[dates == d] for d in prior_days}

    curve = []
    for ts in today_bars.index:
        hhmm = (ts.hour, ts.minute)
        today_cum = _cum_to_time(today_bars, hhmm)
        cums = [_cum_to_time(prior_frames[d], hhmm) for d in prior_days]
        cums = [c for c in cums if c > 0]
        if not cums:
            continue
        ser = pd.Series(cums)
        med = float(ser.median())
        curve.append({
            "time": ts.strftime("%H:%M"),
            "today_cum": round(today_cum, 1),
            "median_cum": round(med, 1),
            "p25": round(float(ser.quantile(0.25)), 1),
            "p75": round(float(ser.quantile(0.75)), 1),
            "ratio": round(today_cum / med, 2) if med > 0 else None,
        })
    return curve
