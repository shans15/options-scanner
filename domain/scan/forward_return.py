"""Signed % forward move of the underlying over a horizon. Pure."""
from __future__ import annotations

from typing import Optional

import pandas as pd


def forward_move_pct(bars_5m: pd.DataFrame, entry_ts: pd.Timestamp,
                     horizon_min: int = 60) -> Optional[float]:
    if bars_5m is None or len(bars_5m) == 0:
        return None
    idx = bars_5m.index
    entry_ts = pd.Timestamp(entry_ts)
    if idx.tz is not None and entry_ts.tz is None:
        entry_ts = entry_ts.tz_localize(idx.tz)
    day = entry_ts.normalize()
    session = bars_5m[idx.normalize() == day]
    if len(session) == 0:
        return None
    at_entry = session[session.index <= entry_ts]
    if len(at_entry) == 0:
        return None
    entry_price = float(at_entry["close"].iloc[-1])
    target_ts = entry_ts + pd.Timedelta(minutes=horizon_min)
    fwd = session[session.index <= target_ts]
    if len(fwd) == 0 or fwd.index[-1] <= at_entry.index[-1]:
        return None
    exit_price = float(fwd["close"].iloc[-1])
    if entry_price <= 0:
        return None
    return (exit_price - entry_price) / entry_price * 100.0
