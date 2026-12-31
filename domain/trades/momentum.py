"""Momentum-quality read at a trade's entry: direction + location + volume.

The design point: a with-trend signal that is already EXTENDED is a late/chase
entry, so `location` gates the score as hard as `direction`. Pure; OHLCV in,
MomentumRead out. Index products carry no volume — the caller passes a SPY
volume proxy (volume_source="SPY_proxy") or "none"; vwap_z is only computed for
native volume.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from domain.mr.vwap import vwap_z_score


@dataclass(frozen=True)
class MomentumRead:
    direction: str        # UP | DOWN | FLAT
    location: str         # PULLBACK | TRENDING | EXTENDED
    vwap_z: Optional[float]
    atr_dist: float       # signed (spot - EMA21) / ATR14
    volume_state: str     # EXPANDING | NORMAL | THIN | CLIMAX | NA
    volume_source: str    # native | SPY_proxy | none
    with_trade: bool
    score: float          # 0-100
    label: str            # GO_WITH_TREND | OK_PULLBACK | LATE_EXTENDED | COUNTER_TREND | CHOP_NO_EDGE


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _atr14(high: pd.Series, low: pd.Series, close: pd.Series) -> float:
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1.0 / 14, adjust=False).mean().iloc[-1])


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def momentum_read(bars: pd.DataFrame, spot: float, structure: str,
                  volume_source: str = "native") -> Optional[MomentumRead]:
    if bars is None or len(bars) < 21:
        return None
    close = bars["close"].astype(float)
    ema8, ema21 = _ema(close, 8), _ema(close, 21)
    slope = float(ema8.iloc[-1] - ema8.iloc[-7]) if len(ema8) >= 7 else 0.0
    if ema8.iloc[-1] > ema21.iloc[-1] and slope > 0:
        direction = "UP"
    elif ema8.iloc[-1] < ema21.iloc[-1] and slope < 0:
        direction = "DOWN"
    else:
        direction = "FLAT"

    atr = _atr14(bars["high"].astype(float), bars["low"].astype(float), close)
    atr_dist = (spot - float(ema21.iloc[-1])) / atr if atr > 0 else 0.0
    dir_ext = atr_dist if direction == "UP" else -atr_dist if direction == "DOWN" else abs(atr_dist)

    vwap_z = vwap_z_score(bars, spot, window=30) if volume_source == "native" else None

    extended = dir_ext >= 2.0 or (vwap_z is not None and abs(vwap_z) >= 2.0)
    if direction == "FLAT":
        location = "TRENDING"
    elif extended:
        location = "EXTENDED"
    elif dir_ext <= 0.5:
        location = "PULLBACK"
    else:
        location = "TRENDING"

    # volume
    if volume_source == "none" or float(bars["volume"].sum()) <= 0.0:
        volume_state = "NA"
    else:
        vol = bars["volume"].astype(float)
        med = float(vol.tail(20).median()) or float(vol.median())
        rvol = (float(vol.iloc[-1]) / med) if med > 0 else 1.0
        if rvol >= 3.0:
            volume_state = "CLIMAX"
        elif rvol >= 1.2:
            volume_state = "EXPANDING"
        elif rvol < 0.7:
            volume_state = "THIN"
        else:
            volume_state = "NORMAL"

    s = (structure or "").upper()
    is_call, is_put = "CALL" in s, "PUT" in s
    with_trade = (is_call and direction == "UP") or (is_put and direction == "DOWN")

    # score
    if direction == "FLAT":
        base = 40.0
    elif with_trade:
        base = 70.0
    else:
        base = 25.0
    base += {"PULLBACK": 15.0, "TRENDING": 5.0, "EXTENDED": -30.0}[location]
    base += {"EXPANDING": 10.0, "NORMAL": 0.0, "THIN": -10.0,
             "CLIMAX": -20.0, "NA": 0.0}[volume_state]
    score = round(_clamp(base), 1)

    if direction == "FLAT":
        label = "CHOP_NO_EDGE"
    elif not with_trade:
        label = "COUNTER_TREND"
    elif location == "EXTENDED":
        label = "LATE_EXTENDED"
    elif location == "PULLBACK":
        label = "OK_PULLBACK"
    else:
        label = "GO_WITH_TREND"

    return MomentumRead(direction, location, vwap_z, round(atr_dist, 2),
                        volume_state, volume_source, with_trade, score, label)
