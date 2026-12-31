"""Directional velocity: ATR-normalized price move over the last k bars.

velocity = (close_now - close_{k bars ago}) / ATR(atr_period)
Sign = direction; |value| = speed in ATRs over the k-bar window. Pure.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1])


def velocity(bars_5m: pd.DataFrame, k: int = 6, atr_period: int = 14) -> Optional[float]:
    if bars_5m is None or len(bars_5m) < k + atr_period + 1:
        return None
    close = bars_5m["close"].astype(float)
    atr = _atr(bars_5m["high"].astype(float), bars_5m["low"].astype(float), close, atr_period)
    if atr <= 0:
        return None
    move = float(close.iloc[-1] - close.iloc[-(k + 1)])
    return move / atr
