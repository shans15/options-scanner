"""Market sentiment for a trade date: SPX/VIX backdrop + daily instrument posture.

Pure functions; the caller supplies daily-close Series (tz-naive DatetimeIndex).
No GEX / Unusual Whales — Schwab data only.
"""
from __future__ import annotations

from datetime import date
from typing import Dict

import pandas as pd


def _closes_through(series: pd.Series, as_of: date) -> pd.Series:
    # Only date-slice when the index is genuinely datetime. Some fallback feeds
    # return a positional (Range) index; there we can't align to the trade date,
    # so we use the full series (best-effort) rather than raise.
    if isinstance(series.index, pd.DatetimeIndex):
        ts = pd.Timestamp(as_of) + pd.Timedelta(days=1)
        return series[series.index < ts].dropna()
    return series.dropna()


def _sma(series: pd.Series, n: int) -> float:
    if len(series) < n:
        return float("nan")
    return float(series.tail(n).mean())


def _rsi_last(closes: pd.Series, period: int = 14) -> float:
    if len(closes) < period + 1:
        return float("nan")
    diff = closes.diff().dropna()
    gain = diff.clip(lower=0.0)
    loss = -diff.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1]
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean().iloc[-1]
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100.0 - 100.0 / (1.0 + rs))


def _trend(closes: pd.Series) -> str:
    if len(closes) < 50:
        return "UNKNOWN"
    last = float(closes.iloc[-1])
    s20, s50 = _sma(closes, 20), _sma(closes, 50)
    if last > s20 and last > s50:
        return "UP"
    if last < s20 and last < s50:
        return "DOWN"
    return "FLAT"


def _vix_level(v: float) -> str:
    if v < 15.0:
        return "CALM"
    if v < 20.0:
        return "NORMAL"
    if v < 28.0:
        return "ELEVATED"
    return "STRESSED"


def market_backdrop(spx_close: pd.Series, vix_close: pd.Series, as_of: date) -> Dict:
    spx = _closes_through(spx_close, as_of)
    vix = _closes_through(vix_close, as_of)
    spx_trend = _trend(spx)
    if len(vix) == 0:
        return {"spx_trend": spx_trend, "vix_level": "UNKNOWN",
                "vix_rising": False, "regime": "NEUTRAL"}
    vix_last = float(vix.iloc[-1])
    level = _vix_level(vix_last)
    rising = len(vix) >= 6 and vix_last > float(vix.iloc[-6])
    if spx_trend == "UP" and level in ("CALM", "NORMAL") and not rising:
        regime = "RISK_ON"
    elif spx_trend == "DOWN" and (level in ("ELEVATED", "STRESSED") or rising):
        regime = "RISK_OFF"
    else:
        regime = "NEUTRAL"
    return {"spx_trend": spx_trend, "vix_level": level,
            "vix_rising": rising, "regime": regime}


def daily_posture(underlying_close: pd.Series, as_of: date) -> Dict:
    closes = _closes_through(underlying_close, as_of)
    trend = _trend(closes)
    rsi = _rsi_last(closes)
    if rsi != rsi:  # NaN
        bucket = "UNKNOWN"
    elif rsi < 30.0:
        bucket = "OVERSOLD"
    elif rsi > 70.0:
        bucket = "OVERBOUGHT"
    else:
        bucket = "NEUTRAL"
    return {"trend": trend, "rsi_bucket": bucket, "resolution": "daily"}
