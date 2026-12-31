"""Intraday RSI factor. Uses Wilder's smoothing on 15-min bars resampled
from 5-min input."""
from __future__ import annotations
from typing import Optional

import pandas as pd

from domain.mr.types import RsiFactor


def resample_to_15m(bars_5m: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 5-min OHLCV to 15-min bars.

    First bar of each 15-min bucket contributes open + high/low/close/volume
    aggregations following standard OHLCV resample rules.
    """
    if bars_5m is None or len(bars_5m) == 0:
        return bars_5m
    return bars_5m.resample('15min').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum',
    }).dropna()


def compute_rsi(closes: pd.Series, period: int = 14) -> Optional[float]:
    """Wilder-smoothed RSI over `period` bars. Returns the most recent
    RSI value, or None if not enough data (need period+1 closes)."""
    if closes is None or len(closes) < period + 1:
        return None
    diff = closes.diff().dropna()
    gains = diff.clip(lower=0.0)
    losses = -diff.clip(upper=0.0)
    # Wilder smoothing: exponential moving average with alpha = 1/period
    avg_gain = gains.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, adjust=False).mean()
    if avg_loss.iloc[-1] == 0.0:
        return 100.0
    rs = avg_gain.iloc[-1] / avg_loss.iloc[-1]
    return float(100.0 - (100.0 / (1.0 + rs)))


def _map_rsi_to_score(rsi: float) -> tuple[float, str]:
    """Return (score, direction) from an RSI value.
    Extreme -> 10, moderate -> 5-9, neutral -> 0-5."""
    if rsi >= 80.0 or rsi <= 20.0:
        score = 10.0
    elif rsi >= 75.0 or rsi <= 25.0:
        score = 7.0 + 3.0 * (abs(rsi - 50.0) - 25.0) / 5.0
    elif rsi >= 65.0 or rsi <= 35.0:
        score = 5.0 + 2.0 * (abs(rsi - 50.0) - 15.0) / 10.0
    else:
        score = max(0.0, (abs(rsi - 50.0) / 15.0) * 5.0)

    if rsi > 65.0:
        direction = 'FADE_UP'
    elif rsi < 35.0:
        direction = 'FADE_DOWN'
    else:
        direction = 'NONE'
    return score, direction


def rsi_factor(bars_5m: pd.DataFrame, period: int = 14) -> RsiFactor:
    """Build an RsiFactor from 5-min bars by resampling to 15-min."""
    bars_15m = resample_to_15m(bars_5m)
    if bars_15m is None or len(bars_15m) < period + 1:
        return RsiFactor(rsi=50.0, score=0.0, direction='NONE')
    rsi = compute_rsi(bars_15m['close'], period=period)
    if rsi is None:
        return RsiFactor(rsi=50.0, score=0.0, direction='NONE')
    score, direction = _map_rsi_to_score(rsi)
    return RsiFactor(rsi=rsi, score=score, direction=direction)
