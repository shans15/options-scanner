"""RSI(14) on daily closes for the swing MR scanner.

Uses the identical Wilder-smoothed RSI math as domain.mr.rsi but on
daily bars without any resampling step.

Score and direction mapping:
    RSI >= 80 or <= 20  → 10
    RSI 75-80 or 20-25  → 7-10 (linear)
    RSI 65-75 or 25-35  → 5-7  (linear)
    RSI 35-65           → 0-5  (linear, by distance from 50)

Direction:
    RSI > 65 → FADE_UP   (overbought, expect mean reversion down)
    RSI < 35 → FADE_DOWN (oversold, expect mean reversion up)
    else     → NONE
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from domain.mr_daily.types import DailyRsiFactor, Direction


def compute_rsi_daily(closes: pd.Series, period: int = 14) -> Optional[float]:
    """Wilder-smoothed RSI on daily closes.

    Identical math to domain.mr.rsi.compute_rsi — just operates on daily bars
    with no resampling step.  Returns None if fewer than period+1 closes.
    """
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


def _map_rsi_to_score(rsi: float) -> tuple:
    """Return (score, direction) from an RSI value.

    Mirrors domain.mr.rsi._map_rsi_to_score so both systems share the same
    scoring intuition.
    """
    if rsi >= 80.0 or rsi <= 20.0:
        score = 10.0
    elif rsi >= 75.0 or rsi <= 25.0:
        score = 7.0 + 3.0 * (abs(rsi - 50.0) - 25.0) / 5.0
    elif rsi >= 65.0 or rsi <= 35.0:
        score = 5.0 + 2.0 * (abs(rsi - 50.0) - 15.0) / 10.0
    else:
        score = max(0.0, (abs(rsi - 50.0) / 15.0) * 5.0)

    if rsi > 65.0:
        direction: Direction = 'FADE_UP'
    elif rsi < 35.0:
        direction = 'FADE_DOWN'
    else:
        direction = 'NONE'

    return float(score), direction


def daily_rsi_factor(closes: pd.Series, period: int = 14) -> DailyRsiFactor:
    """Build a DailyRsiFactor from a daily close series.

    Falls back to neutral (RSI=50, score=0, NONE) when insufficient data.
    """
    rsi = compute_rsi_daily(closes, period=period)
    if rsi is None:
        return DailyRsiFactor(rsi=50.0, score=0.0, direction='NONE')
    score, direction = _map_rsi_to_score(rsi)
    return DailyRsiFactor(rsi=rsi, score=score, direction=direction)
