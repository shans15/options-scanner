"""50-day trend guard for the swing MR scanner.

A strong sustained directional trend makes mean-reversion setups dangerous
(you would be fading a breakout).  This module detects such trends using a
linear least-squares fit to 50 daily log-close values and returns a hard-
block penalty when the slope exceeds the configured threshold.

Default threshold: 0.50% per day ≈ 12.5% per month ≈ strong sustained trend.
(Tuned up from 0.30% after backtest showed too many defensibly-trending
mega-caps were fully blocked, leaving only 13 signals in 400 days.)

Blocking mechanic:
    composite = max(0, raw_composite - penalty)
    penalty = 100 when blocking → zeroes out composite → NO_SWING
    penalty = 0   when not blocking → composite unchanged
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from domain.mr_daily.types import TrendGuardFactor


def trend_slope_50d(closes: pd.Series) -> Optional[float]:
    """% per day from a linear least-squares fit to the last 50 log-close values.

    Returns None if fewer than 50 bars.
    A positive slope means prices are trending up; negative means down.
    """
    if closes is None or len(closes) < 50:
        return None

    log_c = np.log(closes.iloc[-50:].values.astype(float))
    x = np.arange(len(log_c), dtype=float)

    # Least-squares: log_c ≈ a + b*x, b is slope in log-units per day
    coeffs = np.polyfit(x, log_c, 1)
    slope_log = float(coeffs[0])          # log-units per day
    slope_pct = slope_log * 100.0         # % per day (approx for small slopes)
    return slope_pct


def trend_guard(
    closes: pd.Series,
    slope_threshold_pct_per_day: float = 0.50,
) -> TrendGuardFactor:
    """Evaluate whether the 50-day trend is strong enough to block signals.

    Parameters
    ----------
    closes:
        Daily close series, oldest first.
    slope_threshold_pct_per_day:
        If |slope| exceeds this (in % per day), set is_blocking=True.
        Default 0.50% ≈ ~12.5% per month.

    Returns
    -------
    TrendGuardFactor with penalty=100 when blocking, 0 otherwise.
    """
    slope = trend_slope_50d(closes)

    if slope is None:
        # Insufficient history — allow the signal (benefit of the doubt)
        return TrendGuardFactor(
            slope_pct_per_day=0.0,
            is_blocking=False,
            penalty=0.0,
        )

    is_blocking = abs(slope) > slope_threshold_pct_per_day
    penalty = 100.0 if is_blocking else 0.0

    return TrendGuardFactor(
        slope_pct_per_day=slope,
        is_blocking=is_blocking,
        penalty=penalty,
    )
