"""ATR(14) helper for daily bars — used by the swing orchestrator for stops.

True Range per bar: max(high-low, |high-prev_close|, |low-prev_close|)
Wilder smoothing (same alpha=1/period as RSI) over 14 periods.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd


def compute_atr(bars: pd.DataFrame, period: int = 14) -> Optional[float]:
    """Wilder-smoothed ATR over `period` daily bars.

    Parameters
    ----------
    bars:
        DataFrame with columns 'high', 'low', 'close' (at minimum).
    period:
        ATR smoothing period (default 14).

    Returns
    -------
    Most-recent ATR value, or None if fewer than period+1 rows.
    """
    if bars is None or len(bars) < period + 1:
        return None

    high = bars['high'].astype(float)
    low = bars['low'].astype(float)
    close = bars['close'].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # Drop the first NaN row (no previous close for bar 0)
    tr = tr.iloc[1:]

    if len(tr) < period:
        return None

    atr_series = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    return float(atr_series.iloc[-1])
