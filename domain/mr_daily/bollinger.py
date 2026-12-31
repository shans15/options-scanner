"""20-day Bollinger Band factor for daily swing MR scanner.

Score mapping (by |bb_z|):
    >= 2.5          → 10
    2.0 – 2.5       → 7 + 3 * (|z| - 2.0) / 0.5   (linear 7→10)
    1.5 – 2.0       → 5 + 2 * (|z| - 1.5) / 0.5   (linear 5→7)
    0.0 – 1.5       → 0 + 5 * |z| / 1.5             (linear 0→5)

Direction:
    bb_z > 0  → FADE_UP   (spot above MA, expect reversion down)
    bb_z < 0  → FADE_DOWN (spot below MA, expect reversion up)
    bb_z == 0 → NONE
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from domain.mr_daily.types import BollingerFactor, Direction


def compute_20d_ma(closes: pd.Series) -> Optional[float]:
    """Return the last 20-day moving average.  None if fewer than 20 bars."""
    if closes is None or len(closes) < 20:
        return None
    return float(closes.iloc[-20:].mean())


def compute_20d_stddev(closes: pd.Series) -> Optional[float]:
    """Population stddev over the last 20 closes.  None if fewer than 20 bars.

    Uses ddof=0 (population stddev) to match classic Bollinger Band convention.
    """
    if closes is None or len(closes) < 20:
        return None
    std = float(closes.iloc[-20:].std(ddof=0))
    return std


def bb_z_score(closes: pd.Series, spot: float) -> Optional[float]:
    """(spot - ma_20) / stddev_20.  None if stddev is zero or data insufficient."""
    ma = compute_20d_ma(closes)
    std = compute_20d_stddev(closes)
    if ma is None or std is None:
        return None
    if std == 0.0:
        return None
    return (spot - ma) / std


def _map_z_to_score(abs_z: float) -> float:
    """Map |bb_z| to 0-10 score with piecewise linear interpolation."""
    if abs_z >= 2.5:
        return 10.0
    if abs_z >= 2.0:
        # 2.0 → 7, 2.5 → 10
        return 7.0 + 3.0 * (abs_z - 2.0) / 0.5
    if abs_z >= 1.5:
        # 1.5 → 5, 2.0 → 7
        return 5.0 + 2.0 * (abs_z - 1.5) / 0.5
    # 0 → 0, 1.5 → 5
    return 5.0 * abs_z / 1.5


def bollinger_factor(closes: pd.Series, spot: float) -> BollingerFactor:
    """Build a BollingerFactor from a daily close series and the current spot.

    Falls back to zero-score / NONE direction when data is insufficient.
    """
    ma = compute_20d_ma(closes)
    std = compute_20d_stddev(closes)

    if ma is None or std is None:
        return BollingerFactor(
            ma_20=float('nan'), stddev_20=float('nan'),
            bb_z=0.0, score=0.0, direction='NONE',
        )

    if std == 0.0:
        return BollingerFactor(
            ma_20=ma, stddev_20=std,
            bb_z=0.0, score=0.0, direction='NONE',
        )

    z = (spot - ma) / std
    abs_z = abs(z)
    score = _map_z_to_score(abs_z)

    if z > 0:
        direction: Direction = 'FADE_UP'
    elif z < 0:
        direction = 'FADE_DOWN'
    else:
        direction = 'NONE'

    return BollingerFactor(
        ma_20=ma, stddev_20=std,
        bb_z=z, score=score, direction=direction,
    )
