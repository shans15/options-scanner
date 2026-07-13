"""Rolling VWAP and z-score of spot vs VWAP.

VWAP is cumulative volume-weighted average of typical price
(high+low+close)/3 across all bars supplied. Stddev is computed over
the most recent `window` bars for z-score normalisation.
"""
from __future__ import annotations
from typing import Optional
import math

import pandas as pd

from domain.mr.types import VwapFactor


def _typical_price(bars: pd.DataFrame) -> pd.Series:
    return (bars['high'] + bars['low'] + bars['close']) / 3.0


def compute_vwap(bars: pd.DataFrame) -> Optional[float]:
    """Cumulative VWAP over all supplied bars. Returns None if empty
    or if total volume is zero."""
    if bars is None or len(bars) == 0:
        return None
    tp = _typical_price(bars)
    vol = bars['volume']
    total_vol = float(vol.sum())
    if total_vol <= 0.0:
        return None
    return float((tp * vol).sum() / total_vol)


def vwap_z_score(
    bars: pd.DataFrame,
    spot: float,
    window: int = 30,
) -> Optional[float]:
    """Return (spot - vwap) / stddev, where stddev is over the most
    recent `window` bars' typical prices. Returns None if fewer than
    `window` bars or if stddev is zero."""
    if bars is None or len(bars) < window:
        return None
    vwap = compute_vwap(bars)
    if vwap is None:
        return None
    tp = _typical_price(bars.tail(window))
    stddev = float(tp.std(ddof=0))
    if stddev <= 0.0 or not math.isfinite(stddev):
        return None
    return (float(spot) - vwap) / stddev


def _map_abs_z_to_score(abs_z: float) -> float:
    """|z| >= 3.0 → 10, |z| 2.0-3.0 → 7-9, |z| 1.5-2.0 → 5-7, < 1.5 → 0-5."""
    if abs_z >= 3.0:
        return 10.0
    if abs_z >= 2.0:
        # 2.0 → 7, 3.0 → 9  (linear in that band; 10 reserved for >=3.0)
        return 7.0 + 2.0 * (abs_z - 2.0)
    if abs_z >= 1.5:
        # 1.5 → 5, 2.0 → 7
        return 5.0 + 4.0 * (abs_z - 1.5)
    # 0.0 → 0, 1.5 → 5
    return (abs_z / 1.5) * 5.0


def vwap_factor(
    bars: pd.DataFrame,
    spot: float,
    window: int = 30,
) -> VwapFactor:
    """Build a VwapFactor with score and direction.

    Direction:  z > 0 → FADE_UP (spot above VWAP, expect pull-back)
                z < 0 → FADE_DOWN
                z == 0 or None → NONE
    """
    z = vwap_z_score(bars, spot, window=window)
    if z is None:
        return VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    abs_z = abs(z)
    score = _map_abs_z_to_score(abs_z)
    if z > 0.0:
        direction = 'FADE_UP'
    elif z < 0.0:
        direction = 'FADE_DOWN'
    else:
        direction = 'NONE'
    return VwapFactor(z_score=z, score=score, direction=direction)
