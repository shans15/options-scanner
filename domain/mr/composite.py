"""Weighted 3-factor composite score for MR signal strength.

Weights (from spec):
    VWAP z-score        0.30
    Intraday RSI        0.30
    GEX regime          0.40   (highest — regime dominates MR viability)
"""
from __future__ import annotations

from domain.mr.types import (
    VwapFactor, RsiFactor, GexRegimeFactor, CompositeScore,
)


_W_VWAP = 0.30
_W_RSI = 0.30
_W_GEX = 0.40


def composite_score(
    vwap: VwapFactor,
    rsi: RsiFactor,
    gex: GexRegimeFactor,
) -> CompositeScore:
    """Combine factors into a 0-100 composite."""
    weighted = (
        _W_VWAP * vwap.score
        + _W_RSI * rsi.score
        + _W_GEX * gex.score
    )
    return CompositeScore(
        vwap_score=vwap.score,
        rsi_score=rsi.score,
        gex_score=gex.score,
        composite=weighted * 10.0,   # scale 0-10 → 0-100
    )
