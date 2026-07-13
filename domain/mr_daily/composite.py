"""Weighted 3-factor composite score for swing MR signal strength.

Initial weights (tunable):
    Bollinger BB z-score    0.35
    Daily RSI               0.25
    GEX regime              0.40   (same as intraday — regime dominates)

Trend guard is applied as a penalty AFTER weighting:
    composite = max(0, raw_composite - trend.penalty)
A trend.penalty of 100 zeroes out the composite regardless of factor scores.
"""
from __future__ import annotations

from domain.mr_daily.types import (
    BollingerFactor, DailyRsiFactor, TrendGuardFactor, SwingComposite,
)

# Forward-compat: GexRegimeFactor lives in domain.mr.types
# We accept it as `object` in the signature to avoid a hard circular dep
# at import time (the type annotation is enough for callers).


_W_BB = 0.35
_W_RSI = 0.25
_W_GEX = 0.40


def swing_composite_score(
    bb: BollingerFactor,
    rsi: DailyRsiFactor,
    gex: object,               # GexRegimeFactor from domain.mr.types
    trend: TrendGuardFactor,
) -> SwingComposite:
    """Combine factors into a 0-100 composite with trend penalty applied."""
    gex_score = float(getattr(gex, 'score', 0.0))

    weighted = (
        _W_BB * bb.score
        + _W_RSI * rsi.score
        + _W_GEX * gex_score
    )
    raw_composite = weighted * 10.0          # scale 0-10 → 0-100
    composite = max(0.0, raw_composite - trend.penalty)

    return SwingComposite(
        bb_score=bb.score,
        rsi_score=rsi.score,
        gex_score=gex_score,
        raw_composite=raw_composite,
        trend_penalty=trend.penalty,
        composite=composite,
    )
