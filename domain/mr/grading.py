"""Grade a composite score into a bucket and reconcile factor directions.

Thresholds (spec):
    >= 75  → HIGH_MR
    60-74  → MEDIUM_MR
    < 60   → NO_MR
"""
from __future__ import annotations

from domain.mr.types import (
    MrGrade, Direction,
    VwapFactor, RsiFactor, GexRegimeFactor,
)


def grade_signal(composite: float) -> MrGrade:
    if composite >= 75.0:
        return 'HIGH_MR'
    if composite >= 60.0:
        return 'MEDIUM_MR'
    return 'NO_MR'


def resolve_direction(
    vwap: VwapFactor,
    rsi: RsiFactor,
    gex: GexRegimeFactor,       # unused today but kept for signature stability
) -> Direction:
    """Direction is the mode of VWAP and RSI directions.

    Rules:
      - If they agree, use that direction.
      - If they disagree (one FADE_UP, one FADE_DOWN), return NONE.
      - If one is NONE, use the other.
      - If both NONE, return NONE.
    """
    del gex   # explicitly unused
    dv, dr = vwap.direction, rsi.direction
    if dv == 'NONE' and dr == 'NONE':
        return 'NONE'
    if dv == 'NONE':
        return dr
    if dr == 'NONE':
        return dv
    if dv == dr:
        return dv
    return 'NONE'
