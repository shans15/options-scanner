"""Grade a swing composite score and reconcile factor directions.

Thresholds:
    >= 75  → HIGH_SWING
    60-74  → MEDIUM_SWING
    < 60   → NO_SWING

Direction reconciliation uses Bollinger + RSI (same mode logic as intraday):
    both agree     → use it
    both disagree  → NONE
    one is NONE    → use the other
    both NONE      → NONE
"""
from __future__ import annotations

from domain.mr_daily.types import (
    SwingGrade, Direction, BollingerFactor, DailyRsiFactor,
)


def grade_swing(composite: float) -> SwingGrade:
    """Map a 0-100 composite to a swing grade."""
    if composite >= 75.0:
        return 'HIGH_SWING'
    if composite >= 60.0:
        return 'MEDIUM_SWING'
    return 'NO_SWING'


def resolve_direction_daily(
    bb: BollingerFactor,
    rsi: DailyRsiFactor,
) -> Direction:
    """Direction is the mode of Bollinger and RSI directions.

    Rules (identical to intraday resolve_direction logic):
      - Both agree   → use that direction.
      - Disagree (FADE_UP vs FADE_DOWN) → NONE.
      - One NONE     → use the other.
      - Both NONE    → NONE.
    """
    db, dr = bb.direction, rsi.direction

    if db == 'NONE' and dr == 'NONE':
        return 'NONE'
    if db == 'NONE':
        return dr
    if dr == 'NONE':
        return db
    if db == dr:
        return db
    return 'NONE'
