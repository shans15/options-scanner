"""Process (P&L-free) and outcome (P&L) grades for a trade. Pure functions."""
from __future__ import annotations

from typing import Optional

from domain.trades.counterfactual import Counterfactual


def letter(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def exit_discipline(cf: Counterfactual, is_long_call: bool) -> float:
    """How much of the available favorable move the trade captured (0-100).

    Uses the underlying path as a proxy (option exit price not recorded per lot).
    fav = best favorable excursion for the position; pos_move = realized directional move.
    """
    if is_long_call:
        fav = cf.mfe_pct
        pos_move = cf.underlying_move_pct
    else:
        fav = -cf.mae_pct
        pos_move = -cf.underlying_move_pct
    if fav <= 0.0:
        # never moved favorably; reward only if the position didn't bleed
        return 50.0 if pos_move >= 0.0 else 20.0
    return _clamp(pos_move / fav * 100.0)


def process_grade(advisability: Optional[float], discipline: float,
                  revenge: bool, added_to_loser: bool) -> Optional[float]:
    if advisability is None:
        return None
    penalty = (10.0 if revenge else 0.0) + (10.0 if added_to_loser else 0.0)
    return _clamp(0.6 * advisability + 0.4 * discipline - penalty)


def outcome_grade(realized_pnl: float, premium_at_risk: float, capture: float) -> float:
    r = realized_pnl / premium_at_risk if premium_at_risk > 0 else 0.0
    if r >= 0.0:
        score_r = _clamp(60.0 + 40.0 * r)      # r=0 -> 60, r>=1 -> 100
    else:
        score_r = _clamp(60.0 + 60.0 * r)      # r=-1 -> 0
    return round(_clamp(0.7 * score_r + 0.3 * capture), 1)
