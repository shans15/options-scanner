"""GEX regime factor — highest weight (0.40) in the MR composite.

Positive GEX regime is MR-favorable; negative is trend-favorable.
Wall proximity amplifies the effect: a wall between spot and the
expected reversion target strengthens the setup.
"""
from __future__ import annotations
from typing import Optional

from domain.mr.types import GexRegimeFactor, Direction


# Distance-in-% within which a wall is considered "near spot"
_WALL_NEAR_PCT = 0.005    # 0.5%


def _nearest_zone_within(zones, max_abs_pct: float) -> Optional[float]:
    """Return signed distance_pct of the nearest zone within max_abs_pct,
    or None if none qualify."""
    candidates = [z for z in zones if abs(z.distance_pct) <= max_abs_pct]
    if not candidates:
        return None
    return min(candidates, key=lambda z: abs(z.distance_pct)).distance_pct


def gex_regime_factor(
    ctx,                              # GexContext or None
    direction_bias: Direction,
) -> GexRegimeFactor:
    """Score the current GEX regime.

    Mapping (from spec section 'Factor 3'):
      Positive gamma + opposing wall near spot   → 10
      Positive gamma + no wall context           → 6
      Negative gamma + wall near spot            → 3
      Negative gamma + no wall context           → 0
    """
    if ctx is None:
        return GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)

    total_gex = getattr(ctx, 'total_gex_dollars', 0.0)
    regime = 'POSITIVE' if total_gex > 0.0 else 'NEGATIVE'

    # For FADE_UP: reversion is DOWN → the "opposing" wall is a SUPPLY zone above spot
    # For FADE_DOWN: reversion is UP  → the "opposing" wall is a DEMAND zone below spot
    if direction_bias == 'FADE_UP':
        wall_pct = _nearest_zone_within(getattr(ctx, 'supply_zones', []), _WALL_NEAR_PCT)
    elif direction_bias == 'FADE_DOWN':
        wall_pct = _nearest_zone_within(getattr(ctx, 'demand_zones', []), _WALL_NEAR_PCT)
    else:
        wall_pct = None

    wall_present = wall_pct is not None

    if regime == 'POSITIVE':
        score = 10.0 if wall_present else 6.0
    else:
        score = 3.0 if wall_present else 0.0

    return GexRegimeFactor(
        regime=regime,
        wall_proximity_pct=wall_pct,
        score=score,
    )
