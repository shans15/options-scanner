"""Dataclasses for the swing / multi-day MR scanner.

Designed as a sibling to domain.mr.types.  Re-uses GexRegimeFactor from
domain.mr.types so the GEX regime math is shared without duplication.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


SwingGrade = Literal['HIGH_SWING', 'MEDIUM_SWING', 'NO_SWING']
Direction = Literal['FADE_UP', 'FADE_DOWN', 'NONE']


@dataclass(frozen=True)
class BollingerFactor:
    """20-day MA distance in stddevs."""
    ma_20: float
    stddev_20: float
    bb_z: float           # (spot - ma_20) / stddev_20
    score: float          # 0-10
    direction: Direction


@dataclass(frozen=True)
class DailyRsiFactor:
    """RSI(14) on daily closes."""
    rsi: float
    score: float          # 0-10
    direction: Direction


@dataclass(frozen=True)
class TrendGuardFactor:
    """50-day slope filter.  If |slope| > threshold → BLOCK signal."""
    slope_pct_per_day: float    # e.g. 0.5 means 0.5% per day
    is_blocking: bool           # True → hard-reject signals
    penalty: float              # 0.0 or 100.0 (blocks composite)


@dataclass(frozen=True)
class SwingComposite:
    """Weighted 3-factor composite score (0-100) with trend penalty."""
    bb_score: float
    rsi_score: float
    gex_score: float
    raw_composite: float        # weighted sum × 10 (0-100) before penalty
    trend_penalty: float
    composite: float            # max(0, raw_composite - trend_penalty)


@dataclass(frozen=True)
class SwingSignal:
    """Assembled swing signal for one ticker."""
    ticker: str
    spot: float
    grade: SwingGrade
    direction: Direction
    composite: SwingComposite
    bb_factor: BollingerFactor
    rsi_factor: DailyRsiFactor
    trend_factor: TrendGuardFactor
    # GexRegimeFactor is imported from domain.mr.types at runtime
    gex_factor: object          # GexRegimeFactor — avoid circular import
    target_price: Optional[float]
    stop_price: Optional[float]


@dataclass(frozen=True)
class SwingReport:
    """Output of a single swing scan run."""
    run_timestamp_utc: str
    universe: str
    universe_size: int
    signals: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
