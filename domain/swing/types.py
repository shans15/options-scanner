from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class SwingCandidate:
    ticker: str
    setup_name: str
    setup_direction: str      # 'bullish' | 'bearish'
    regime: str               # 'MOMENTUM' | 'REVERSION' | 'NEUTRAL'
    fits: bool
    entry: float
    stop: float
    target: float
    rr: float
    pop: float
    expectancy: float
    hold_days: tuple[int, int]
    dte_range: tuple[int, int]
    risk_pct: float
    contracts: int
