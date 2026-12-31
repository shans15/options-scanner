"""Dataclasses used across the intraday MR scanner.

Every unit has one responsibility. Downstream modules depend only on
this file for type information.

Per spec docs/superpowers/specs/2026-07-12-intraday-mr-scanner-design.md
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional


MrGrade = Literal['HIGH_MR', 'MEDIUM_MR', 'NO_MR']
Direction = Literal['FADE_UP', 'FADE_DOWN', 'NONE']
RegimeTag = Literal['POSITIVE', 'NEGATIVE', 'UNKNOWN']
OptionType = Literal['call', 'put']


@dataclass(frozen=True)
class VwapFactor:
    """Rolling VWAP z-score input factor."""
    z_score: float
    score: float                # 0-10
    direction: Direction


@dataclass(frozen=True)
class RsiFactor:
    """15-min bar RSI input factor."""
    rsi: float
    score: float                # 0-10
    direction: Direction


@dataclass(frozen=True)
class GexRegimeFactor:
    """GEX regime + wall proximity factor."""
    regime: RegimeTag
    wall_proximity_pct: Optional[float]     # signed: negative if wall below spot
    score: float                            # 0-10


@dataclass(frozen=True)
class CompositeScore:
    """Weighted 3-factor composite (0-100)."""
    vwap_score: float
    rsi_score: float
    gex_score: float
    composite: float


@dataclass(frozen=True)
class ContractCandidate:
    """A single 0DTE contract selected for a signal."""
    symbol: str
    strike: float
    option_type: OptionType
    expiration: str                # ISO date
    dte: int
    mid: float
    bid: float
    ask: float
    delta: float
    iv: float
    open_interest: int
    break_even: float


@dataclass(frozen=True)
class MrSignal:
    """One ticker's assembled signal + optional contract recommendation."""
    ticker: str
    spot: float
    grade: MrGrade
    direction: Direction
    composite: CompositeScore
    vwap_factor: VwapFactor
    rsi_factor: RsiFactor
    gex_factor: GexRegimeFactor
    contract: Optional[ContractCandidate]
    target_price: Optional[float]     # VWAP or opposing wall
    stop_price: Optional[float]       # opposite side of MR


@dataclass(frozen=True)
class MrReport:
    """Output of a single scan run."""
    run_timestamp_utc: str
    universe: str
    universe_size: int
    signals: list[MrSignal] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)   # [{'ticker': ..., 'reason': ...}]
