"""GEX regime factor tests. Uses a stub GexContext-shape object."""
from __future__ import annotations
from dataclasses import dataclass
import pytest

from domain.mr.gex_regime import gex_regime_factor


@dataclass
class _Zone:
    strike: float
    gex_dollars: float
    distance_pct: float


@dataclass
class _Ctx:
    ticker: str
    spot: float
    total_gex_dollars: float
    gamma_flip_level: float | None
    supply_zones: list
    demand_zones: list
    chain_size: int


def test_positive_gamma_plus_wall_scores_10():
    """Positive GEX + spot 0.4% below a supply wall → FADE_UP setup, score 10."""
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[_Zone(strike=451.8, gex_dollars=3e8, distance_pct=+0.004)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.regime == 'POSITIVE'
    assert f.score == 10.0


def test_positive_gamma_no_wall_scores_6():
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[_Zone(strike=460.0, gex_dollars=3e8, distance_pct=+0.022)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.regime == 'POSITIVE'
    assert f.score == 6.0


def test_negative_gamma_plus_wall_scores_3():
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=-2e9, gamma_flip_level=452.0,
        supply_zones=[_Zone(strike=451.5, gex_dollars=3e8, distance_pct=+0.003)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.regime == 'NEGATIVE'
    assert f.score == 3.0


def test_negative_gamma_no_wall_scores_0():
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=-2e9, gamma_flip_level=452.0,
        supply_zones=[_Zone(strike=460.0, gex_dollars=3e8, distance_pct=+0.022)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.score == 0.0


def test_none_context_returns_unknown_score_zero():
    f = gex_regime_factor(None, direction_bias='FADE_UP')
    assert f.regime == 'UNKNOWN'
    assert f.score == 0.0


def test_fade_down_uses_demand_zones():
    """FADE_DOWN signals expect price to rise → wall of interest is DEMAND (below spot)."""
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[],
        demand_zones=[_Zone(strike=448.5, gex_dollars=-3e8, distance_pct=-0.003)],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_DOWN')
    assert f.score == 10.0
