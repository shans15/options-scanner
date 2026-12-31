import pytest
from domain.gex.uw_context import build_context_uw, flip_from_profile
from domain.gex.compute import GexContext


def test_total_gex_sign_positive():
    per_strike = {490.0: 5.0, 500.0: 3.0, 510.0: -1.0}
    ctx = build_context_uw("SPY", spot=500.0, per_strike=per_strike)
    assert isinstance(ctx, GexContext)
    assert ctx.total_gex_dollars == pytest.approx(7.0)
    assert ctx.chain_size == 3


def test_zones_split_above_below_spot():
    per_strike = {490.0: -8.0, 495.0: -2.0, 505.0: 6.0, 520.0: 9.0}
    ctx = build_context_uw("SPY", spot=500.0, per_strike=per_strike, zone_max_distance_pct=0.10)
    assert all(z.strike > 500.0 for z in ctx.supply_zones)
    assert all(z.strike < 500.0 for z in ctx.demand_zones)
    # strongest wall first (by abs gex)
    assert ctx.supply_zones[0].strike == 520.0


def test_flip_from_profile_finds_sign_change():
    # cumulative: 490→ -5, 500→ -2, 510→ +3  → crosses between 500 and 510
    per_strike = {490.0: -5.0, 500.0: 3.0, 510.0: 5.0}
    flip = flip_from_profile(per_strike)
    assert 500.0 <= flip <= 510.0


def test_flip_none_when_no_crossing():
    assert flip_from_profile({490.0: 1.0, 500.0: 2.0}) is None
    assert flip_from_profile({}) is None
