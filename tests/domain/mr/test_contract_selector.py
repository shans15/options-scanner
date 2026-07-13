"""Contract selector tests — pick best 0DTE contract for a signal."""
from __future__ import annotations
from datetime import date
from dataclasses import dataclass

import pytest

from data.sources.base import RawContract
from domain.mr.contract_selector import (
    select_contract, filter_by_liquidity, target_delta_range,
)


def _c(strike, opt_type, expiration, bid, ask, oi, iv, dte, spot):
    return RawContract(
        ticker='SPY', expiration=expiration, strike=strike, option_type=opt_type,
        bid=bid, ask=ask, volume=1000, open_interest=oi,
        implied_volatility=iv, dte=dte, spot_price=spot,
    )


def test_filter_by_liquidity_excludes_wide_spreads_and_low_oi():
    exp = date(2026, 7, 12)
    good = _c(450.0, 'put', exp, bid=1.20, ask=1.30, oi=5000, iv=0.18, dte=0, spot=451.0)
    wide = _c(450.0, 'put', exp, bid=1.00, ask=1.50, oi=5000, iv=0.18, dte=0, spot=451.0)
    low_oi = _c(450.0, 'put', exp, bid=1.20, ask=1.30, oi=100, iv=0.18, dte=0, spot=451.0)
    stale = _c(450.0, 'put', exp, bid=0.02, ask=0.04, oi=5000, iv=0.18, dte=0, spot=451.0)
    result = filter_by_liquidity([good, wide, low_oi, stale],
                                 max_spread_pct=0.05, min_oi=500, min_bid=0.05)
    assert good in result
    assert wide not in result
    assert low_oi not in result
    assert stale not in result


def test_target_delta_range_returns_035_050():
    lo, hi = target_delta_range()
    assert lo == 0.35
    assert hi == 0.50


def test_select_contract_picks_cheapest_qualifying_put_for_fade_up():
    """FADE_UP → puts. Among qualifying strikes, pick lowest mid."""
    exp = date(2026, 7, 12)
    chain = [
        _c(450.0, 'call', exp, 1.20, 1.30, 5000, 0.18, 0, 451.0),  # wrong side
        _c(451.0, 'put', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0),   # candidate
        _c(452.0, 'put', exp, 1.90, 2.00, 5000, 0.18, 0, 451.0),   # candidate, more expensive
        _c(455.0, 'put', exp, 4.80, 5.00, 5000, 0.18, 0, 451.0),   # too deep ITM (delta > 0.5)
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked is not None
    assert picked.option_type == 'put'
    assert picked.strike == 451.0    # cheapest of the qualifying two


def test_select_contract_returns_none_when_no_qualifying_strike():
    exp = date(2026, 7, 12)
    chain = [
        _c(400.0, 'put', exp, 0.10, 0.15, 5000, 0.18, 0, 451.0),   # OTM, delta too low
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked is None


def test_select_contract_prefers_0dte_but_falls_back_to_nearest_expiry():
    d0 = date(2026, 7, 12)
    d7 = date(2026, 7, 19)
    chain = [
        _c(451.0, 'put', d7, 1.10, 1.20, 5000, 0.18, 7, 451.0),
        _c(451.0, 'put', d0, 1.10, 1.20, 100, 0.18, 0, 451.0),   # 0DTE but low OI
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked is not None
    assert picked.dte == 7


def test_select_contract_fade_down_picks_call():
    exp = date(2026, 7, 12)
    chain = [
        _c(451.0, 'call', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0),
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_DOWN')
    assert picked is not None
    assert picked.option_type == 'call'


def test_select_contract_computes_break_even_for_calls():
    """Break-even for calls = strike + mid."""
    exp = date(2026, 7, 12)
    chain = [_c(451.0, 'call', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0)]
    picked = select_contract(chain, spot=451.0, direction='FADE_DOWN')
    assert picked.break_even == pytest.approx(451.0 + 1.15, abs=0.01)


def test_select_contract_computes_break_even_for_puts():
    """Break-even for puts = strike - mid."""
    exp = date(2026, 7, 12)
    chain = [_c(451.0, 'put', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0)]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked.break_even == pytest.approx(451.0 - 1.15, abs=0.01)
