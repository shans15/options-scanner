"""Tests for domain.mr_daily.composite."""
from __future__ import annotations

import pytest

from domain.mr_daily.types import BollingerFactor, DailyRsiFactor, TrendGuardFactor
from domain.mr_daily.composite import swing_composite_score, _W_BB, _W_RSI, _W_GEX
from domain.mr.types import GexRegimeFactor


def _bb(score=10.0, direction='FADE_UP') -> BollingerFactor:
    return BollingerFactor(ma_20=100.0, stddev_20=2.0, bb_z=2.5, score=score, direction=direction)


def _rsi(score=10.0, direction='FADE_UP') -> DailyRsiFactor:
    return DailyRsiFactor(rsi=80.0, score=score, direction=direction)


def _gex(score=6.0, regime='POSITIVE') -> GexRegimeFactor:
    return GexRegimeFactor(regime=regime, wall_proximity_pct=None, score=score)


def _trend(penalty=0.0, blocking=False) -> TrendGuardFactor:
    return TrendGuardFactor(slope_pct_per_day=0.0, is_blocking=blocking, penalty=penalty)


# ── score computation ────────────────────────────────────────────────────────

def test_composite_scale_0_to_100():
    comp = swing_composite_score(_bb(10.0), _rsi(10.0), _gex(10.0), _trend(0.0))
    assert 0.0 <= comp.composite <= 100.0


def test_composite_maximum_score_with_all_tens():
    comp = swing_composite_score(_bb(10.0), _rsi(10.0), _gex(10.0), _trend(0.0))
    expected_raw = (_W_BB * 10 + _W_RSI * 10 + _W_GEX * 10) * 10
    assert comp.raw_composite == pytest.approx(expected_raw)
    assert comp.composite == pytest.approx(expected_raw)


def test_composite_zero_score_with_all_zeros():
    comp = swing_composite_score(_bb(0.0), _rsi(0.0), _gex(0.0), _trend(0.0))
    assert comp.composite == pytest.approx(0.0)


def test_composite_weights_applied_correctly():
    """BB=10, RSI=5, GEX=0, trend=0 → raw = (0.35*10 + 0.25*5 + 0.40*0)*10 = 47.5"""
    comp = swing_composite_score(_bb(10.0), _rsi(5.0), _gex(0.0), _trend(0.0))
    expected = (_W_BB * 10 + _W_RSI * 5 + _W_GEX * 0) * 10
    assert comp.raw_composite == pytest.approx(expected)
    assert comp.composite == pytest.approx(expected)


# ── trend penalty ────────────────────────────────────────────────────────────

def test_trend_penalty_zeroes_composite_when_100():
    comp = swing_composite_score(_bb(10.0), _rsi(10.0), _gex(10.0), _trend(100.0, blocking=True))
    assert comp.composite == pytest.approx(0.0)
    assert comp.trend_penalty == pytest.approx(100.0)


def test_trend_penalty_cannot_make_composite_negative():
    # raw_composite = 30, penalty = 100 → should floor at 0
    comp = swing_composite_score(_bb(3.0), _rsi(3.0), _gex(3.0), _trend(100.0))
    assert comp.composite >= 0.0


def test_trend_penalty_zero_no_change():
    comp = swing_composite_score(_bb(7.0), _rsi(7.0), _gex(6.0), _trend(0.0))
    assert comp.composite == pytest.approx(comp.raw_composite)


def test_composite_stores_individual_scores():
    comp = swing_composite_score(_bb(8.0), _rsi(6.0), _gex(4.0), _trend(0.0))
    assert comp.bb_score == pytest.approx(8.0)
    assert comp.rsi_score == pytest.approx(6.0)
    assert comp.gex_score == pytest.approx(4.0)


def test_composite_positive_gex_higher_than_negative():
    comp_pos = swing_composite_score(_bb(5.0), _rsi(5.0), _gex(6.0, 'POSITIVE'), _trend(0.0))
    comp_neg = swing_composite_score(_bb(5.0), _rsi(5.0), _gex(0.0, 'NEGATIVE'), _trend(0.0))
    assert comp_pos.composite > comp_neg.composite
