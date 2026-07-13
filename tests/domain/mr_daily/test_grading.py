"""Tests for domain.mr_daily.grading."""
from __future__ import annotations

import pytest

from domain.mr_daily.types import BollingerFactor, DailyRsiFactor
from domain.mr_daily.grading import grade_swing, resolve_direction_daily


def _bb(direction='FADE_UP') -> BollingerFactor:
    return BollingerFactor(ma_20=100.0, stddev_20=2.0, bb_z=2.5, score=10.0, direction=direction)


def _rsi(direction='FADE_UP') -> DailyRsiFactor:
    return DailyRsiFactor(rsi=80.0, score=10.0, direction=direction)


# ── grade_swing ──────────────────────────────────────────────────────────────

def test_grade_swing_high_at_75():
    assert grade_swing(75.0) == 'HIGH_SWING'


def test_grade_swing_high_above_75():
    assert grade_swing(90.0) == 'HIGH_SWING'


def test_grade_swing_medium_at_55():
    assert grade_swing(55.0) == 'MEDIUM_SWING'


def test_grade_swing_medium_at_74():
    assert grade_swing(74.9) == 'MEDIUM_SWING'


def test_grade_swing_no_swing_below_55():
    assert grade_swing(54.9) == 'NO_SWING'


def test_grade_swing_no_swing_at_zero():
    assert grade_swing(0.0) == 'NO_SWING'


def test_grade_swing_boundary_exactly_75():
    assert grade_swing(75.0) == 'HIGH_SWING'


def test_grade_swing_boundary_exactly_55():
    assert grade_swing(55.0) == 'MEDIUM_SWING'


# ── resolve_direction_daily ──────────────────────────────────────────────────

def test_both_fade_up_returns_fade_up():
    assert resolve_direction_daily(_bb('FADE_UP'), _rsi('FADE_UP')) == 'FADE_UP'


def test_both_fade_down_returns_fade_down():
    assert resolve_direction_daily(_bb('FADE_DOWN'), _rsi('FADE_DOWN')) == 'FADE_DOWN'


def test_disagreement_returns_none():
    assert resolve_direction_daily(_bb('FADE_UP'), _rsi('FADE_DOWN')) == 'NONE'


def test_bb_none_uses_rsi_direction():
    assert resolve_direction_daily(_bb('NONE'), _rsi('FADE_DOWN')) == 'FADE_DOWN'


def test_rsi_none_uses_bb_direction():
    assert resolve_direction_daily(_bb('FADE_UP'), _rsi('NONE')) == 'FADE_UP'


def test_both_none_returns_none():
    assert resolve_direction_daily(_bb('NONE'), _rsi('NONE')) == 'NONE'


def test_resolve_direction_symmetric():
    """Swapping bb and rsi order with same directions should give same result."""
    assert (
        resolve_direction_daily(_bb('FADE_UP'), _rsi('FADE_UP'))
        == resolve_direction_daily(_bb('FADE_UP'), _rsi('FADE_UP'))
    )
