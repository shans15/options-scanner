"""Tests for domain.mr_daily.bollinger."""
from __future__ import annotations

import math
import pytest
import pandas as pd

from domain.mr_daily.bollinger import (
    compute_20d_ma, compute_20d_stddev, bb_z_score, bollinger_factor,
)


def _closes(values):
    return pd.Series(values, dtype=float)


# ── compute_20d_ma ───────────────────────────────────────────────────────────

def test_ma_requires_20_bars():
    assert compute_20d_ma(_closes([100.0] * 19)) is None


def test_ma_returns_mean_of_last_20():
    closes = _closes([100.0] * 25)
    assert compute_20d_ma(closes) == pytest.approx(100.0)


def test_ma_uses_last_20_only():
    # First 5 are wildly different; only last 20 should count
    closes = _closes([1.0] * 5 + [100.0] * 20)
    ma = compute_20d_ma(closes)
    assert ma == pytest.approx(100.0)


# ── compute_20d_stddev ───────────────────────────────────────────────────────

def test_stddev_requires_20_bars():
    assert compute_20d_stddev(_closes([100.0] * 19)) is None


def test_stddev_constant_series_is_zero():
    assert compute_20d_stddev(_closes([100.0] * 20)) == pytest.approx(0.0)


def test_stddev_known_value():
    # alternating 98/102 over 20 bars → population stddev = 2.0
    closes = _closes([98.0, 102.0] * 10)
    std = compute_20d_stddev(closes)
    assert std == pytest.approx(2.0, abs=0.01)


# ── bb_z_score ───────────────────────────────────────────────────────────────

def test_bb_z_requires_20_bars():
    assert bb_z_score(_closes([100.0] * 19), spot=100.0) is None


def test_bb_z_positive_when_spot_above_ma():
    closes = _closes([98.0, 102.0] * 10)   # MA = 100, stddev = 2
    z = bb_z_score(closes, spot=104.0)
    assert z is not None and z > 0.0


def test_bb_z_negative_when_spot_below_ma():
    closes = _closes([98.0, 102.0] * 10)
    z = bb_z_score(closes, spot=96.0)
    assert z is not None and z < 0.0


def test_bb_z_zero_when_spot_equals_ma():
    closes = _closes([100.0] * 20)
    z = bb_z_score(closes, spot=100.0)
    # stddev is 0 → function returns None (division guard)
    assert z is None


# ── bollinger_factor ─────────────────────────────────────────────────────────

def test_bollinger_factor_insufficient_returns_none_direction():
    bf = bollinger_factor(_closes([100.0] * 15), spot=100.0)
    assert bf.direction == 'NONE'
    assert bf.score == 0.0


def test_bollinger_factor_highly_stretched_above_ma():
    """30 oscillating closes around 100, spot = 110 → large positive z → high score + FADE_UP."""
    closes = _closes([98.0, 102.0] * 15)   # MA ≈ 100, stddev = 2
    bf = bollinger_factor(closes, spot=106.0)   # z = (106-100)/2 = 3.0
    assert bf.direction == 'FADE_UP'
    assert bf.score == pytest.approx(10.0)


def test_bollinger_factor_stretched_below_ma():
    closes = _closes([98.0, 102.0] * 15)
    bf = bollinger_factor(closes, spot=94.0)    # z = (94-100)/2 = -3.0
    assert bf.direction == 'FADE_DOWN'
    assert bf.score == pytest.approx(10.0)


def test_bollinger_factor_low_stretch_low_score():
    closes = _closes([100.0] * 19 + [100.0])   # perfectly flat → stddev = 0
    # Falls back to NONE direction (stddev = 0 guard)
    bf = bollinger_factor(closes, spot=100.1)
    assert bf.direction == 'NONE'


def test_bollinger_factor_moderate_stretch_score_range():
    """z = 2.0 → score should be ~7."""
    closes = _closes([98.0, 102.0] * 15)   # stddev = 2
    bf = bollinger_factor(closes, spot=104.0)   # z = 2.0
    assert 6.5 <= bf.score <= 7.5


def test_bollinger_factor_score_boundary_2_5():
    """z = 2.5 → score must be exactly 10."""
    closes = _closes([98.0, 102.0] * 15)   # stddev = 2
    bf = bollinger_factor(closes, spot=105.0)   # z = 2.5
    assert bf.score == pytest.approx(10.0)


def test_bollinger_factor_interpolation_between_1_5_and_2():
    """z = 1.75 (between 1.5 and 2) → score should be ~6."""
    closes = _closes([98.0, 102.0] * 15)   # stddev = 2
    bf = bollinger_factor(closes, spot=103.5)   # z = 1.75
    assert 5.5 <= bf.score <= 6.5


def test_bollinger_factor_ma_stored_correctly():
    closes = _closes([100.0] * 5 + [98.0, 102.0] * 10)
    bf = bollinger_factor(closes, spot=100.0)
    assert bf.ma_20 == pytest.approx(100.0, abs=0.01)
