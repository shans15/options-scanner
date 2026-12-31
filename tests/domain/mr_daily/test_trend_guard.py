"""Tests for domain.mr_daily.trend_guard."""
from __future__ import annotations

import numpy as np
import pytest
import pandas as pd

from domain.mr_daily.trend_guard import trend_slope_50d, trend_guard


def _closes(values):
    return pd.Series(values, dtype=float)


def _flat_closes(n=50, base=100.0):
    return _closes([base] * n)


def _trending_closes(n=50, base=100.0, pct_per_day=0.5):
    """Geometric series: close[i] = base * (1 + pct/100)^i."""
    vals = [base * (1 + pct_per_day / 100.0) ** i for i in range(n)]
    return _closes(vals)


# ── trend_slope_50d ──────────────────────────────────────────────────────────

def test_slope_returns_none_with_fewer_than_50_bars():
    assert trend_slope_50d(_closes([100.0] * 49)) is None


def test_slope_near_zero_for_flat_series():
    slope = trend_slope_50d(_flat_closes(50))
    assert slope is not None
    assert abs(slope) < 0.01


def test_slope_positive_for_uptrend():
    closes = _trending_closes(50, pct_per_day=0.5)
    slope = trend_slope_50d(closes)
    assert slope is not None
    assert slope > 0.0


def test_slope_negative_for_downtrend():
    closes = _trending_closes(50, pct_per_day=-0.5)
    slope = trend_slope_50d(closes)
    assert slope is not None
    assert slope < 0.0


def test_slope_magnitude_roughly_matches_input():
    """0.5% per day trend → slope should be approximately 0.5% per day."""
    closes = _trending_closes(50, pct_per_day=0.5)
    slope = trend_slope_50d(closes)
    assert slope == pytest.approx(0.5, abs=0.05)


def test_slope_uses_last_50_bars_only():
    """100 bars of flat then 50 trending — should detect slope from last 50."""
    flat = [100.0] * 100
    trending = [100.0 * (1.005 ** i) for i in range(50)]
    closes = _closes(flat + trending)
    slope = trend_slope_50d(closes)
    assert slope is not None
    assert slope > 0.3   # should pick up the trend in the last 50


# ── trend_guard ──────────────────────────────────────────────────────────────

def test_trend_guard_not_blocking_for_flat_series():
    tf = trend_guard(_flat_closes(55))
    assert tf.is_blocking is False
    assert tf.penalty == pytest.approx(0.0)


def test_trend_guard_blocking_for_strong_uptrend():
    closes = _trending_closes(55, pct_per_day=0.5)
    tf = trend_guard(closes, slope_threshold_pct_per_day=0.30)
    assert tf.is_blocking is True
    assert tf.penalty == pytest.approx(100.0)


def test_trend_guard_blocking_for_strong_downtrend():
    closes = _trending_closes(55, pct_per_day=-0.5)
    tf = trend_guard(closes, slope_threshold_pct_per_day=0.30)
    assert tf.is_blocking is True
    assert tf.penalty == pytest.approx(100.0)


def test_trend_guard_not_blocking_for_mild_trend():
    closes = _trending_closes(55, pct_per_day=0.1)
    tf = trend_guard(closes, slope_threshold_pct_per_day=0.30)
    assert tf.is_blocking is False
    assert tf.penalty == pytest.approx(0.0)


def test_trend_guard_insufficient_history_is_not_blocking():
    """Fewer than 50 bars → no block (benefit of the doubt)."""
    tf = trend_guard(_closes([100.0] * 30))
    assert tf.is_blocking is False
    assert tf.slope_pct_per_day == pytest.approx(0.0)


def test_trend_guard_slope_stored_correctly():
    closes = _trending_closes(55, pct_per_day=0.5)
    tf = trend_guard(closes)
    assert abs(tf.slope_pct_per_day) > 0.3


def test_trend_guard_custom_threshold():
    """With a very tight threshold, even a gentle trend should block."""
    closes = _trending_closes(55, pct_per_day=0.15)
    tf = trend_guard(closes, slope_threshold_pct_per_day=0.05)
    assert tf.is_blocking is True
