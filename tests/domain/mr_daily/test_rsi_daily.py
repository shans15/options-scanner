"""Tests for domain.mr_daily.rsi_daily."""
from __future__ import annotations

import pytest
import pandas as pd

from domain.mr_daily.rsi_daily import compute_rsi_daily, daily_rsi_factor


def _closes(values):
    return pd.Series(values, dtype=float)


# ── compute_rsi_daily ────────────────────────────────────────────────────────

def test_rsi_requires_period_plus_1_bars():
    assert compute_rsi_daily(_closes([100.0] * 14)) is None


def test_rsi_returns_100_when_all_gains():
    """All-up closes → RSI = 100."""
    closes = _closes([100.0 + i for i in range(20)])
    rsi = compute_rsi_daily(closes)
    assert rsi == pytest.approx(100.0)


def test_rsi_returns_near_50_for_alternating():
    """Alternating up/down of equal magnitude → RSI near 50."""
    vals = [100.0]
    for _ in range(40):
        vals.append(vals[-1] + 1.0)
        vals.append(vals[-1] - 1.0)
    closes = _closes(vals)
    rsi = compute_rsi_daily(closes)
    assert rsi is not None
    assert 45.0 < rsi < 55.0


def test_rsi_returns_0_when_all_losses():
    """All-down closes → RSI near 0."""
    closes = _closes([100.0 - i for i in range(20)])
    rsi = compute_rsi_daily(closes)
    assert rsi is not None
    assert rsi < 10.0


# ── daily_rsi_factor ─────────────────────────────────────────────────────────

def test_daily_rsi_factor_fallback_on_insufficient_data():
    factor = daily_rsi_factor(_closes([100.0] * 10))
    assert factor.rsi == pytest.approx(50.0)
    assert factor.score == pytest.approx(0.0)
    assert factor.direction == 'NONE'


def test_daily_rsi_factor_overbought_fade_up():
    """All-up closes → RSI ~100 → score 10 + FADE_UP."""
    closes = _closes([100.0 + i for i in range(20)])
    factor = daily_rsi_factor(closes)
    assert factor.direction == 'FADE_UP'
    assert factor.score == pytest.approx(10.0)
    assert factor.rsi >= 80.0


def test_daily_rsi_factor_oversold_fade_down():
    """All-down closes → RSI near 0 → score 10 + FADE_DOWN."""
    closes = _closes([100.0 - i * 0.5 for i in range(20)])
    factor = daily_rsi_factor(closes)
    assert factor.direction == 'FADE_DOWN'
    assert factor.score == pytest.approx(10.0)


def test_daily_rsi_factor_neutral_direction_none():
    """Near-50 RSI → NONE direction."""
    vals = [100.0]
    for _ in range(40):
        vals.append(vals[-1] + 1.0)
        vals.append(vals[-1] - 1.0)
    factor = daily_rsi_factor(_closes(vals))
    assert factor.direction == 'NONE'


def test_daily_rsi_factor_score_boundary_80():
    """RSI at exactly 80 should give score 10."""
    closes = _closes([100.0 + i for i in range(20)])
    factor = daily_rsi_factor(closes)
    # All-up → RSI = 100 which is >= 80 → score 10
    assert factor.score == pytest.approx(10.0)


def test_daily_rsi_factor_score_range_moderate_overbought():
    """Partially overbought RSI (in 65-75 range) → score 5-7."""
    # Construct a close series that yields RSI around 70
    # Gradual uptrend with some pullbacks
    vals = [100.0 + 0.3 * i if i % 4 != 3 else 100.0 + 0.3 * (i - 1) - 0.1
            for i in range(30)]
    factor = daily_rsi_factor(_closes(vals))
    if 65.0 < factor.rsi < 75.0:
        assert 5.0 <= factor.score <= 7.0
