"""RSI factor tests — 15-min bar RSI(14) on resampled 5-min data."""
import pandas as pd
import pytest

from domain.mr.rsi import compute_rsi, resample_to_15m, rsi_factor


def _bars(closes):
    return pd.DataFrame({
        'open': closes, 'high': [c + 0.1 for c in closes],
        'low': [c - 0.1 for c in closes], 'close': closes,
        'volume': [1000] * len(closes),
    }, index=pd.date_range('2026-07-12 09:30', periods=len(closes), freq='5min', tz='US/Eastern'))


def test_compute_rsi_returns_none_when_insufficient_bars():
    closes = [100.0] * 5
    rsi = compute_rsi(pd.Series(closes), period=14)
    assert rsi is None


def test_compute_rsi_all_up_bars_returns_100():
    closes = [100.0 + i for i in range(20)]
    rsi = compute_rsi(pd.Series(closes), period=14)
    assert rsi == pytest.approx(100.0, abs=0.01)


def test_compute_rsi_all_down_bars_returns_0():
    closes = [100.0 - i for i in range(20)]
    rsi = compute_rsi(pd.Series(closes), period=14)
    assert rsi == pytest.approx(0.0, abs=0.01)


def test_resample_to_15m_aggregates_three_5m_bars_into_one():
    """Given 6 5-min bars, expect 2 15-min bars."""
    bars = _bars([100.0, 100.5, 101.0, 101.5, 102.0, 102.5])
    r = resample_to_15m(bars)
    assert len(r) == 2


def test_rsi_factor_high_score_at_overbought():
    """20 consecutive up 15-min bars → RSI ≈ 100 → FADE_UP score 10."""
    # 60 5-min bars = 20 15-min bars, monotonically rising
    closes = [100.0 + i * 0.5 for i in range(60)]
    bars = _bars(closes)
    f = rsi_factor(bars, period=14)
    assert f.rsi > 75.0
    assert f.score >= 7.0
    assert f.direction == 'FADE_UP'


def test_rsi_factor_score_zero_when_neutral():
    """Alternating up/down closes → RSI ~50 → score 0."""
    closes = [100.0 + (1 if i % 2 == 0 else -1) * 0.1 for i in range(60)]
    bars = _bars(closes)
    f = rsi_factor(bars, period=14)
    assert 35.0 < f.rsi < 65.0
    assert f.score < 5.0
    assert f.direction == 'NONE'
