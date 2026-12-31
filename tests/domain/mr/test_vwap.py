"""VWAP z-score factor tests."""
import pandas as pd
import pytest

from domain.mr.vwap import compute_vwap, vwap_z_score, vwap_factor


def _bars(prices, volumes):
    """Build a synthetic 5-min bar DataFrame with typical price = OHLC average."""
    return pd.DataFrame({
        'open': prices,
        'high': [p + 0.1 for p in prices],
        'low':  [p - 0.1 for p in prices],
        'close': prices,
        'volume': volumes,
    }, index=pd.date_range('2026-07-12 09:30', periods=len(prices), freq='5min', tz='US/Eastern'))


def test_compute_vwap_uses_typical_price_weighted_by_volume():
    """VWAP of two bars at ($100 vol 100) and ($102 vol 100) is $101."""
    bars = _bars([100.0, 102.0], [100, 100])
    vwap = compute_vwap(bars)
    assert vwap == pytest.approx(101.0, abs=0.01)


def test_compute_vwap_returns_none_on_empty_bars():
    bars = _bars([], [])
    assert compute_vwap(bars) is None


def test_vwap_z_score_positive_when_spot_above_vwap():
    """30 bars around $100 (stddev ~1), current spot $103 → z ≈ +3."""
    prices = [100.0 + (i % 3 - 1) for i in range(30)]  # oscillates 99/100/101
    bars = _bars(prices, [100] * 30)
    z = vwap_z_score(bars, spot=103.0, window=30)
    assert z > 2.0


def test_vwap_z_score_returns_none_when_lookback_insufficient():
    bars = _bars([100.0, 100.5], [100, 100])
    assert vwap_z_score(bars, spot=101.0, window=30) is None


def test_vwap_factor_high_score_at_extreme_stretch():
    """|z| >= 3 → score 10, direction FADE_UP if z > 0."""
    prices = [100.0 + (i % 3 - 1) for i in range(30)]
    bars = _bars(prices, [100] * 30)
    f = vwap_factor(bars, spot=105.0, window=30)
    assert f.score == pytest.approx(10.0, abs=0.5)
    assert f.direction == 'FADE_UP'


def test_vwap_factor_direction_fade_down_when_below_vwap():
    prices = [100.0 + (i % 3 - 1) for i in range(30)]
    bars = _bars(prices, [100] * 30)
    f = vwap_factor(bars, spot=95.0, window=30)
    assert f.direction == 'FADE_DOWN'
    assert f.z_score < 0


def test_vwap_factor_low_score_when_not_extended():
    prices = [100.0 + (i % 3 - 1) for i in range(30)]
    bars = _bars(prices, [100] * 30)
    f = vwap_factor(bars, spot=100.2, window=30)
    assert f.score < 5.0
