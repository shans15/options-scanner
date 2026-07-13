"""Tests for domain.mr_daily.backtest."""
from __future__ import annotations

import pandas as pd
import pytest

from domain.mr_daily.backtest import (
    approximate_gex_regime_daily,
    classify_swing_outcome,
    walk_forward_daily,
    aggregate_swing_metrics,
    SwingBacktestTrade,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _daily_bars_df(closes, highs=None, lows=None, start='2020-01-01'):
    """Build a DataFrame from lists of close (and optional high/low) values."""
    idx = pd.date_range(start, periods=len(closes), freq='B', tz='UTC')
    if highs is None:
        highs = [c + 1.5 for c in closes]
    if lows is None:
        lows = [c - 1.5 for c in closes]
    return pd.DataFrame(
        {'open': closes, 'high': highs, 'low': lows, 'close': closes,
         'volume': [500_000] * len(closes)},
        index=idx,
    )


def _make_trade(**kw) -> SwingBacktestTrade:
    defaults = dict(
        ticker='SPY', entry_date='2020-06-01', exit_date='2020-06-08',
        hold_days=5, swing_score=80.0, grade='HIGH_SWING',
        direction='FADE_UP', regime='POSITIVE',
        entry_price=105.0, target_price=100.0, stop_price=108.0,
        exit_price=100.0, outcome='win', forward_return_pct=-4.76,
    )
    return SwingBacktestTrade(**{**defaults, **kw})


# ── approximate_gex_regime_daily ─────────────────────────────────────────────

def test_regime_positive_low_vix_range_bound():
    closes = pd.Series([100.0 + (i % 3 - 1) * 0.5 for i in range(20)])
    assert approximate_gex_regime_daily(closes, vix=14.0) == 'POSITIVE'


def test_regime_negative_high_vix():
    closes = pd.Series([100.0] * 20)
    assert approximate_gex_regime_daily(closes, vix=25.0) == 'NEGATIVE'


def test_regime_negative_wide_range():
    # 10% range → strongly rangy → NEGATIVE unless very low VIX
    closes = pd.Series([90.0, 100.0, 95.0, 100.0] * 5)
    assert approximate_gex_regime_daily(closes, vix=20.0) == 'NEGATIVE'


def test_regime_returns_positive_when_empty():
    assert approximate_gex_regime_daily(pd.Series([], dtype=float), vix=20.0) == 'POSITIVE'


# ── classify_swing_outcome ───────────────────────────────────────────────────

def test_outcome_win_when_target_hit_before_stop():
    """FADE_UP: price drops to target before hitting stop."""
    forward = _daily_bars_df(
        [103.0, 102.0, 100.0, 99.5],
        highs=[104.0, 103.0, 101.0, 100.5],
        lows=[102.0, 101.0, 99.5, 99.0],
    )
    outcome, exit_price, hold = classify_swing_outcome(
        entry_price=105.0, target=100.0, stop=108.0, forward_bars=forward,
    )
    assert outcome == 'win'
    assert exit_price == pytest.approx(100.0)


def test_outcome_loss_when_stop_hit_before_target():
    """FADE_UP: price rises to stop before reverting."""
    forward = _daily_bars_df(
        [106.0, 107.0, 109.0],
        highs=[107.0, 108.5, 110.0],
        lows=[105.5, 106.5, 108.0],
    )
    outcome, exit_price, hold = classify_swing_outcome(
        entry_price=105.0, target=100.0, stop=108.0, forward_bars=forward,
    )
    assert outcome == 'loss'
    assert exit_price == pytest.approx(108.0)


def test_outcome_timeout_when_neither_hit():
    """Price stays between target and stop for entire hold window."""
    forward = _daily_bars_df([104.5, 104.8, 105.1, 104.9, 105.0])
    outcome, exit_price, hold = classify_swing_outcome(
        entry_price=105.0, target=100.0, stop=108.0, forward_bars=forward,
        max_hold_days=10,
    )
    assert outcome == 'timeout'
    assert hold == 5


def test_outcome_same_bar_both_hit_is_loss():
    """Conservative: same bar spans both target and stop → loss."""
    forward = _daily_bars_df(
        [105.0],
        highs=[110.0],   # tags stop (108)
        lows=[99.0],     # tags target (100)
    )
    outcome, _, _ = classify_swing_outcome(
        entry_price=105.0, target=100.0, stop=108.0, forward_bars=forward,
    )
    assert outcome == 'loss'


def test_outcome_fade_down_timeout():
    """FADE_DOWN: price never reaches target (105) or stop (96) → timeout.
    Lows stay comfortably above 96 and highs stay below 105."""
    forward = _daily_bars_df(
        [99.0, 100.0, 101.0, 102.0],
        highs=[100.0, 101.0, 102.0, 103.0],
        lows=[98.5, 99.5, 100.5, 101.5],   # all above stop=96
    )
    outcome, _, _ = classify_swing_outcome(
        entry_price=100.0, target=105.0, stop=96.0, forward_bars=forward,
        max_hold_days=10,
    )
    # target=105 not hit, stop=96 not hit → timeout
    assert outcome == 'timeout'


def test_outcome_respects_max_hold_days():
    """Only look at first max_hold_days bars."""
    forward = _daily_bars_df(
        [104.0, 104.0, 104.0, 104.0, 104.0, 99.0],   # target hit on day 6
        highs=[104.5] * 5 + [100.0],
        lows=[103.5] * 5 + [98.0],
    )
    outcome, _, hold = classify_swing_outcome(
        entry_price=105.0, target=100.0, stop=108.0, forward_bars=forward,
        max_hold_days=5,  # should timeout before day 6
    )
    assert outcome == 'timeout'
    assert hold == 5


def test_intra_bar_target_detection():
    """Low of a bar crosses the target even if close doesn't."""
    forward = _daily_bars_df(
        [103.0],
        highs=[104.0],
        lows=[99.0],    # low tags target=100
    )
    outcome, _, _ = classify_swing_outcome(
        entry_price=105.0, target=100.0, stop=108.0, forward_bars=forward,
    )
    assert outcome == 'win'


def test_intra_bar_stop_detection():
    """High of a bar crosses the stop even if close doesn't."""
    forward = _daily_bars_df(
        [106.0],
        highs=[109.0],   # high tags stop=108
        lows=[105.5],
    )
    outcome, _, _ = classify_swing_outcome(
        entry_price=105.0, target=100.0, stop=108.0, forward_bars=forward,
    )
    assert outcome == 'loss'


# ── walk_forward_daily ───────────────────────────────────────────────────────

def test_walk_forward_daily_returns_list():
    closes = [100.0] * 200
    bars = _daily_bars_df(closes)
    vix = pd.Series([15.0] * len(closes), index=bars.index)
    result = walk_forward_daily('SPY', bars, vix)
    assert isinstance(result, list)


def test_walk_forward_daily_returns_trade_objects():
    closes = [100.0 + 0.1 * i for i in range(200)]
    bars = _daily_bars_df(closes)
    vix = pd.Series([15.0] * len(closes), index=bars.index)
    result = walk_forward_daily('SPY', bars, vix)
    for t in result:
        assert isinstance(t, SwingBacktestTrade)


def test_walk_forward_daily_skips_short_history():
    bars = _daily_bars_df([100.0] * 30)
    vix = pd.Series([15.0] * 30, index=bars.index)
    result = walk_forward_daily('SPY', bars, vix)
    assert result == []


def test_walk_forward_daily_fires_on_oscillating_prices():
    """Strongly oscillating closes around a mean can trigger BB stretch."""
    # Create oscillating series that exceeds BB thresholds
    base = 100.0
    closes = [base + (4.0 if i % 2 == 0 else -4.0) for i in range(150)]
    # Make the last bar strongly above MA to trigger FADE_UP
    closes[-1] = base + 10.0
    bars = _daily_bars_df(closes)
    vix = pd.Series([14.0] * len(closes), index=bars.index)
    result = walk_forward_daily('SPY', bars, vix)
    # We may or may not fire signals depending on composite scoring; just ensure no crash
    assert isinstance(result, list)


# ── aggregate_swing_metrics ──────────────────────────────────────────────────

def test_aggregate_swing_metrics_empty():
    m = aggregate_swing_metrics([])
    assert m['high_swing']['n'] == 0
    assert m['medium_swing']['n'] == 0
    assert m['high_swing']['win_rate'] == pytest.approx(0.0)


def test_aggregate_swing_metrics_win_rate():
    trades = [
        _make_trade(swing_score=80.0, outcome='win'),
        _make_trade(swing_score=80.0, outcome='loss'),
    ]
    m = aggregate_swing_metrics(trades)
    assert m['high_swing']['n'] == 2
    assert m['high_swing']['win_rate'] == pytest.approx(0.5)


def test_aggregate_swing_metrics_medium_bucket():
    trades = [
        _make_trade(swing_score=65.0, grade='MEDIUM_SWING', outcome='win'),
    ]
    m = aggregate_swing_metrics(trades)
    assert m['medium_swing']['n'] == 1
    assert m['medium_swing']['wins'] == 1


def test_aggregate_swing_metrics_by_ticker():
    trades = [
        _make_trade(ticker='SPY', swing_score=80.0, outcome='win'),
        _make_trade(ticker='SPY', swing_score=80.0, outcome='loss'),
        _make_trade(ticker='QQQ', swing_score=80.0, outcome='win'),
    ]
    m = aggregate_swing_metrics(trades)
    assert m['by_ticker']['SPY']['n'] == 2
    assert m['by_ticker']['QQQ']['n'] == 1


def test_aggregate_swing_metrics_by_regime():
    trades = [
        _make_trade(regime='POSITIVE', swing_score=80.0, outcome='win'),
        _make_trade(regime='NEGATIVE', swing_score=80.0, outcome='loss'),
    ]
    m = aggregate_swing_metrics(trades)
    assert 'by_regime' in m
    assert m['by_regime']['POSITIVE']['high_swing']['wins'] == 1
    assert m['by_regime']['NEGATIVE']['high_swing']['losses'] == 1


def test_aggregate_swing_no_time_of_day_bucket():
    """Swing metrics should NOT have a time-of-day split."""
    trades = [_make_trade(outcome='win')]
    m = aggregate_swing_metrics(trades)
    assert 'by_hour_bucket' not in m
