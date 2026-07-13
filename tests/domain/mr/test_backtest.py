"""Walk-forward backtest tests. Historical GEX regime is approximated
from spot direction + VIX proxy (see backtest.approximate_gex_regime)."""
from __future__ import annotations
import pandas as pd
import pytest

from domain.mr.backtest import (
    walk_forward, classify_outcome, approximate_gex_regime,
    aggregate_metrics, BacktestTrade,
)


def _bars_intraday_and_next(n_intraday, next_bars):
    """Build (bars_up_to_signal, forward_bars) pair for testing outcome classification."""
    idx1 = pd.date_range('2026-07-01 09:30', periods=n_intraday, freq='5min', tz='US/Eastern')
    closes1 = [100.0 + 0.05 * i for i in range(n_intraday)]
    df1 = pd.DataFrame({
        'open': closes1, 'high': [c+0.1 for c in closes1],
        'low': [c-0.1 for c in closes1], 'close': closes1,
        'volume': [10_000]*n_intraday,
    }, index=idx1)
    idx2 = pd.date_range(idx1[-1] + pd.Timedelta('5min'), periods=len(next_bars), freq='5min', tz='US/Eastern')
    df2 = pd.DataFrame({
        'open': next_bars, 'high': [c+0.1 for c in next_bars],
        'low': [c-0.1 for c in next_bars], 'close': next_bars,
        'volume': [10_000]*len(next_bars),
    }, index=idx2)
    return df1, df2


def test_classify_outcome_win_when_price_returns_to_vwap_before_stop():
    """FADE_UP: signal at $105, VWAP $100. Forward bars pull back to $100 → win."""
    _, forward = _bars_intraday_and_next(1, [104.5, 103.0, 101.0, 100.0, 100.2])
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_closes=list(forward['close']),
    )
    assert result == 'win'


def test_classify_outcome_loss_when_price_hits_stop_first():
    """FADE_UP: signal at $105, stop $106.5. Price runs to $107 first → loss."""
    _, forward = _bars_intraday_and_next(1, [105.5, 106.0, 106.8, 107.0])
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_closes=list(forward['close']),
    )
    assert result == 'loss'


def test_classify_outcome_timeout_when_neither_hit():
    _, forward = _bars_intraday_and_next(1, [105.1, 105.2, 105.05, 105.0])
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_closes=list(forward['close']),
    )
    assert result == 'timeout'


def test_classify_outcome_win_intra_bar_when_low_tags_target():
    """FADE_UP: spot $105, target $100. Forward bar closes $102 but its low
    tagged $99.5 intra-bar → should be a win using forward_bars path."""
    idx = pd.date_range('2026-07-01 14:00', periods=1, freq='5min', tz='US/Eastern')
    bar = pd.DataFrame({
        'open': [104.0], 'high': [104.2], 'low': [99.5], 'close': [102.0],
        'volume': [10_000],
    }, index=idx)
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_bars=bar,
    )
    assert result == 'win'


def test_classify_outcome_loss_intra_bar_when_high_tags_stop():
    """FADE_UP: spot $105, stop $106.6. Forward bar closes $104 but its high
    tagged $107 intra-bar → loss."""
    idx = pd.date_range('2026-07-01 14:00', periods=1, freq='5min', tz='US/Eastern')
    bar = pd.DataFrame({
        'open': [105.5], 'high': [107.0], 'low': [104.0], 'close': [104.5],
        'volume': [10_000],
    }, index=idx)
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_bars=bar,
    )
    assert result == 'loss'


def test_classify_outcome_both_tagged_same_bar_is_loss():
    """Conservative convention: if a bar's range spans both target and stop,
    resolve as loss (assume stop hit first)."""
    idx = pd.date_range('2026-07-01 14:00', periods=1, freq='5min', tz='US/Eastern')
    bar = pd.DataFrame({
        'open': [105.0], 'high': [107.0], 'low': [99.5], 'close': [105.0],
        'volume': [10_000],
    }, index=idx)
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_bars=bar,
    )
    assert result == 'loss'


def test_approximate_gex_regime_positive_when_low_vix():
    """Low VIX + range-bound day → POSITIVE regime approximation."""
    closes = pd.Series([100.0 + (i % 3 - 1) * 0.2 for i in range(78)])   # range-bound
    regime = approximate_gex_regime(closes, vix=13.0)
    assert regime == 'POSITIVE'


def test_approximate_gex_regime_negative_when_high_vix_or_trending():
    """High VIX or strongly trending day → NEGATIVE regime approximation."""
    closes = pd.Series([100.0 + 0.5 * i for i in range(78)])   # strong up-trend
    regime = approximate_gex_regime(closes, vix=25.0)
    assert regime == 'NEGATIVE'


def test_walk_forward_returns_list_of_backtest_trades():
    """Given synthetic multi-day history, walk_forward returns a list of trades."""
    days = 3
    total_bars = 78 * days   # 78 5-min bars per regular session
    prices = [100.0 + i * 0.02 for i in range(total_bars)]
    idx = pd.date_range('2026-07-01 09:30', periods=total_bars, freq='5min', tz='US/Eastern')
    bars = pd.DataFrame({
        'open': prices, 'high': [c+0.1 for c in prices],
        'low': [c-0.1 for c in prices], 'close': prices,
        'volume': [10_000]*total_bars,
    }, index=idx)
    trades = walk_forward(ticker='SPY', bars=bars, vix_series=pd.Series([15.0]*total_bars, index=idx))
    assert isinstance(trades, list)
    for t in trades:
        assert isinstance(t, BacktestTrade)


def test_aggregate_metrics_computes_win_rate_by_bucket():
    trades = [
        BacktestTrade(ticker='SPY', ts='2026-07-01T10:00:00Z',
                      regime='POSITIVE', mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='win', forward_return_pct=-4.5),
        BacktestTrade(ticker='SPY', ts='2026-07-01T13:00:00Z',
                      regime='POSITIVE', mr_score=78.0, direction='FADE_DOWN',
                      entry_price=100.0, target_price=105.0, stop_price=98.5,
                      outcome='loss', forward_return_pct=-1.5),
        BacktestTrade(ticker='QQQ', ts='2026-07-02T10:00:00Z',
                      regime='NEGATIVE', mr_score=65.0, direction='FADE_UP',
                      entry_price=350.0, target_price=345.0, stop_price=355.0,
                      outcome='win', forward_return_pct=-1.4),
    ]
    m = aggregate_metrics(trades)
    assert m['high_mr']['n'] == 2
    assert m['high_mr']['wins'] == 1
    assert m['high_mr']['win_rate'] == pytest.approx(0.5, abs=0.01)
    assert m['medium_mr']['n'] == 1


def test_aggregate_metrics_produces_per_ticker_breakdown():
    trades = [
        BacktestTrade(ticker='SPY', ts='2026-07-01T14:00:00Z',
                      regime='POSITIVE', mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='win', forward_return_pct=-4.5),
        BacktestTrade(ticker='SPY', ts='2026-07-01T17:00:00Z',
                      regime='POSITIVE', mr_score=78.0, direction='FADE_DOWN',
                      entry_price=100.0, target_price=105.0, stop_price=98.5,
                      outcome='loss', forward_return_pct=-1.5),
        BacktestTrade(ticker='QQQ', ts='2026-07-02T14:00:00Z',
                      regime='NEGATIVE', mr_score=65.0, direction='FADE_UP',
                      entry_price=350.0, target_price=345.0, stop_price=355.0,
                      outcome='win', forward_return_pct=-1.4),
    ]
    m = aggregate_metrics(trades)
    assert 'by_ticker' in m
    assert m['by_ticker']['SPY']['n'] == 2
    assert m['by_ticker']['SPY']['wins'] == 1
    assert m['by_ticker']['SPY']['win_rate'] == pytest.approx(0.5)
    assert m['by_ticker']['QQQ']['n'] == 1


def test_aggregate_metrics_splits_by_regime():
    trades = [
        BacktestTrade(ticker='SPY', ts='2026-07-01T14:00:00Z',
                      regime='POSITIVE', mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='win', forward_return_pct=-4.5),
        BacktestTrade(ticker='SPY', ts='2026-07-02T14:00:00Z',
                      regime='NEGATIVE', mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='loss', forward_return_pct=+1.5),
    ]
    m = aggregate_metrics(trades)
    assert 'by_regime' in m
    assert m['by_regime']['POSITIVE']['high_mr']['n'] == 1
    assert m['by_regime']['POSITIVE']['high_mr']['wins'] == 1
    assert m['by_regime']['NEGATIVE']['high_mr']['wins'] == 0


def test_aggregate_metrics_splits_by_hour_bucket():
    """UTC 14:00 = ET 10:00 (morning); UTC 17:00 = ET 13:00 (midday); UTC 19:00 = ET 15:00 (afternoon)."""
    trades = [
        BacktestTrade(ticker='SPY', ts='2026-07-01T14:00:00Z',
                      regime='POSITIVE', mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='win', forward_return_pct=-4.5),
        BacktestTrade(ticker='SPY', ts='2026-07-01T17:00:00Z',
                      regime='POSITIVE', mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='loss', forward_return_pct=+1.5),
        BacktestTrade(ticker='SPY', ts='2026-07-01T19:00:00Z',
                      regime='POSITIVE', mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='win', forward_return_pct=-4.5),
    ]
    m = aggregate_metrics(trades)
    assert 'by_hour_bucket' in m
    assert m['by_hour_bucket']['morning']['n'] == 1
    assert m['by_hour_bucket']['midday']['n'] == 1
    assert m['by_hour_bucket']['afternoon']['n'] == 1
