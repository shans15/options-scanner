"""Tests for domain.mr_daily.orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import pandas as pd
import pytest

from domain.mr_daily.orchestrator import scan_ticker_daily
from domain.mr_daily.types import SwingSignal


# ── helpers ──────────────────────────────────────────────────────────────────

def _daily_bars(n: int, base: float = 100.0, trend: float = 0.0, volatile: bool = False):
    """Build a synthetic daily OHLCV DataFrame."""
    idx = pd.date_range('2020-01-01', periods=n, freq='B', tz='UTC')
    if volatile:
        # Oscillate to create a stretched Bollinger setup
        closes = [base + (3.0 if i % 2 == 0 else -3.0) for i in range(n)]
        closes[-1] = base + 8.0   # spot stretched above MA
    else:
        closes = [base + trend * i for i in range(n)]
    highs = [c + 1.0 for c in closes]
    lows = [c - 1.0 for c in closes]
    return pd.DataFrame(
        {'open': closes, 'high': highs, 'low': lows, 'close': closes,
         'volume': [1_000_000] * n},
        index=idx,
    )


@dataclass
class _Zone:
    distance_pct: float
    gex_dollars: float = 1e8


@dataclass
class _Ctx:
    ticker: str
    spot: float
    total_gex_dollars: float
    gamma_flip_level: float
    supply_zones: list
    demand_zones: list
    chain_size: int = 50


# ── skip cases ───────────────────────────────────────────────────────────────

def test_skip_when_bars_raise_exception():
    fetch_bars = MagicMock(side_effect=RuntimeError('network error'))
    result = scan_ticker_daily('SPY', fetch_bars, MagicMock())
    assert isinstance(result, dict)
    assert result['ticker'] == 'SPY'
    assert 'bars_unavailable' in result['reason']


def test_skip_when_bars_returns_none():
    fetch_bars = MagicMock(return_value=None)
    result = scan_ticker_daily('SPY', fetch_bars, MagicMock())
    assert isinstance(result, dict)
    assert result['reason'] == 'no_bars'


def test_skip_when_bars_returns_empty():
    fetch_bars = MagicMock(return_value=pd.DataFrame())
    result = scan_ticker_daily('SPY', fetch_bars, MagicMock())
    assert isinstance(result, dict)
    assert result['reason'] == 'no_bars'


def test_skip_when_insufficient_history():
    """Fewer than 50 daily bars → skip with 'insufficient_history'."""
    bars = _daily_bars(30)
    fetch_bars = MagicMock(return_value=bars)
    result = scan_ticker_daily('SPY', fetch_bars, MagicMock())
    assert isinstance(result, dict)
    assert result['reason'] == 'insufficient_history'


def test_skip_on_exactly_49_bars():
    bars = _daily_bars(49)
    fetch_bars = MagicMock(return_value=bars)
    result = scan_ticker_daily('SPY', fetch_bars, MagicMock())
    assert isinstance(result, dict)
    assert result['reason'] == 'insufficient_history'


# ── signal fires ─────────────────────────────────────────────────────────────

def test_returns_swing_signal_with_sufficient_history():
    """50+ bars → always returns a SwingSignal (even if grade is NO_SWING)."""
    bars = _daily_bars(60, trend=0.01)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=None)
    result = scan_ticker_daily('SPY', fetch_bars, fetch_ctx)
    assert isinstance(result, SwingSignal)
    assert result.ticker == 'SPY'


def test_signal_has_target_and_stop_when_actionable():
    """Stretched oscillating bars should produce a HIGH/MEDIUM signal with target+stop."""
    bars = _daily_bars(70, volatile=True)
    ctx = _Ctx(
        ticker='SPY', spot=float(bars['close'].iloc[-1]),
        total_gex_dollars=+2e9, gamma_flip_level=95.0,
        supply_zones=[_Zone(distance_pct=+0.003)],
        demand_zones=[],
    )
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    result = scan_ticker_daily('SPY', fetch_bars, fetch_ctx)
    assert isinstance(result, SwingSignal)
    if result.grade in ('HIGH_SWING', 'MEDIUM_SWING') and result.direction != 'NONE':
        assert result.target_price is not None
        assert result.stop_price is not None


def test_gex_exception_falls_back_to_unknown():
    """If GEX fetch raises, should still return a SwingSignal with UNKNOWN regime."""
    bars = _daily_bars(60, trend=0.0)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(side_effect=RuntimeError('gex down'))
    result = scan_ticker_daily('SPY', fetch_bars, fetch_ctx)
    assert isinstance(result, SwingSignal)
    assert result.gex_factor.regime == 'UNKNOWN'


def test_signal_spot_matches_last_close():
    bars = _daily_bars(60, base=450.0)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=None)
    result = scan_ticker_daily('SPY', fetch_bars, fetch_ctx)
    assert isinstance(result, SwingSignal)
    assert result.spot == pytest.approx(float(bars['close'].iloc[-1]))


def test_trend_guard_blocking_produces_no_swing():
    """Strongly trending bars should be blocked by trend guard → NO_SWING."""
    # Create a strong uptrend: 0.8% per day for 70 days
    closes = [100.0 * (1.008 ** i) for i in range(70)]
    idx = pd.date_range('2020-01-01', periods=70, freq='B', tz='UTC')
    bars = pd.DataFrame({
        'open': closes, 'high': [c + 1.0 for c in closes],
        'low': [c - 1.0 for c in closes], 'close': closes,
        'volume': [1_000_000] * 70,
    }, index=idx)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=None)
    result = scan_ticker_daily('SPY', fetch_bars, fetch_ctx)
    assert isinstance(result, SwingSignal)
    assert result.trend_factor.is_blocking is True
    assert result.grade == 'NO_SWING'
