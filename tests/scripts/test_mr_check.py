"""mr_check CLI — single-ticker deep dive."""
from __future__ import annotations
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pandas as pd

from scripts import mr_check


@dataclass
class _Zone:
    strike: float
    gex_dollars: float
    distance_pct: float


@dataclass
class _Ctx:
    ticker: str
    spot: float
    total_gex_dollars: float
    gamma_flip_level: float | None
    supply_zones: list
    demand_zones: list
    chain_size: int


def _bars(n=60):
    closes = [450.0 + 0.05 * i for i in range(n)]
    return pd.DataFrame({
        'open': closes, 'high': [c + 0.1 for c in closes],
        'low': [c - 0.1 for c in closes], 'close': closes,
        'volume': [10_000] * n,
    }, index=pd.date_range('2026-07-12 09:30', periods=n, freq='5min', tz='US/Eastern'))


def test_main_prints_breakdown_for_ticker(capsys):
    bars = _bars()
    ctx = _Ctx('SPY', 452.95, +1e9, 440.0,
               supply_zones=[_Zone(453.5, 3e8, +0.001)],
               demand_zones=[], chain_size=100)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[])
    with patch.object(mr_check, 'build_fetchers', return_value=(fetch_bars, fetch_ctx, fetch_chain)):
        rc = mr_check.main(['SPY'])
    assert rc == 0
    out = capsys.readouterr().out
    assert 'SPY' in out
    assert 'VWAP' in out or 'vwap' in out.lower()
    assert 'RSI' in out or 'rsi' in out.lower()
    assert 'GEX' in out or 'gex' in out.lower()


def test_main_returns_1_when_ticker_skipped(capsys):
    fetch_bars = MagicMock(side_effect=RuntimeError('no bars'))
    fetch_ctx = MagicMock()
    fetch_chain = MagicMock()
    with patch.object(mr_check, 'build_fetchers', return_value=(fetch_bars, fetch_ctx, fetch_chain)):
        rc = mr_check.main(['SPY'])
    assert rc == 1
