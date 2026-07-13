"""Orchestrator glues data fetching + factor computation + signal assembly."""
from __future__ import annotations
from datetime import date
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data.sources.base import RawContract
from domain.mr.orchestrator import scan_ticker
from domain.mr.types import MrSignal


def _bars_5m(n_bars: int, base_price: float, trend: float):
    idx = pd.date_range('2026-07-12 09:30', periods=n_bars, freq='5min', tz='US/Eastern')
    closes = [base_price + trend * i for i in range(n_bars)]
    return pd.DataFrame({
        'open': closes, 'high': [c + 0.1 for c in closes],
        'low': [c - 0.1 for c in closes], 'close': closes,
        'volume': [10_000] * n_bars,
    }, index=idx)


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


def _stretched_scenario():
    """Spot far above VWAP + strong up-trend RSI + positive GEX + supply wall."""
    bars = _bars_5m(60, base_price=450.0, trend=0.05)
    ctx = _Ctx(
        ticker='SPY', spot=453.5,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[_Zone(strike=454.5, gex_dollars=3e8, distance_pct=+0.002)],
        demand_zones=[], chain_size=100,
    )
    return bars, ctx


def test_scan_ticker_returns_mr_signal_on_high_setup(monkeypatch):
    bars, ctx = _stretched_scenario()
    contract = RawContract(
        ticker='SPY', expiration=date(2026, 7, 12), strike=453.5, option_type='put',
        bid=1.20, ask=1.28, volume=1000, open_interest=5000,
        implied_volatility=0.18, dte=0, spot_price=453.5,
    )
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[contract])

    signal = scan_ticker(
        ticker='SPY',
        fetch_bars=fetch_bars,
        fetch_gex_context=fetch_ctx,
        fetch_chain=fetch_chain,
    )
    assert isinstance(signal, MrSignal)
    assert signal.ticker == 'SPY'
    assert signal.grade in ('HIGH_MR', 'MEDIUM_MR')
    assert signal.direction == 'FADE_UP'


def test_scan_ticker_returns_skip_dict_when_bars_missing():
    fetch_bars = MagicMock(side_effect=RuntimeError('no bars'))
    fetch_ctx = MagicMock()
    fetch_chain = MagicMock()
    result = scan_ticker(
        ticker='SPY',
        fetch_bars=fetch_bars, fetch_gex_context=fetch_ctx, fetch_chain=fetch_chain,
    )
    assert isinstance(result, dict)
    assert result['ticker'] == 'SPY'
    assert 'reason' in result


def test_scan_ticker_omits_contract_when_chain_empty():
    bars, ctx = _stretched_scenario()
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[])
    signal = scan_ticker(
        ticker='SPY',
        fetch_bars=fetch_bars, fetch_gex_context=fetch_ctx, fetch_chain=fetch_chain,
    )
    assert isinstance(signal, MrSignal)
    assert signal.contract is None
