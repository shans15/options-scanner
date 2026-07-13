"""mr_scan CLI tests. All external I/O mocked."""
from __future__ import annotations
import json
from datetime import date
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts import mr_scan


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


def test_load_universe_reads_json_and_returns_tickers(tmp_path):
    p = tmp_path / 'u.json'
    p.write_text(json.dumps({'name': 'u', 'tickers': ['SPY', 'QQQ']}))
    assert mr_scan.load_universe(str(p)) == ['SPY', 'QQQ']


def test_run_scan_writes_output_json(tmp_path):
    """run_scan writes the report to output_path and returns exit 0."""
    bars = _bars()
    ctx = _Ctx('SPY', 452.95, +1e9, 440.0,
               supply_zones=[_Zone(453.5, 3e8, +0.001)],
               demand_zones=[], chain_size=100)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[])

    out_path = tmp_path / 'out.json'
    rc = mr_scan.run_scan(
        tickers=['SPY'],
        fetch_bars=fetch_bars,
        fetch_gex_context=fetch_ctx,
        fetch_chain=fetch_chain,
        output_path=str(out_path),
    )
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert payload['universe_size'] == 1
    assert payload['signals'][0]['ticker'] == 'SPY'


def test_main_reads_universe_and_writes_output(tmp_path, monkeypatch):
    """End-to-end: universe file → run_scan → output file."""
    universe_path = tmp_path / 'u.json'
    universe_path.write_text(json.dumps({'name': 'u', 'tickers': ['SPY']}))
    out_path = tmp_path / 'out.json'

    bars = _bars()
    ctx = _Ctx('SPY', 452.95, +1e9, 440.0,
               supply_zones=[_Zone(453.5, 3e8, +0.001)],
               demand_zones=[], chain_size=100)

    with patch.object(mr_scan, 'build_fetchers', return_value=(
            MagicMock(return_value=bars),
            MagicMock(return_value=ctx),
            MagicMock(return_value=[]))):
        rc = mr_scan.main([
            '--universe', str(universe_path),
            '--output', str(out_path),
        ])
    assert rc == 0
    assert out_path.exists()
