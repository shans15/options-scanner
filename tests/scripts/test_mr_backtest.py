"""mr_backtest CLI tests."""
from __future__ import annotations
import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts import mr_backtest


def _synth_bars(days=3):
    total = 78 * days
    idx = pd.date_range('2026-07-01 09:30', periods=total, freq='5min', tz='US/Eastern')
    prices = [100.0 + 0.02 * i for i in range(total)]
    return pd.DataFrame({
        'open': prices, 'high': [c+0.1 for c in prices],
        'low': [c-0.1 for c in prices], 'close': prices,
        'volume': [10_000]*total,
    }, index=idx)


def test_run_backtest_writes_report_json(tmp_path):
    tickers = ['SPY']
    out_path = tmp_path / 'bt.json'
    bars = _synth_bars()
    vix = pd.Series([15.0] * len(bars), index=bars.index)

    def fake_load(ticker):
        return bars, vix

    rc = mr_backtest.run_backtest(
        tickers=tickers,
        loader=fake_load,
        output_path=str(out_path),
    )
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert 'buckets' in payload
    assert 'universe' in payload
    assert payload['universe'] == tickers


def test_main_reads_universe_and_writes_report(tmp_path):
    universe_path = tmp_path / 'u.json'
    universe_path.write_text(json.dumps({'name': 'u', 'tickers': ['SPY']}))
    out_path = tmp_path / 'bt.json'

    bars = _synth_bars()
    vix = pd.Series([15.0] * len(bars), index=bars.index)

    with patch.object(mr_backtest, 'build_loader', return_value=lambda t: (bars, vix)):
        rc = mr_backtest.main([
            '--universe', str(universe_path),
            '--output', str(out_path),
            '--days', '3',
        ])
    assert rc == 0
    assert out_path.exists()
