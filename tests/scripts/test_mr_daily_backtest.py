"""CLI tests for scripts.mr_daily_backtest."""
from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd
import pytest

from scripts import mr_daily_backtest


# ── helpers ──────────────────────────────────────────────────────────────────

def _synth_daily_bars(n: int = 200, base: float = 100.0):
    """Synthetic daily OHLCV DataFrame."""
    idx = pd.date_range('2020-01-01', periods=n, freq='B', tz='UTC')
    closes = [base + 0.05 * i for i in range(n)]
    highs = [c + 1.0 for c in closes]
    lows = [c - 1.0 for c in closes]
    return pd.DataFrame(
        {'open': closes, 'high': highs, 'low': lows, 'close': closes,
         'volume': [500_000] * n},
        index=idx,
    )


def _synth_vix(bars: pd.DataFrame):
    return pd.Series([15.0] * len(bars), index=bars.index)


# ── load_universe ─────────────────────────────────────────────────────────────

def test_load_universe_reads_tickers(tmp_path):
    u = tmp_path / 'u.json'
    u.write_text(json.dumps({'name': 'test', 'tickers': ['SPY', 'QQQ', 'aapl']}))
    result = mr_daily_backtest.load_universe(str(u))
    assert result == ['SPY', 'QQQ', 'AAPL']


# ── run_swing_backtest ────────────────────────────────────────────────────────

def test_run_swing_backtest_writes_json(tmp_path):
    bars = _synth_daily_bars()
    vix = _synth_vix(bars)

    def fake_loader(ticker):
        return bars, vix

    out_path = tmp_path / 'report.json'
    rc = mr_daily_backtest.run_swing_backtest(
        tickers=['SPY'],
        loader=fake_loader,
        output_path=str(out_path),
    )
    assert rc == 0
    assert out_path.exists()
    payload = json.loads(out_path.read_text())
    assert 'buckets' in payload
    assert 'trades' in payload
    assert payload['universe'] == ['SPY']


def test_run_swing_backtest_handles_loader_exception(tmp_path):
    """If loader raises, ticker is skipped and report still written."""
    def bad_loader(ticker):
        raise RuntimeError('network down')

    out_path = tmp_path / 'report.json'
    rc = mr_daily_backtest.run_swing_backtest(
        tickers=['SPY'],
        loader=bad_loader,
        output_path=str(out_path),
    )
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert payload['n_trades'] == 0


def test_run_swing_backtest_creates_output_directory(tmp_path):
    bars = _synth_daily_bars()
    vix = _synth_vix(bars)

    out_path = tmp_path / 'nested' / 'dir' / 'out.json'
    rc = mr_daily_backtest.run_swing_backtest(
        tickers=['SPY'],
        loader=lambda t: (bars, vix),
        output_path=str(out_path),
    )
    assert rc == 0
    assert out_path.exists()


def test_run_swing_backtest_multiple_tickers(tmp_path):
    bars = _synth_daily_bars()
    vix = _synth_vix(bars)

    out_path = tmp_path / 'multi.json'
    rc = mr_daily_backtest.run_swing_backtest(
        tickers=['SPY', 'QQQ', 'IWM'],
        loader=lambda t: (bars, vix),
        output_path=str(out_path),
    )
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert payload['universe'] == ['SPY', 'QQQ', 'IWM']


# ── main ──────────────────────────────────────────────────────────────────────

def test_main_reads_universe_and_writes_report(tmp_path):
    u = tmp_path / 'u.json'
    u.write_text(json.dumps({'name': 'test', 'tickers': ['SPY']}))
    out_path = tmp_path / 'bt.json'

    bars = _synth_daily_bars()
    vix = _synth_vix(bars)

    with patch.object(mr_daily_backtest, 'build_loader', return_value=lambda t: (bars, vix)):
        rc = mr_daily_backtest.main([
            '--universe', str(u),
            '--output', str(out_path),
            '--days', '400',
        ])

    assert rc == 0
    assert out_path.exists()
    payload = json.loads(out_path.read_text())
    assert 'buckets' in payload


def test_main_default_output_path(tmp_path, monkeypatch):
    """When --output not given, script uses template output/mr_daily/backtest_DATE.json."""
    u = tmp_path / 'u.json'
    u.write_text(json.dumps({'name': 'test', 'tickers': ['SPY']}))

    bars = _synth_daily_bars()
    vix = _synth_vix(bars)
    captured = {}

    def fake_run(tickers, loader, output_path):
        captured['output_path'] = output_path
        # Create the file so the test can inspect the path
        from pathlib import Path
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text('{}')
        return 0

    with patch.object(mr_daily_backtest, 'build_loader', return_value=lambda t: (bars, vix)):
        with patch.object(mr_daily_backtest, 'run_swing_backtest', side_effect=fake_run):
            mr_daily_backtest.main(['--universe', str(u), '--days', '400'])

    assert 'output_path' in captured
    assert 'mr_daily' in captured['output_path']
    assert 'backtest_' in captured['output_path']
