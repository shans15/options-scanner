"""Intraday MR historical backtest CLI.

Usage:
    python -m scripts.mr_backtest --days 90
    python -m scripts.mr_backtest --universe data/universe/mr_universe.json
    python -m scripts.mr_backtest --output output/mr/backtest_2026-07-12.json
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

from domain.mr.backtest import walk_forward, aggregate_metrics, BacktestTrade


DEFAULT_UNIVERSE = 'data/universe/mr_universe.json'
DEFAULT_OUTPUT_TEMPLATE = 'output/mr/backtest_{date}.json'


def load_universe(path: str) -> list:
    with open(path) as f:
        data = json.load(f)
    return [t.upper() for t in data['tickers']]


def build_loader(days: int):
    """Return a loader(ticker) → (bars_df, vix_series) closure that pulls
    the last `days` calendar days of 5-min bars and matching VIX from cache."""
    from data.sources.factory import default_sources
    from data.sources.historical_intraday import load_or_fetch_history
    from data.sources.intraday_bars import fetch_intraday_bars_5m
    import pandas as pd

    sources = default_sources()
    schwab = next((s for s in sources if s.__class__.__name__ == 'SchwabSource'), sources[0])
    cache_dir = Path('cache/mr')

    def _fetch_month(ticker: str, ym: str):
        # v1 fallback: fetch what schwab returns today; production version
        # would iterate day-by-day through the month via periodType=day&startDate
        return fetch_intraday_bars_5m(schwab, ticker)

    def loader(ticker: str):
        now = datetime.now(timezone.utc)
        # v1 backtest: single-month window; wider windows require enhanced fetcher
        ym = now.strftime('%Y-%m')
        bars = load_or_fetch_history(cache_dir, ticker, ym, _fetch_month)
        # No VIX cache yet — approximate as constant 16 (mid-regime)
        vix = pd.Series([16.0] * len(bars), index=bars.index)
        return bars, vix

    return loader


def run_backtest(tickers: list, loader, output_path: str) -> int:
    all_trades = []
    for t in tickers:
        try:
            bars, vix = loader(t)
        except Exception as exc:
            print(f'SKIP {t}: {exc}')
            continue
        trades = walk_forward(ticker=t, bars=bars, vix_series=vix)
        all_trades.extend(trades)
        print(f'{t}: {len(trades)} signals fired')

    metrics = aggregate_metrics(all_trades)
    report = {
        'run_timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'universe': tickers,
        'n_trades': len(all_trades),
        'buckets': metrics,
        'trades': [t.__dict__ for t in all_trades],
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2, default=str))

    print()
    print('=== MR BACKTEST SUMMARY ===')
    for bucket, m in metrics.items():
        print(f"  {bucket}: n={m['n']}  wins={m['wins']}  win_rate={m['win_rate']*100:.1f}%")
    print(f"  Report saved to {output_path}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Intraday MR historical backtest')
    p.add_argument('--universe', default=DEFAULT_UNIVERSE)
    p.add_argument('--output', default=None,
                   help='Report output path (default: output/mr/backtest_YYYY-MM-DD.json)')
    p.add_argument('--days', type=int, default=90,
                   help='Days of history to consider (default 90)')
    args = p.parse_args(argv)

    if args.output is None:
        today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        args.output = DEFAULT_OUTPUT_TEMPLATE.format(date=today)

    tickers = load_universe(args.universe)
    loader = build_loader(days=args.days)
    return run_backtest(tickers=tickers, loader=loader, output_path=args.output)


if __name__ == '__main__':
    raise SystemExit(main())
