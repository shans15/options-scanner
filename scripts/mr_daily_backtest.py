"""Swing / multi-day MR historical backtest CLI.

Usage:
    python -m scripts.mr_daily_backtest --days 400
    python -m scripts.mr_daily_backtest --universe data/universe/mr_universe.json
    python -m scripts.mr_daily_backtest --output output/mr_daily/backtest_2026-07-12.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone, date
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

from domain.mr_daily.backtest import (
    walk_forward_daily,
    aggregate_swing_metrics,
    SwingBacktestTrade,
)


DEFAULT_UNIVERSE = 'data/universe/mr_universe.json'
DEFAULT_OUTPUT_TEMPLATE = 'output/mr_daily/backtest_{date}.json'


def load_universe(path: str) -> list:
    """Load ticker list from a JSON universe file."""
    with open(path) as f:
        data = json.load(f)
    return [t.upper() for t in data['tickers']]


def build_loader(days: int = 400):
    """Return loader(ticker) → (daily_bars_df, vix_series).

    - daily_bars: via data.fallback.fetch_with_fallback(sources,
      'fetch_price_history_ohlcv', ticker, lookback_days=days)
    - vix: via data.sources.vix_history.load_or_fetch_vix_daily(cache_dir, days)
    - Both normalized to tz-aware UTC index.
    """
    from data.sources.factory import default_sources
    from data.fallback import fetch_with_fallback
    from data.sources.vix_history import load_or_fetch_vix_daily
    import pandas as pd

    sources = default_sources()
    cache_dir = Path('cache/mr_daily')
    cache_dir.mkdir(parents=True, exist_ok=True)

    today_iso = date.today().isoformat()

    # Pre-fetch VIX once (shared across all tickers)
    try:
        vix_daily = load_or_fetch_vix_daily(cache_dir, days=days + 30)
    except Exception as exc:
        print(f'WARN: VIX unavailable ({exc}); using constant 16 fallback')
        vix_daily = None

    def loader(ticker: str):
        cache_path = cache_dir / f'{ticker}_daily_{days}d_{today_iso}.parquet'
        if cache_path.exists():
            bars = pd.read_parquet(cache_path)
        else:
            bars = fetch_with_fallback(
                sources,
                'fetch_price_history_ohlcv',
                ticker,
                lookback_days=days,
            )
            if bars is not None and not bars.empty:
                bars.to_parquet(cache_path)

        if bars is None or bars.empty:
            raise ValueError(f'No daily bars returned for {ticker}')

        # Normalize to tz-aware UTC
        if bars.index.tz is None:
            bars.index = bars.index.tz_localize('UTC')
        else:
            bars.index = bars.index.tz_convert('UTC')

        # Align VIX to daily bar index via forward-fill
        if vix_daily is not None:
            vix_at_bars = vix_daily.reindex(bars.index, method='ffill')
            if vix_at_bars.isna().all():
                vix_at_bars = pd.Series([16.0] * len(bars), index=bars.index)
        else:
            vix_at_bars = pd.Series([16.0] * len(bars), index=bars.index)

        return bars, vix_at_bars

    return loader


def run_swing_backtest(tickers: list, loader, output_path: str) -> int:
    """Run walk-forward across all tickers, aggregate, and write JSON report."""
    all_trades: list[SwingBacktestTrade] = []

    for ticker in tickers:
        try:
            bars, vix = loader(ticker)
        except Exception as exc:
            print(f'SKIP {ticker}: {exc}')
            continue

        trades = walk_forward_daily(ticker=ticker, daily_bars=bars, vix_series=vix)
        all_trades.extend(trades)
        print(f'{ticker}: {len(trades)} swing signals fired')

    metrics = aggregate_swing_metrics(all_trades)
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
    print('=== MR DAILY BACKTEST SUMMARY ===')
    for bucket in ('high_swing', 'medium_swing'):
        m = metrics[bucket]
        print(f"  {bucket}: n={m['n']}  wins={m['wins']}  win_rate={m['win_rate']*100:.1f}%")
    print(f'  Report saved to {output_path}')
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Swing / multi-day MR historical backtest')
    p.add_argument('--universe', default=DEFAULT_UNIVERSE)
    p.add_argument(
        '--output', default=None,
        help='Report output path (default: output/mr_daily/backtest_YYYY-MM-DD.json)',
    )
    p.add_argument(
        '--days', type=int, default=400,
        help='Days of history to fetch (default 400; needs 50 warmup + ~350 walk-forward)',
    )
    args = p.parse_args(argv)

    if args.output is None:
        today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        args.output = DEFAULT_OUTPUT_TEMPLATE.format(date=today)

    tickers = load_universe(args.universe)
    loader = build_loader(days=args.days)
    return run_swing_backtest(tickers=tickers, loader=loader, output_path=args.output)


if __name__ == '__main__':
    raise SystemExit(main())
