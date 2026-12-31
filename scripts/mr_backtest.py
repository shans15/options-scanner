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


def build_loader(days: int = 90):
    """Return loader(ticker) → (bars_5m_df, vix_series_aligned_to_bars).

    - bars: fetched via fetch_intraday_history_5m_with_fallback (Schwab primary,
      yahooquery fallback, both cached to cache/mr/{ticker}_5m_{days}d_{today}.parquet)
    - vix_series: daily VIX close (from load_or_fetch_vix_daily) forward-filled
      onto every 5-min bar timestamp
    """
    from data.sources.factory import default_sources
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    from data.sources.vix_history import load_or_fetch_vix_daily
    from datetime import date
    import pandas as pd

    sources = default_sources()
    schwab = next((s for s in sources if s.__class__.__name__ == 'SchwabSource'), sources[0])
    cache_dir = Path('cache/mr')
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Pre-fetch VIX once (it's shared across all tickers)
    try:
        vix_daily = load_or_fetch_vix_daily(cache_dir, days=days + 30)
    except Exception as exc:
        print(f'WARN: VIX unavailable ({exc}); using constant 16 fallback')
        vix_daily = None

    def loader(ticker: str):
        today_iso = date.today().isoformat()
        cache_path = cache_dir / f'{ticker}_5m_{days}d_{today_iso}.parquet'
        if cache_path.exists():
            bars = pd.read_parquet(cache_path)
        else:
            bars = fetch_intraday_history_5m_with_fallback(schwab, ticker, days=days)
            if not bars.empty:
                bars.to_parquet(cache_path)
        # Align VIX daily to bar-level via forward fill
        if vix_daily is not None and not bars.empty:
            vix_at_bars = vix_daily.reindex(
                bars.index.tz_convert('UTC') if bars.index.tz else bars.index,
                method='ffill',
            )
            if vix_at_bars.isna().all():
                vix_at_bars = pd.Series([16.0] * len(bars), index=bars.index)
        else:
            vix_at_bars = pd.Series([16.0] * len(bars), index=bars.index)
        return bars, vix_at_bars

    return loader


def run_backtest(tickers: list, loader, output_path: str, regime_fn=None) -> int:
    all_trades = []
    # Counter for ticker-days where regime_fn returned a non-standard value (abstained to approx)
    abstained_counter = [0]

    wrapped_regime_fn = None
    if regime_fn is not None:
        def wrapped_regime_fn(ticker, day):
            result = regime_fn(ticker, day)
            if result not in ('POSITIVE', 'NEGATIVE'):
                abstained_counter[0] += 1
            return result

    for t in tickers:
        try:
            bars, vix = loader(t)
        except Exception as exc:
            print(f'SKIP {t}: {exc}')
            continue
        trades = walk_forward(ticker=t, bars=bars, vix_series=vix, regime_fn=wrapped_regime_fn)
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

    if regime_fn is not None:
        print(f'GEX real mode: {abstained_counter[0]} ticker-days abstained to approx')
    print()
    print('=== MR BACKTEST SUMMARY ===')
    for bucket in ('high_mr', 'medium_mr'):
        m = metrics[bucket]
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
    p.add_argument('--gex', choices=['real', 'approx'], default='approx',
                   help='backtest GEX regime: real (UW daily) or approx (VIX+range proxy)')
    args = p.parse_args(argv)

    if args.output is None:
        today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        args.output = DEFAULT_OUTPUT_TEMPLATE.format(date=today)

    regime_fn = None
    if args.gex == 'real':
        from data.sources.unusual_whales import UnusualWhalesClient
        uw = UnusualWhalesClient(cache_ttl_seconds=30 * 86400)
        def regime_fn(ticker, day):
            return 'POSITIVE' if uw.gex_regime_daily(ticker, day.isoformat()) > 0 else 'NEGATIVE'

    tickers = load_universe(args.universe)
    loader = build_loader(days=args.days)
    return run_backtest(tickers=tickers, loader=loader, output_path=args.output, regime_fn=regime_fn)


if __name__ == '__main__':
    raise SystemExit(main())
