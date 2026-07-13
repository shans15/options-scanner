"""Intraday MR Scanner — full universe scan CLI.

Usage:
    python -m scripts.mr_scan
    python -m scripts.mr_scan --universe data/universe/mr_universe.json
    python -m scripts.mr_scan --output output/mr/latest.json
    python -m scripts.mr_scan --high-only     # print only HIGH_MR to stdout
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

from domain.mr.orchestrator import scan_ticker
from domain.mr.report import build_report, report_to_json


DEFAULT_UNIVERSE = 'data/universe/mr_universe.json'
DEFAULT_OUTPUT = 'output/mr/latest.json'


def load_universe(path: str) -> list:
    with open(path) as f:
        data = json.load(f)
    return [t.upper() for t in data['tickers']]


def build_fetchers():
    """Return (fetch_bars, fetch_gex_context, fetch_chain) closures."""
    from data.sources.factory import default_sources
    from data.sources.intraday_bars import fetch_intraday_bars_5m
    from data.fallback import fetch_with_fallback
    from domain.gex.compute import build_context

    sources = default_sources()
    # Schwab is expected to be first source when creds available; if not, first
    # source may still work for chain/spot (yahooquery) but 5-min bars require Schwab.
    schwab = next((s for s in sources if s.__class__.__name__ == 'SchwabSource'), sources[0])

    def fetch_bars(ticker: str):
        return fetch_intraday_bars_5m(schwab, ticker)

    def fetch_gex_context(ticker: str):
        chain = fetch_with_fallback(sources, 'fetch_option_chain', ticker)
        try:
            spot = fetch_with_fallback(sources, 'fetch_spot', ticker)
        except Exception:
            spot = chain[0].spot_price if chain else 0.0
        return build_context(ticker=ticker, chain=chain, spot=spot, max_dte=7)

    def fetch_chain(ticker: str):
        return fetch_with_fallback(sources, 'fetch_option_chain', ticker)

    return fetch_bars, fetch_gex_context, fetch_chain


def _print_signal_line(sig, high_only: bool) -> None:
    if high_only and sig.grade != 'HIGH_MR':
        return
    line = (
        f"{sig.ticker:<6} {sig.grade:<10} {sig.direction:<10} "
        f"comp={sig.composite.composite:5.1f}  "
        f"vwap_z={sig.vwap_factor.z_score:+5.2f}  rsi={sig.rsi_factor.rsi:5.1f}  "
        f"gex={sig.gex_factor.regime}"
    )
    if sig.contract is not None:
        line += (f"  contract={sig.contract.option_type[0].upper()}{int(sig.contract.strike)} "
                 f"mid=${sig.contract.mid:.2f} d={sig.contract.delta:.2f}")
    print(line)


def run_scan(
    tickers: list,
    fetch_bars,
    fetch_gex_context,
    fetch_chain,
    output_path: str,
    high_only: bool = False,
) -> int:
    signals = []
    skipped = []
    for t in tickers:
        result = scan_ticker(t, fetch_bars, fetch_gex_context, fetch_chain)
        if isinstance(result, dict):
            skipped.append(result)
            continue
        signals.append(result)
        _print_signal_line(result, high_only=high_only)

    report = build_report(
        universe='mr_universe',
        universe_size=len(tickers),
        signals=signals,
        skipped=skipped,
        now_iso=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(report_to_json(report))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Intraday Mean-Reversion Scanner')
    p.add_argument('--universe', default=DEFAULT_UNIVERSE)
    p.add_argument('--output', default=DEFAULT_OUTPUT)
    p.add_argument('--high-only', action='store_true',
                   help='Print only HIGH_MR signals to stdout (full report always written)')
    args = p.parse_args(argv)

    tickers = load_universe(args.universe)
    fetch_bars, fetch_ctx, fetch_chain = build_fetchers()
    return run_scan(
        tickers=tickers,
        fetch_bars=fetch_bars,
        fetch_gex_context=fetch_ctx,
        fetch_chain=fetch_chain,
        output_path=args.output,
        high_only=args.high_only,
    )


if __name__ == '__main__':
    raise SystemExit(main())
