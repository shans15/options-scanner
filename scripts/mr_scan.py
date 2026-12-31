"""Intraday MR Scanner — full universe scan CLI.

Usage:
    python -m scripts.mr_scan
    python -m scripts.mr_scan --universe data/universe/mr_universe.json
    python -m scripts.mr_scan --output output/mr/latest.json
    python -m scripts.mr_scan --high-only     # print only HIGH_MR to stdout
    python -m scripts.mr_scan --gex uw        # UW-native GEX with chain fallback (default)
    python -m scripts.mr_scan --gex chain     # chain-derived GEX only (legacy behavior)
"""
from __future__ import annotations
import argparse
import json
import logging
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
from domain.gex.compute import build_context
from domain.gex.uw_context import build_context_uw
from data.fallback import fetch_with_fallback

logger = logging.getLogger(__name__)

DEFAULT_UNIVERSE = 'data/universe/mr_universe.json'
DEFAULT_OUTPUT = 'output/mr/latest.json'


def load_universe(path: str) -> list:
    with open(path) as f:
        data = json.load(f)
    return [t.upper() for t in data['tickers']]


def make_gex_fetcher(mode, uw_client, sources):
    """Return fetch_gex_context(ticker) -> GexContext.
    mode 'uw': UW-native per-strike -> build_context_uw, chain-derived fallback.
    mode 'chain': chain-derived build_context only."""
    def _chain(ticker):
        chain = fetch_with_fallback(sources, 'fetch_option_chain', ticker)
        try:
            spot = fetch_with_fallback(sources, 'fetch_spot', ticker)
        except Exception:
            spot = chain[0].spot_price if chain else 0.0
        return build_context(ticker=ticker, chain=chain, spot=spot, max_dte=7)

    def _uw(ticker):
        try:
            per_strike = uw_client.gex_per_strike_native(ticker)
            if not per_strike:
                logger.warning("UW GEX empty for %s; falling back to chain", ticker)
                return _chain(ticker)
            spot = fetch_with_fallback(sources, 'fetch_spot', ticker)
            return build_context_uw(ticker=ticker, spot=spot, per_strike=per_strike)
        except Exception as exc:
            logger.warning("UW GEX failed for %s (%s); falling back to chain", ticker, exc)
            return _chain(ticker)

    return _uw if mode == 'uw' else _chain


def build_fetchers(gex_mode='uw'):
    """Return (fetch_bars, fetch_gex_context, fetch_chain) closures."""
    from data.sources.factory import default_sources
    from data.sources.intraday_bars import fetch_intraday_bars_5m

    sources = default_sources()
    # Schwab is expected to be first source when creds available; if not, first
    # source may still work for chain/spot (yahooquery) but 5-min bars require Schwab.
    schwab = next((s for s in sources if s.__class__.__name__ == 'SchwabSource'), sources[0])

    uw_client = None
    if gex_mode == 'uw':
        from data.sources.unusual_whales import UnusualWhalesClient
        try:
            uw_client = UnusualWhalesClient(cache_ttl_seconds=30 * 86400)
        except Exception as exc:
            logger.warning("UW client init failed (%s); using chain GEX", exc)
            gex_mode = 'chain'

    fetch_gex_context = make_gex_fetcher(gex_mode, uw_client, sources)

    def fetch_bars(ticker: str):
        return fetch_intraday_bars_5m(schwab, ticker)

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
    p.add_argument('--gex', choices=['uw', 'chain'], default='uw',
                   help='GEX source: uw (native, chain fallback) or chain')
    args = p.parse_args(argv)

    tickers = load_universe(args.universe)
    fetch_bars, fetch_ctx, fetch_chain = build_fetchers(gex_mode=args.gex)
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
