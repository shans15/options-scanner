"""Intraday MR — single-ticker deep-dive CLI.

Usage:
    python -m scripts.mr_check SPY
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

from domain.mr.orchestrator import scan_ticker


def build_fetchers():
    """Same wiring as scripts.mr_scan.build_fetchers — duplicated here so
    each script imports independently and can be run standalone."""
    from data.sources.factory import default_sources
    from data.sources.intraday_bars import fetch_intraday_bars_5m
    from data.fallback import fetch_with_fallback
    from domain.gex.compute import build_context

    sources = default_sources()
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


def _render(sig) -> None:
    sep = '=' * 70
    print(sep)
    print(f"=== {sig.ticker}  spot=${sig.spot:.2f} ===")
    print(sep)
    print(f"Grade:     {sig.grade}    Direction: {sig.direction}")
    print(f"Composite: {sig.composite.composite:.1f} / 100")
    print()
    print("Factors:")
    print(f"  VWAP z-score:    {sig.vwap_factor.z_score:+6.2f}   score {sig.vwap_factor.score:4.1f}   {sig.vwap_factor.direction}")
    print(f"  RSI(14) 15-min:  {sig.rsi_factor.rsi:6.1f}   score {sig.rsi_factor.score:4.1f}   {sig.rsi_factor.direction}")
    print(f"  GEX regime:      {sig.gex_factor.regime:<10}      score {sig.gex_factor.score:4.1f}")
    if sig.gex_factor.wall_proximity_pct is not None:
        print(f"    wall {sig.gex_factor.wall_proximity_pct:+.2%} from spot")
    print()
    if sig.contract is not None:
        c = sig.contract
        print("Contract recommendation:")
        print(f"  {c.symbol}   {c.option_type.upper()} strike ${c.strike:.2f}   {c.dte}DTE")
        print(f"  mid ${c.mid:.2f}   bid/ask ${c.bid:.2f} / ${c.ask:.2f}")
        print(f"  delta {c.delta:.2f}   iv {c.iv:.1%}   OI {c.open_interest:,}")
        print(f"  break-even ${c.break_even:.2f}")
    else:
        print("Contract recommendation: none (no qualifying strike)")
    if sig.target_price is not None:
        print(f"Target: ${sig.target_price:.2f}   Stop: ${sig.stop_price:.2f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='Intraday MR single-ticker check')
    p.add_argument('ticker')
    args = p.parse_args(argv)

    fetch_bars, fetch_ctx, fetch_chain = build_fetchers()
    result = scan_ticker(args.ticker.upper(), fetch_bars, fetch_ctx, fetch_chain)
    if isinstance(result, dict):
        print(f"SKIPPED {result['ticker']}: {result['reason']}", file=sys.stderr)
        return 1
    _render(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
