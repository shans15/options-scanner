"""Standalone SwingEdge scanner orchestrator.

Usage:
    python -m scripts.swing_scan
    python -m scripts.swing_scan --tickers AAPL MSFT --account-size 50000
    python -m scripts.swing_scan --top 20 --min-rr 2.0 --as-of 2026-08-22
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

# --- module-level imports (so tests can monkeypatch by name) ---
from domain.technical_signals import detect_setups, _atr14
from engine.pop_models import blend_pop, pop_delta, pop_black_scholes, pop_historical, pop_garch_mc
from domain.swing import regime as R, fit as F, expectancy as E, sizing as S, hold as H
from domain.swing.types import SwingCandidate
from data.adapters import to_contract
from domain.strategy import LongCall, LongPut

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _turnover_series(history: pd.DataFrame) -> tuple[list[float], float]:
    """Return (trailing_60d_dollar_vol list, today_dollar_vol).

    Dollar vol = close * volume for each bar.
    trailing_60d_dollar_vol: list of daily dollar vols for bars -61 through -2
    today_dollar_vol: dollar vol for the last bar
    """
    dollar_vol = history['close'] * history['volume']
    today_dollar_vol = float(dollar_vol.iloc[-1])
    # trailing 60d = up to 60 bars ending before today
    trailing = dollar_vol.iloc[-61:-1]
    return list(trailing.values), today_dollar_vol


def _realized_vol_20d(history: pd.DataFrame) -> float:
    """Annualised realised volatility from 20-day log returns."""
    close = history['close'].dropna()
    if len(close) < 22:
        return 0.20  # fallback
    log_ret = np.log(close / close.shift(1)).dropna().iloc[-20:]
    if len(log_ret) < 2:
        return 0.20
    return float(log_ret.std() * np.sqrt(252))


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate_ticker(
    ticker: str,
    history: pd.DataFrame,
    spot: float,
    chain: list,
    account: float,
    gex_ctx=None,
    has_catalyst: bool = False,
    vix_regime: Optional[str] = None,
    min_rr: float = 1.5,
) -> Optional[SwingCandidate]:
    """Evaluate one ticker and return a SwingCandidate or None if dropped."""

    # Step 1: detect setups; take best by strength
    setups = detect_setups(history)
    if not setups:
        return None
    setup = max(setups, key=lambda s: s.strength)

    # Step 2: price-to-52w-high
    high_252d = float(history['high'].tail(252).max())
    pth_val = R.pth(spot, high_252d)

    # Step 3: turnover percentile
    trailing, today = _turnover_series(history)
    tpct = R.turnover_pct(today, trailing)

    # Step 4: classify regime and check fit
    regime = R.classify_regime(pth_val, tpct)
    if not F.setup_fits_regime(setup.setup_name, regime):
        log.debug("%s dropped: setup=%s does not fit regime=%s", ticker, setup.setup_name, regime)
        return None

    # Step 5: news / catalyst gate for REVERSION fades
    if regime == 'REVERSION' and has_catalyst:
        log.debug("%s dropped: REVERSION + has_catalyst", ticker)
        return None

    # Step 6: ATR, stop, wall, target
    atr = float(_atr14(history['high'], history['low'], history['close']).iloc[-1])
    if atr <= 0 or np.isnan(atr):
        return None

    direction = setup.direction  # 'bullish' | 'bearish'
    stop = E.stop_level(spot, atr, direction)

    # Wall from gex_ctx: nearest call wall above for bullish / put wall below for bearish
    wall: Optional[float] = None
    if gex_ctx is not None:
        try:
            if direction == 'bullish' and gex_ctx.supply_zones:
                walls_above = [z.strike for z in gex_ctx.supply_zones if z.strike > spot]
                wall = min(walls_above) if walls_above else None
            elif direction == 'bearish' and gex_ctx.demand_zones:
                walls_below = [z.strike for z in gex_ctx.demand_zones if z.strike < spot]
                wall = max(walls_below) if walls_below else None
        except Exception:
            wall = None

    # mean_ref: 20-day MA (for REVERSION)
    mean_ref: Optional[float] = None
    if regime == 'REVERSION':
        ma20 = history['close'].iloc[-20:].mean()
        mean_ref = float(ma20) if not np.isnan(ma20) else None

    target = E.target_level(spot, direction, regime, atr, wall=wall, mean_ref=mean_ref)

    # Step 7: R/R gate
    rr_val = E.rr(spot, target, stop)
    if rr_val < min_rr:
        log.debug("%s dropped: rr=%.2f < min_rr=%.2f", ticker, rr_val, min_rr)
        return None

    # Step 8: PoP and expectancy
    # Pick strategy and option type from direction.
    if direction == 'bullish':
        strat = LongCall()
        opt_type = 'call'
    else:
        strat = LongPut()
        opt_type = 'put'

    # Attempt real per-contract PoP when a chain is present.
    pop_val: Optional[float] = None
    if chain:
        plan = H.hold_plan(regime)
        dte_lo, dte_hi = plan['dte']
        today_date = history.index[-1].date()

        # Select ATM contract: filter by option type and DTE window, pick strike closest to spot.
        candidates = [c for c in chain if c.option_type == opt_type and dte_lo <= c.dte <= dte_hi]
        if not candidates:
            # Relax DTE: any contract of this option type.
            candidates = [c for c in chain if c.option_type == opt_type]

        if candidates:
            pick = min(candidates, key=lambda c: abs(c.strike - spot))
            contract = to_contract(pick, spot, r=0.053, today=today_date)
            if contract is not None:
                log_returns = np.log(history['close'] / history['close'].shift(1)).dropna()
                pop_val = blend_pop(
                    pop_delta(contract, strat),
                    pop_black_scholes(contract, strat, 0.053),
                    pop_historical(contract, strat, log_returns),
                    pop_garch_mc(contract, strat, log_returns, n_paths=1000),
                )

    # Proxy fallback when chain is empty or no valid ATM contract could be built.
    if pop_val is None:
        pop_val = blend_pop(0.5, 0.5, 0.5, 0.5)

    exp_val = E.expectancy(pop_val, spot, target, stop)
    if exp_val <= 0:
        log.debug("%s dropped: expectancy=%.4f <= 0", ticker, exp_val)
        return None

    # Step 9: sizing
    rv = _realized_vol_20d(history)
    rpct = S.risk_pct(rv, vol_ref=0.20, vix_regime=vix_regime)
    n_contracts = S.contracts(account, rpct, spot, stop)

    # Step 10: hold plan
    plan = H.hold_plan(regime)
    hold_days: tuple[int, int] = plan.get('hold_days', (0, 0))
    dte_range: tuple[int, int] = plan.get('dte', (0, 0))

    return SwingCandidate(
        ticker=ticker,
        setup_name=setup.setup_name,
        setup_direction=direction,
        regime=regime,
        fits=True,
        entry=round(spot, 4),
        stop=round(stop, 4),
        target=round(target, 4),
        rr=round(rr_val, 4),
        pop=round(pop_val, 4),
        expectancy=round(exp_val, 4),
        hold_days=hold_days,
        dte_range=dte_range,
        risk_pct=round(rpct, 6),
        contracts=n_contracts,
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_swing_scan(
    tickers: Optional[list[str]] = None,
    top_n: int = 20,
    account: float = 25_000.0,
    min_rr: float = 1.5,
    as_of: Optional[str] = None,
    output_path: str = 'output/swing/latest.json',
) -> list[SwingCandidate]:
    """Build universe, fetch data, evaluate, sort, and write output."""
    from data.sources.factory import default_sources
    from data.fallback import fetch_with_fallback, DataFetchError
    from pipeline.universe_builder import build_universe_cached, UniverseFilters
    from pipeline.earnings import has_earnings_within

    sources = default_sources()

    if tickers is None:
        filters = UniverseFilters(top_n=top_n)
        tickers = build_universe_cached(filters, sources)

    candidates: list[SwingCandidate] = []
    skipped: dict[str, str] = {}

    for ticker in tickers:
        try:
            # has_catalyst: earnings within 5 days
            try:
                has_catalyst = has_earnings_within(ticker, days=5)
            except Exception:
                has_catalyst = False

            # fetch history (~365 days)
            try:
                history = fetch_with_fallback(sources, 'fetch_history', ticker, period='1y')
            except DataFetchError as e:
                skipped[ticker] = f'history_fetch: {e}'
                continue

            if history is None or len(history) < 220:
                skipped[ticker] = 'insufficient_history'
                continue

            # fetch spot
            try:
                spot = float(fetch_with_fallback(sources, 'fetch_spot', ticker))
            except Exception:
                spot = float(history['close'].iloc[-1])

            # fetch options chain
            try:
                chain = fetch_with_fallback(sources, 'fetch_option_chain', ticker)
            except Exception:
                chain = []

            # build GEX context (optional; abstain on error)
            gex_ctx = None
            try:
                from domain.gex.compute import build_context
                gex_ctx = build_context(ticker=ticker, chain=chain, spot=spot, max_dte=7)
            except Exception:
                pass

            cand = evaluate_ticker(
                ticker, history, spot, chain, account,
                gex_ctx=gex_ctx, has_catalyst=has_catalyst,
                min_rr=min_rr,
            )
            if cand is not None:
                candidates.append(cand)

        except Exception as exc:
            log.warning("Unexpected error for %s: %s", ticker, exc)
            skipped[ticker] = f'error: {exc}'
            continue

    # Sort by expectancy descending
    candidates.sort(key=lambda c: c.expectancy, reverse=True)

    # Write output
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'as_of': as_of or date.today().isoformat(),
        'account': account,
        'min_rr': min_rr,
        'n_candidates': len(candidates),
        'n_skipped': len(skipped),
        'candidates': [
            {
                'ticker': c.ticker,
                'setup_name': c.setup_name,
                'setup_direction': c.setup_direction,
                'regime': c.regime,
                'fits': c.fits,
                'entry': c.entry,
                'stop': c.stop,
                'target': c.target,
                'rr': c.rr,
                'pop': c.pop,
                'expectancy': c.expectancy,
                'hold_days': list(c.hold_days),
                'dte_range': list(c.dte_range),
                'risk_pct': c.risk_pct,
                'contracts': c.contracts,
            }
            for c in candidates
        ],
        'skipped': skipped,
    }
    out_path.write_text(json.dumps(output, indent=2))
    log.info("SwingEdge: %d candidates written to %s", len(candidates), out_path)

    # Console top-N
    print(f"\n=== SwingEdge Top-{min(top_n, len(candidates))} ===")
    for c in candidates[:top_n]:
        print(f"  {c.ticker:6s} | {c.regime:10s} | {c.setup_name:30s} | {c.setup_direction:8s} "
              f"| RR={c.rr:.2f} | EV={c.expectancy:.2f} | POP={c.pop:.2f} | Cts={c.contracts}")

    return candidates


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='SwingEdge scanner')
    parser.add_argument('--top', type=int, default=20, help='Max candidates to print / universe size')
    parser.add_argument('--tickers', nargs='+', default=None, help='Override universe with specific tickers')
    parser.add_argument('--account-size', type=float, default=25_000.0, dest='account_size')
    parser.add_argument('--min-rr', type=float, default=1.5, dest='min_rr')
    parser.add_argument('--as-of', type=str, default=None, dest='as_of')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    run_swing_scan(
        tickers=args.tickers,
        top_n=args.top,
        account=args.account_size,
        min_rr=args.min_rr,
        as_of=args.as_of,
    )


if __name__ == '__main__':
    main()
