"""SwingEdge hold simulation + regime-matched vs regime-conflicting A/B backtest.

Usage:
    python -m scripts.swing_backtest --days 90 --universe MEGA
    python -m scripts.swing_backtest --days 90 --csv output/swing/backtest_results.csv
"""
from __future__ import annotations

import argparse
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Wilson confidence interval (for small-sample win-rate reporting)
# ---------------------------------------------------------------------------

def _wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. Returns (lo, hi) in [0,1]."""
    if n == 0:
        return (0.0, 1.0)
    p_hat = successes / n
    denom = 1.0 + z * z / n
    centre = (p_hat + z * z / (2 * n)) / denom
    half = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_hold(
    entry: float,
    target: float,
    stop: float,
    hold_max_days: int,
    forward_bars: pd.DataFrame,
    direction: str,
) -> dict:
    """Simulate a hold over at most hold_max_days forward OHLCV bars.

    For *bullish* setups:
        - If bar.high >= target → outcome 'target', pnl_R = reward / risk
        - Elif bar.low  <= stop  → outcome 'stop',   pnl_R = -1.0
    For *bearish* setups directions are mirrored (bar.low <= target / bar.high >= stop).
    If neither condition is triggered within hold_max_days bars → outcome 'time',
        pnl_R = (close_on_last_bar - entry) / risk  (signed per direction)

    Returns dict with keys: outcome ('target'|'stop'|'time'), pnl_R (float), days_held (int).
    """
    risk = abs(entry - stop)
    reward = abs(target - entry)
    if risk <= 0:
        return {"outcome": "time", "pnl_R": 0.0, "days_held": 0}

    bullish = (direction == "bullish")
    bars = forward_bars.iloc[:hold_max_days]

    for i, (ts, bar) in enumerate(bars.iterrows(), start=1):
        if bullish:
            if bar["high"] >= target:
                return {"outcome": "target", "pnl_R": reward / risk, "days_held": i}
            if bar["low"] <= stop:
                return {"outcome": "stop", "pnl_R": -1.0, "days_held": i}
        else:
            if bar["low"] <= target:
                return {"outcome": "target", "pnl_R": reward / risk, "days_held": i}
            if bar["high"] >= stop:
                return {"outcome": "stop", "pnl_R": -1.0, "days_held": i}

    # Time-stop: mark to last bar close
    n = len(bars)
    if n == 0:
        return {"outcome": "time", "pnl_R": 0.0, "days_held": 0}
    last_close = float(bars.iloc[-1]["close"])
    pnl_r = (last_close - entry) / risk if bullish else (entry - last_close) / risk
    return {"outcome": "time", "pnl_R": pnl_r, "days_held": n}


# ---------------------------------------------------------------------------
# A/B aggregate
# ---------------------------------------------------------------------------

def _aggregate_group(results: list[dict]) -> dict:
    """Compute win rate, mean realized R, mean expectancy, Wilson CI for a group."""
    n = len(results)
    if n == 0:
        return {"n": 0, "win_rate": None, "mean_r": None, "mean_expectancy": None,
                "win_rate_ci": None}
    wins = sum(1 for r in results if r["pnl_R"] > 0)
    mean_r = sum(r["pnl_R"] for r in results) / n
    win_rate = wins / n
    ci = _wilson_ci(wins, n)
    # expectancy = mean_r (same concept; alias for clarity in report)
    return {
        "n": n,
        "win_rate": round(win_rate, 4),
        "mean_r": round(mean_r, 4),
        "mean_expectancy": round(mean_r, 4),  # realized E[R]
        "win_rate_ci_95": (round(ci[0], 4), round(ci[1], 4)),
    }


# ---------------------------------------------------------------------------
# Backtest orchestrator
# ---------------------------------------------------------------------------

def run_swing_backtest(
    rows: list[dict],
    loader,  # callable(ticker: str, as_of_date: str) -> pd.DataFrame of forward OHLCV
    account: float = 25_000.0,
    min_rr: float = 0.0,  # 0.0 so conflicting setups are *recorded* not silently dropped
) -> dict:
    """Replay historical setup rows, classify regime+fit, simulate holds.

    Each row must have keys:
        ticker, date (ISO str), entry, target, stop, direction, regime, setup_name

    loader(ticker, as_of_date) must return a DataFrame with columns
        open, high, low, close (index: DatetimeIndex, sorted ascending).

    Returns a dict with keys:
        matched   – A/B stats for regime-matched setups
        conflicting – A/B stats for regime-conflicting setups
        all       – aggregate over all
        raw       – list of per-trade result dicts
    """
    from domain.swing import hold as H, fit as F

    matched_results: list[dict] = []
    conflicting_results: list[dict] = []
    raw: list[dict] = []
    skipped = 0
    skipped_neutral = 0

    for row in rows:
        ticker = row["ticker"]
        as_of = row["date"]
        entry = float(row["entry"])
        target = float(row["target"])
        stop = float(row["stop"])
        direction = row["direction"]
        regime = row["regime"]
        setup_name = row["setup_name"]

        # NEUTRAL is not a tradeable regime — skip entirely so it doesn't pollute
        # cohort B (conflicting).  Only MOMENTUM and REVERSION rows enter the A/B.
        if regime == "NEUTRAL":
            skipped_neutral += 1
            log.debug("Skipping NEUTRAL-regime row: %s @ %s", ticker, as_of)
            continue

        fits = F.setup_fits_regime(setup_name, regime)

        try:
            forward_bars = loader(ticker, as_of)
        except Exception as exc:
            log.warning("Loader failed for %s @ %s: %s", ticker, as_of, exc)
            skipped += 1
            continue

        if forward_bars is None or forward_bars.empty:
            log.debug("No forward bars for %s @ %s; skipping", ticker, as_of)
            skipped += 1
            continue

        # Determine hold_max_days from regime's hold plan
        plan = H.hold_plan(regime)
        hold_days_range = plan.get("hold_days", (5, 20))
        hold_max_days = hold_days_range[1]  # use the upper bound
        if hold_max_days <= 0:
            hold_max_days = 20

        sim = simulate_hold(entry, target, stop, hold_max_days, forward_bars, direction)
        trade_record = {
            "ticker": ticker,
            "date": as_of,
            "regime": regime,
            "setup_name": setup_name,
            "fits": fits,
            "direction": direction,
            "entry": entry,
            "target": target,
            "stop": stop,
            **sim,
        }
        raw.append(trade_record)

        if fits:
            matched_results.append(sim)
        else:
            conflicting_results.append(sim)

    matched_stats = _aggregate_group(matched_results)
    conflicting_stats = _aggregate_group(conflicting_results)
    all_stats = _aggregate_group(matched_results + conflicting_results)

    # Print A/B verdict
    _print_ab_report(matched_stats, conflicting_stats, all_stats, skipped, skipped_neutral)

    return {
        "matched": matched_stats,
        "conflicting": conflicting_stats,
        "all": all_stats,
        "skipped": skipped,
        "skipped_neutral": skipped_neutral,
        "raw": raw,
    }


def _print_ab_report(matched: dict, conflicting: dict, all_stats: dict, skipped: int,
                     skipped_neutral: int = 0) -> None:
    """Print the A/B regime-matched vs conflicting report with honest caveats."""
    print("\n" + "=" * 60)
    print("SwingEdge Backtest: Regime-Matched vs Regime-Conflicting A/B")
    print("=" * 60)
    print(f"  *** CAVEAT: ~90d window, monthly-horizon research. ***")
    print(f"  *** Results are likely UNDERPOWERED (~few dozen trades). ***")
    print(f"  *** Do not over-fit on this sample. ***")
    print()

    for label, stats in [("REGIME-MATCHED  (A)", matched), ("REGIME-CONFLICT (B)", conflicting)]:
        n = stats["n"]
        if n == 0:
            print(f"  {label}: no trades")
            continue
        ci = stats.get("win_rate_ci_95", (None, None))
        ci_str = f"[{ci[0]:.1%}, {ci[1]:.1%}]" if ci[0] is not None else "n/a"
        print(f"  {label}:")
        print(f"    n={n}  win_rate={stats['win_rate']:.1%} 95%-CI={ci_str}")
        print(f"    mean_realized_R={stats['mean_r']:.3f}  mean_expectancy={stats['mean_expectancy']:.3f}")

    print()
    n_all = all_stats["n"]
    if n_all > 0:
        print(f"  ALL trades: n={n_all}  win_rate={all_stats['win_rate']:.1%}"
              f"  mean_R={all_stats['mean_r']:.3f}")
    print(f"  Skipped (no forward bars / loader error): {skipped}")
    print(f"  Skipped (NEUTRAL regime — not included in A/B): {skipped_neutral}")

    # Verdict
    if matched["n"] > 0 and conflicting["n"] > 0:
        if matched["mean_r"] > conflicting["mean_r"] + 0.1:
            verdict = "MATCHED clearly beats CONFLICTING — regime filter shows edge."
        elif matched["mean_r"] > conflicting["mean_r"]:
            verdict = "MATCHED marginally beats CONFLICTING — underpowered; needs more data."
        else:
            verdict = "MATCHED does NOT beat CONFLICTING — regime filter needs re-tuning."
        print(f"\n  VERDICT: {verdict}")
    else:
        print("\n  VERDICT: insufficient data for A/B comparison.")

    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_loader_from_sources(days: int):
    """Build a loader that fetches forward daily OHLCV from market sources."""
    from data.sources.factory import default_sources
    from data.fallback import fetch_with_fallback

    sources = default_sources()

    def loader(ticker: str, as_of_date: str) -> pd.DataFrame:
        """Fetch daily bars from as_of_date forward (up to `days` bars)."""
        try:
            history = fetch_with_fallback(sources, 'fetch_price_history_ohlcv', ticker, 365)
            if history is None or history.empty:
                return pd.DataFrame()
            # Return bars AFTER as_of_date (the forward bars for hold simulation).
            # Match the cutoff tz to the index (Schwab returns tz-aware UTC;
            # yahoo/stooq are tz-naive) so the comparison never raises.
            cutoff = pd.Timestamp(as_of_date)
            if getattr(history.index, "tz", None) is not None:
                cutoff = cutoff.tz_localize(history.index.tz)
            forward = history[history.index > cutoff].copy()
            return forward
        except Exception as exc:
            log.warning("Loader fetch error %s @ %s: %s", ticker, as_of_date, exc)
            return pd.DataFrame()

    return loader


def _build_universe(universe_arg: Optional[str], days: int) -> list[dict]:
    """Build historical setup rows from a universe argument.

    universe_arg: 'MEGA' | 'SP500' | path to CSV | None (uses scan output)

    For the live run, this scans the last `days` daily bars for each ticker
    and reconstructs historical setup rows by replaying the swing scan logic.
    """
    from data.sources.factory import default_sources
    from data.fallback import fetch_with_fallback, DataFetchError
    from pipeline.universe_builder import build_universe_cached, UniverseFilters
    from domain.technical_signals import detect_setups, _atr14
    from domain.swing import regime as R, expectancy as E
    import numpy as np

    sources = default_sources()

    if universe_arg and universe_arg.upper() == 'MEGA':
        # Top 10 mega-caps by approximate market cap
        tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "UNH", "LLY"]
    elif universe_arg and universe_arg.upper() == 'SP500':
        filters = UniverseFilters(top_n=50)
        tickers = build_universe_cached(filters, sources)
    elif universe_arg and Path(universe_arg).exists():
        # Load from file
        rows = []
        import csv
        with open(universe_arg) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        return rows
    else:
        filters = UniverseFilters(top_n=20)
        tickers = build_universe_cached(filters, sources)

    rows = []
    for ticker in tickers:
        try:
            history = fetch_with_fallback(sources, 'fetch_price_history_ohlcv', ticker, 365)
            if history is None or len(history) < 220:
                continue
        except (DataFetchError, Exception):
            continue

        # Build setup rows from rolling windows over the last `days` bars
        lookback = min(days, len(history) - 100)
        for offset in range(lookback, 0, -max(1, lookback // 20)):
            # Use a historical slice ending at 'offset' bars before end
            slice_end = len(history) - offset
            if slice_end < 100:
                continue
            hist_slice = history.iloc[:slice_end]
            setups = detect_setups(hist_slice)
            if not setups:
                continue
            setup = max(setups, key=lambda s: s.strength)
            spot = float(hist_slice['close'].iloc[-1])
            high_252d = float(hist_slice['high'].tail(252).max())
            pth_val = R.pth(spot, high_252d)

            dollar_vol = hist_slice['close'] * hist_slice['volume']
            today_dv = float(dollar_vol.iloc[-1])
            trailing = list(dollar_vol.iloc[-61:-1].values)
            tpct = R.turnover_pct(today_dv, trailing)
            regime = R.classify_regime(pth_val, tpct)

            try:
                atr = float(_atr14(hist_slice['high'], hist_slice['low'], hist_slice['close']).iloc[-1])
            except Exception:
                continue
            if atr <= 0 or np.isnan(atr):
                continue

            direction = setup.direction
            stop = E.stop_level(spot, atr, direction)
            target = E.target_level(spot, direction, regime, atr)
            as_of_date = hist_slice.index[-1].strftime('%Y-%m-%d')

            rows.append({
                "ticker": ticker,
                "date": as_of_date,
                "entry": spot,
                "target": target,
                "stop": stop,
                "direction": direction,
                "regime": regime,
                "setup_name": setup.setup_name,
            })

    return rows


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='SwingEdge hold simulation + A/B backtest')
    parser.add_argument('--days', type=int, default=90,
                        help='Lookback days for historical setup replay')
    parser.add_argument('--csv', type=str, default=None,
                        help='Write raw trade results to this CSV path')
    parser.add_argument('--universe', type=str, default=None,
                        help='Universe: MEGA | SP500 | path to CSV with setup rows')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    log.info("Building universe / setup rows (days=%d, universe=%s)", args.days, args.universe)
    rows = _build_universe(args.universe, args.days)
    log.info("Total setup rows to replay: %d", len(rows))

    loader = _build_loader_from_sources(args.days)
    results = run_swing_backtest(rows, loader)

    if args.csv:
        out_path = Path(args.csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        import csv
        if results["raw"]:
            fieldnames = list(results["raw"][0].keys())
            with open(out_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(results["raw"])
            log.info("Raw results written to %s", out_path)

    # Print summary stats
    matched = results["matched"]
    conflicting = results["conflicting"]
    print(f"Matched trades: {matched['n']}  |  Conflicting trades: {conflicting['n']}")


if __name__ == '__main__':
    main()
