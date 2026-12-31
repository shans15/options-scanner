"""Sector Rotation — quadrant forward-return validation backtest.

Walks through historical closes, computes RRG quadrant at each step, and records
the sector's excess forward return vs SPY for each horizon.  Aggregates into
per-quadrant hit-rates and mean excess returns so we can assess whether
LEADING/IMPROVING quadrants actually beat SPY over swing horizons.

Usage:
    python3 -m scripts.sector_rotation_backtest
    python3 -m scripts.sector_rotation_backtest --lookback-days 750 --step 10
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from domain.sector.constituents import etf_tickers, BENCHMARK
from domain.sector.rrg import rs_ratio, rs_momentum, quadrant
from domain.sector.metrics import pct_change_over  # noqa: F401  (available; unused here)

# Quadrants that are "long" — we want positive excess return for these.
_LONG_QUADS = {"LEADING", "IMPROVING"}
# Quadrants that are "short" — we want negative excess return (sector underperforms SPY).
_SHORT_QUADS = {"LAGGING", "WEAKENING"}


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def forward_return(closes: pd.Series, start_idx: int, horizon: int) -> Optional[float]:
    """Percent return from closes[start_idx] to closes[start_idx + horizon].

    Returns None if start_idx + horizon >= len(closes) (insufficient future data).
    """
    if start_idx + horizon >= len(closes):
        return None
    base = closes.iloc[start_idx]
    if base == 0.0:
        return None
    return (closes.iloc[start_idx + horizon] / base - 1.0) * 100.0


def evaluate_quadrants(
    sector_closes: dict,
    spy_closes: pd.Series,
    step: int = 5,
    horizons: tuple = (5, 10, 20),
) -> dict:
    """Walk-forward quadrant evaluation.

    Parameters
    ----------
    sector_closes : dict[str, pd.Series]
        Mapping of sector ETF ticker → close price Series (same length as spy_closes).
    spy_closes : pd.Series
        SPY close price Series.
    step : int
        Number of bars to advance at each walk-forward step.
    horizons : tuple[int, ...]
        Forward-return look-ahead horizons in bars.

    Returns
    -------
    dict
        {quadrant: {horizon: {"n": int, "mean_fwd_return": float, "hit_rate_vs_spy": float}}}
        Only quadrants that were observed at least once are included.
        hit_rate_vs_spy = fraction of observations where:
          - excess > 0  for LONG quadrants (LEADING, IMPROVING)
          - excess < 0  for SHORT quadrants (LAGGING, WEAKENING)
    """
    # We need at least 63 bars for rs_ratio lookback, plus the largest horizon so
    # that forward returns exist at the first step.
    max_horizon = max(horizons)
    warmup = 63 + max_horizon  # conservative: ensure rs_* have enough history

    n_spy = len(spy_closes)

    # raw_excess[quad][horizon] = list of excess returns
    raw_excess: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for i in range(warmup, n_spy, step):
        spy_slice = spy_closes.iloc[: i + 1]

        spy_fwd: dict[int, Optional[float]] = {h: forward_return(spy_closes, i, h) for h in horizons}

        for ticker, sec_closes in sector_closes.items():
            sec_slice = sec_closes.iloc[: i + 1]

            ratio = rs_ratio(sec_slice, spy_slice)
            mom = rs_momentum(sec_slice, spy_slice)
            q = quadrant(ratio, mom)

            if q == "UNKNOWN":
                continue

            for h in horizons:
                sec_fwd = forward_return(sec_closes, i, h)
                if sec_fwd is None or spy_fwd[h] is None:
                    continue
                excess = sec_fwd - spy_fwd[h]
                raw_excess[q][h].append(excess)

    # Aggregate
    result: dict[str, dict[int, dict]] = {}
    for q, horizon_map in raw_excess.items():
        result[q] = {}
        for h, excesses in horizon_map.items():
            n = len(excesses)
            if n == 0:
                continue
            mean_fwd = sum(excesses) / n
            if q in _LONG_QUADS:
                hits = sum(1 for e in excesses if e > 0)
            elif q in _SHORT_QUADS:
                hits = sum(1 for e in excesses if e < 0)
            else:
                hits = sum(1 for e in excesses if e > 0)
            result[q][h] = {
                "n": n,
                "mean_fwd_return": mean_fwd,
                "hit_rate_vs_spy": hits / n,
            }

    return result


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------

def _normalize_closes(df: pd.DataFrame) -> pd.Series:
    """Extract a close Series from an OHLCV DataFrame."""
    for col in ("close", "Close", "adjclose", "AdjClose"):
        if col in df.columns:
            return df[col].astype(float).dropna()
    # Fallback: last column
    return df.iloc[:, -1].astype(float).dropna()


def _verdict(result: dict, horizons: tuple) -> str:
    """Return an honest one-line verdict on LEADING/IMPROVING vs SPY."""
    beats = []
    trails = []
    for q in ("LEADING", "IMPROVING"):
        if q not in result:
            continue
        for h in horizons:
            if h not in result[q]:
                continue
            row = result[q][h]
            label = f"{q}/{h}d"
            if row["mean_fwd_return"] > 0 and row["hit_rate_vs_spy"] >= 0.55:
                beats.append(label)
            else:
                trails.append(label)
    if not beats and not trails:
        return "VERDICT: Insufficient data — no LEADING/IMPROVING observations."
    if beats and not trails:
        return f"VERDICT: LEADING/IMPROVING BEATS SPY in all measured horizons ({', '.join(beats)})."
    if trails and not beats:
        return f"VERDICT: LEADING/IMPROVING does NOT reliably beat SPY ({', '.join(trails)} trailed)."
    return (
        f"VERDICT: Mixed — beats SPY in {', '.join(beats)}; "
        f"trails or flat in {', '.join(trails)}."
    )


def run(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Sector rotation quadrant backtest.")
    parser.add_argument("--lookback-days", type=int, default=500,
                        help="Calendar days of price history to fetch (default 500).")
    parser.add_argument("--step", type=int, default=5,
                        help="Walk-forward step in bars (default 5).")
    args = parser.parse_args(argv)

    from data.sources.factory import default_sources
    from data.fallback import fetch_with_fallback

    horizons = (5, 10, 20)
    sources = default_sources()

    tickers = etf_tickers()
    all_tickers = tickers + [BENCHMARK]

    closes_map: dict[str, pd.Series] = {}
    for ticker in all_tickers:
        try:
            df = fetch_with_fallback(
                sources,
                "fetch_price_history_ohlcv",
                ticker,
                lookback_days=args.lookback_days,
            )
            if df is None or df.empty:
                print(f"  WARN: no data for {ticker}, skipping.")
                continue
            closes_map[ticker] = _normalize_closes(df)
        except Exception as exc:
            print(f"  WARN: fetch failed for {ticker}: {exc}")

    if BENCHMARK not in closes_map:
        print("ERROR: could not fetch SPY — cannot run backtest.")
        return

    spy_closes = closes_map.pop(BENCHMARK)
    sector_closes = {t: closes_map[t] for t in tickers if t in closes_map}

    if not sector_closes:
        print("ERROR: no sector ETF data fetched.")
        return

    print(f"\nRunning walk-forward backtest: {len(sector_closes)} sectors, "
          f"step={args.step}, horizons={horizons}, ~{len(spy_closes)} bars\n")

    result = evaluate_quadrants(sector_closes, spy_closes, step=args.step, horizons=horizons)

    # Print table
    header = f"{'Quadrant':<12} {'Horizon':>8} {'N':>6} {'MeanExcess%':>12} {'HitRate':>9}"
    print(header)
    print("-" * len(header))
    for q in ("LEADING", "IMPROVING", "WEAKENING", "LAGGING"):
        if q not in result:
            continue
        for h in sorted(result[q]):
            row = result[q][h]
            print(f"{q:<12} {h:>8}  {row['n']:>6}  {row['mean_fwd_return']:>11.2f}%  "
                  f"{row['hit_rate_vs_spy']:>8.1%}")

    print()
    print(_verdict(result, horizons))
    print("\nNote: swing-horizon signals only; NOT investment advice.")


def main():
    run()


if __name__ == "__main__":
    main()
