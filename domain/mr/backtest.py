"""Walk-forward backtest for the MR scanner.

Historical GEX regime is APPROXIMATED (we do not have historical option
chain snapshots). Approximation uses VIX level + intraday realized range
as a proxy for regime. This is documented as a v1 limitation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

import pandas as pd

from domain.mr.vwap import vwap_factor, compute_vwap
from domain.mr.rsi import rsi_factor
from domain.mr.types import (
    VwapFactor, RsiFactor, GexRegimeFactor, CompositeScore, RegimeTag,
)
from domain.mr.composite import composite_score
from domain.mr.grading import grade_signal, resolve_direction


Outcome = Literal['win', 'loss', 'timeout']


@dataclass(frozen=True)
class BacktestTrade:
    ticker: str
    ts: str                    # ISO timestamp
    regime: str                # POSITIVE / NEGATIVE / UNKNOWN
    mr_score: float
    direction: str
    entry_price: float
    target_price: float
    stop_price: float
    outcome: Outcome
    forward_return_pct: float   # signed % move from entry to target/stop/EOD


def approximate_gex_regime(intraday_closes: pd.Series, vix: float) -> RegimeTag:
    """Cheap proxy: low VIX + range-bound = POSITIVE, else NEGATIVE.

    Rules (empirical, documented as v1 approximation):
        vix < 18 and intraday range/mean < 0.7% → POSITIVE
        vix >= 22 → NEGATIVE
        otherwise: NEGATIVE if range/mean >= 1%, else POSITIVE
    """
    if intraday_closes is None or len(intraday_closes) < 2:
        return 'POSITIVE'
    mean = float(intraday_closes.mean())
    if mean <= 0.0:
        return 'POSITIVE'
    hi = float(intraday_closes.max())
    lo = float(intraday_closes.min())
    range_pct = (hi - lo) / mean

    if vix < 18.0 and range_pct < 0.007:
        return 'POSITIVE'
    if vix >= 22.0:
        return 'NEGATIVE'
    return 'NEGATIVE' if range_pct >= 0.01 else 'POSITIVE'


def _approx_gex_factor(regime: RegimeTag) -> GexRegimeFactor:
    """Simplified live-mapping: no wall context in backtest, so we score
    positive-regime at 6 and negative-regime at 0 (per spec Section 3.3)."""
    score = 6.0 if regime == 'POSITIVE' else 0.0
    return GexRegimeFactor(regime=regime, wall_proximity_pct=None, score=score)


def classify_outcome(
    entry_price: float,
    target_price: float,
    stop_price: float,
    forward_closes=None,
    forward_bars=None,
) -> Outcome:
    """Walk forward bar-by-bar. First level tagged wins.

    Preferred call shape: pass `forward_bars` (DataFrame with high/low columns)
    so intra-bar tags are detected. Falls back to `forward_closes` (list of
    close prices) for legacy callers — but this misses intra-bar hits and
    inflates the timeout rate.

    When both target and stop are tagged in the same bar, conservatively
    resolve as 'loss' (assume stop hit first — standard backtest convention
    for path-uncertain intra-bar sequencing).
    """
    is_fade_up = entry_price > target_price

    if forward_bars is not None:
        for _, bar in forward_bars.iterrows():
            hi = float(bar['high'])
            lo = float(bar['low'])
            if is_fade_up:
                stop_hit = hi >= stop_price
                target_hit = lo <= target_price
                if stop_hit and target_hit:
                    return 'loss'
                if target_hit:
                    return 'win'
                if stop_hit:
                    return 'loss'
            else:
                stop_hit = lo <= stop_price
                target_hit = hi >= target_price
                if stop_hit and target_hit:
                    return 'loss'
                if target_hit:
                    return 'win'
                if stop_hit:
                    return 'loss'
        return 'timeout'

    # Legacy close-only path
    if forward_closes is None:
        return 'timeout'
    for price in forward_closes:
        if is_fade_up:
            if price <= target_price:
                return 'win'
            if price >= stop_price:
                return 'loss'
        else:
            if price >= target_price:
                return 'win'
            if price <= stop_price:
                return 'loss'
    return 'timeout'


def walk_forward(
    ticker: str,
    bars: pd.DataFrame,
    vix_series: pd.Series,
    regime_fn=None,
) -> list:
    """Walk day-by-day, bar-by-bar. Emit a BacktestTrade every time a
    signal fires with score >= 60 (MEDIUM or HIGH). Warm-up: skip
    signals before bar index 30 (~2.5 hours into session).

    Args:
        regime_fn: optional callable(ticker, date) -> 'POSITIVE'|'NEGATIVE'.
            When provided, each day's regime label is sourced from this function.
            If it raises or returns an unrecognised value, falls back to
            approximate_gex_regime for that day. When None (default), always
            uses the approximation — preserving the original behaviour exactly.
    """
    if bars is None or len(bars) == 0:
        return []
    trades = []
    days = sorted({d for d in bars.index.date})
    for day in days:
        day_bars = bars[bars.index.date == day]
        if len(day_bars) < 30:
            continue
        vix_today = float(vix_series.reindex(day_bars.index, method='nearest').mean())
        day_date = day_bars.index[0].date()
        if regime_fn is not None:
            try:
                regime = regime_fn(ticker, day_date)
                if regime not in ('POSITIVE', 'NEGATIVE'):
                    raise ValueError('bad regime')
            except Exception:
                regime = approximate_gex_regime(day_bars['close'], vix_today)
        else:
            regime = approximate_gex_regime(day_bars['close'], vix_today)

        for i in range(30, len(day_bars) - 1):
            past = day_bars.iloc[: i + 1]
            spot = float(past['close'].iloc[-1])
            v = vwap_factor(past, spot=spot, window=30)
            r = rsi_factor(past, period=14)
            gex = _approx_gex_factor(regime)
            comp = composite_score(v, r, gex)
            if comp.composite < 60.0:
                continue
            direction = resolve_direction(v, r, gex)
            if direction not in ('FADE_UP', 'FADE_DOWN'):
                continue
            vwap = compute_vwap(past)
            if vwap is None:
                continue
            # 50% partial mean-reversion target (halfway between spot and VWAP).
            # Full-VWAP targeting misses too many setups where price reverts
            # partially then drifts sideways to EOD.
            target = (spot + vwap) / 2.0
            if direction == 'FADE_UP':
                stop = spot * 1.015
            else:
                stop = spot * 0.985

            forward_bars = day_bars.iloc[i + 1 :]
            outcome = classify_outcome(
                entry_price=spot, target_price=target, stop_price=stop,
                forward_bars=forward_bars,
            )
            # Forward return: to target if win, to stop if loss, to last close if timeout
            if outcome == 'win':
                final = target
            elif outcome == 'loss':
                final = stop
            else:
                final = float(forward_bars['close'].iloc[-1]) if len(forward_bars) else spot
            forward_return_pct = (final - spot) / spot * 100.0

            try:
                ts = past.index[-1].tz_convert('UTC').isoformat().replace('+00:00', 'Z')
            except (AttributeError, TypeError):
                ts = past.index[-1].isoformat() + 'Z'

            trades.append(BacktestTrade(
                ticker=ticker,
                ts=ts,
                regime=regime,
                mr_score=comp.composite,
                direction=direction,
                entry_price=spot,
                target_price=target,
                stop_price=stop,
                outcome=outcome,
                forward_return_pct=forward_return_pct,
            ))
    return trades


def _empty_bucket() -> dict:
    return {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0, 'win_rate': 0.0}


def _finalize_bucket(b: dict) -> dict:
    b['win_rate'] = (b['wins'] / b['n']) if b['n'] > 0 else 0.0
    return b


def _hour_bucket(ts_iso: str) -> str:
    """Map UTC ISO timestamp to morning/midday/afternoon bucket using US/Eastern."""
    import re
    from datetime import datetime, timezone
    ts_clean = re.sub(r'Z$', '+00:00', ts_iso)
    dt_utc = datetime.fromisoformat(ts_clean)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    try:
        import zoneinfo
        eastern = zoneinfo.ZoneInfo('America/New_York')
    except ImportError:
        import pytz
        eastern = pytz.timezone('America/New_York')
    dt_et = dt_utc.astimezone(eastern)
    h = dt_et.hour
    if 10 <= h < 12:
        return 'morning'
    if 12 <= h < 14:
        return 'midday'
    if 14 <= h < 16:
        return 'afternoon'
    return 'other'


def aggregate_metrics(trades: list) -> dict:
    """Aggregate per-bucket win rate + count, with per-ticker, regime, and time-of-day splits."""
    buckets = {
        'high_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
        'medium_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
    }
    by_ticker: dict = {}
    by_regime: dict = {}
    by_hour_bucket: dict = {
        'morning': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
        'midday':  {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
        'afternoon': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
        'other': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
    }

    for t in trades:
        b_key = 'high_mr' if t.mr_score >= 75.0 else 'medium_mr'
        b = buckets[b_key]
        b['n'] += 1
        if t.outcome == 'win':
            b['wins'] += 1
        elif t.outcome == 'loss':
            b['losses'] += 1
        else:
            b['timeouts'] += 1

        # Per-ticker
        ticker = t.ticker
        if ticker not in by_ticker:
            by_ticker[ticker] = {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0}
        by_ticker[ticker]['n'] += 1
        if t.outcome == 'win':
            by_ticker[ticker]['wins'] += 1
        elif t.outcome == 'loss':
            by_ticker[ticker]['losses'] += 1
        else:
            by_ticker[ticker]['timeouts'] += 1

        # By regime
        regime = getattr(t, 'regime', 'UNKNOWN') or 'UNKNOWN'
        if regime not in by_regime:
            by_regime[regime] = {
                'high_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
                'medium_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
            }
        rb = by_regime[regime][b_key]
        rb['n'] += 1
        if t.outcome == 'win':
            rb['wins'] += 1
        elif t.outcome == 'loss':
            rb['losses'] += 1
        else:
            rb['timeouts'] += 1

        # By hour bucket
        hb_key = _hour_bucket(t.ts)
        hb = by_hour_bucket[hb_key]
        hb['n'] += 1
        if t.outcome == 'win':
            hb['wins'] += 1
        elif t.outcome == 'loss':
            hb['losses'] += 1
        else:
            hb['timeouts'] += 1

    # Finalize win_rates
    for b in buckets.values():
        b['win_rate'] = (b['wins'] / b['n']) if b['n'] > 0 else 0.0
    for tb in by_ticker.values():
        tb['win_rate'] = (tb['wins'] / tb['n']) if tb['n'] > 0 else 0.0
    for regime_buckets in by_regime.values():
        for rb in regime_buckets.values():
            rb['win_rate'] = (rb['wins'] / rb['n']) if rb['n'] > 0 else 0.0
    for hb in by_hour_bucket.values():
        hb['win_rate'] = (hb['wins'] / hb['n']) if hb['n'] > 0 else 0.0

    return {
        **buckets,
        'by_ticker': by_ticker,
        'by_regime': by_regime,
        'by_hour_bucket': by_hour_bucket,
    }
