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
    forward_closes,
) -> Outcome:
    """Walk forward bar-by-bar. First price to touch target or stop wins.
    If neither is touched, return 'timeout'."""
    is_fade_up = entry_price > target_price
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
) -> list:
    """Walk day-by-day, bar-by-bar. Emit a BacktestTrade every time a
    signal fires with score >= 60 (MEDIUM or HIGH). Warm-up: skip
    signals before bar index 30 (~2.5 hours into session)."""
    if bars is None or len(bars) == 0:
        return []
    trades = []
    days = sorted({d for d in bars.index.date})
    for day in days:
        day_bars = bars[bars.index.date == day]
        if len(day_bars) < 30:
            continue
        vix_today = float(vix_series.reindex(day_bars.index, method='nearest').mean())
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
            if direction == 'FADE_UP':
                target = vwap
                stop = spot * 1.015
            else:
                target = vwap
                stop = spot * 0.985

            forward_closes = list(day_bars.iloc[i + 1 :]['close'])
            outcome = classify_outcome(
                entry_price=spot, target_price=target, stop_price=stop,
                forward_closes=forward_closes,
            )
            # Forward return: to target if win, to stop if loss, to last close if timeout
            if outcome == 'win':
                final = target
            elif outcome == 'loss':
                final = stop
            else:
                final = forward_closes[-1] if forward_closes else spot
            forward_return_pct = (final - spot) / spot * 100.0

            try:
                ts = past.index[-1].tz_convert('UTC').isoformat().replace('+00:00', 'Z')
            except (AttributeError, TypeError):
                ts = past.index[-1].isoformat() + 'Z'

            trades.append(BacktestTrade(
                ticker=ticker,
                ts=ts,
                mr_score=comp.composite,
                direction=direction,
                entry_price=spot,
                target_price=target,
                stop_price=stop,
                outcome=outcome,
                forward_return_pct=forward_return_pct,
            ))
    return trades


def aggregate_metrics(trades: list) -> dict:
    """Aggregate per-bucket win rate + count."""
    buckets = {
        'high_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
        'medium_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
    }
    for t in trades:
        b = 'high_mr' if t.mr_score >= 75.0 else 'medium_mr'
        buckets[b]['n'] += 1
        if t.outcome == 'win':
            buckets[b]['wins'] += 1
        elif t.outcome == 'loss':
            buckets[b]['losses'] += 1
        else:
            buckets[b]['timeouts'] += 1
    for b in buckets.values():
        b['win_rate'] = (b['wins'] / b['n']) if b['n'] > 0 else 0.0
    return buckets
