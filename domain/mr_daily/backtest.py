"""Walk-forward backtest for the swing / multi-day MR scanner.

Historical GEX regime is APPROXIMATED using daily price behaviour and VIX
level — the same documented v1 limitation as the intraday backtest.

Key differences from intraday backtest:
  - Bar unit: DAILY (not 5-min)
  - Burn-in: 50 bars (need 50 for trend_slope_50d)
  - Hold window: up to 10 trading days (not EOD)
  - Target: 50% partial reversion to 20-day MA
  - Stop: 1.0 × ATR(14) against the signal
  - No time-of-day bucketing (daily bars have no intraday timing)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import pandas as pd

from domain.mr_daily.bollinger import bollinger_factor
from domain.mr_daily.rsi_daily import daily_rsi_factor
from domain.mr_daily.trend_guard import trend_guard
from domain.mr_daily.composite import swing_composite_score
from domain.mr_daily.grading import grade_swing, resolve_direction_daily
from domain.mr_daily.atr import compute_atr
from domain.mr.types import GexRegimeFactor, RegimeTag


Outcome = Literal['win', 'loss', 'timeout']

_MAX_HOLD_DAYS = 10
_MIN_BURN_IN = 50


@dataclass(frozen=True)
class SwingBacktestTrade:
    """Record of one simulated swing trade."""
    ticker: str
    entry_date: str            # ISO date
    exit_date: str
    hold_days: int
    swing_score: float
    grade: str                 # HIGH_SWING / MEDIUM_SWING
    direction: str
    regime: str                # POSITIVE / NEGATIVE / UNKNOWN
    entry_price: float
    target_price: float
    stop_price: float
    exit_price: float
    outcome: str               # win / loss / timeout
    forward_return_pct: float


def approximate_gex_regime_daily(
    closes_20d: pd.Series,
    vix: float,
) -> str:
    """Approximate GEX regime from recent price behaviour + VIX level.

    Low VIX + range-bound closes → POSITIVE (market-maker hedging dampens vol)
    High VIX or trending closes  → NEGATIVE (trend-following dominates)

    Rules (mirroring intraday approximation but using 20-day range):
        vix < 18 and 20d range/mean < 1.5%  → POSITIVE
        vix >= 22                            → NEGATIVE
        else: NEGATIVE if 20d range/mean >= 3%, else POSITIVE
    """
    if closes_20d is None or len(closes_20d) < 2:
        return 'POSITIVE'
    mean = float(closes_20d.mean())
    if mean <= 0.0:
        return 'POSITIVE'
    hi = float(closes_20d.max())
    lo = float(closes_20d.min())
    range_pct = (hi - lo) / mean

    if vix < 18.0 and range_pct < 0.015:
        return 'POSITIVE'
    if vix >= 22.0:
        return 'NEGATIVE'
    return 'NEGATIVE' if range_pct >= 0.03 else 'POSITIVE'


def _approx_gex_factor(regime_tag: str) -> GexRegimeFactor:
    """Simple regime → score mapping (no wall context in backtest)."""
    score = 6.0 if regime_tag == 'POSITIVE' else 0.0
    return GexRegimeFactor(
        regime=regime_tag,
        wall_proximity_pct=None,
        score=score,
    )


def classify_swing_outcome(
    entry_price: float,
    target: float,
    stop: float,
    forward_bars: pd.DataFrame,
    max_hold_days: int = _MAX_HOLD_DAYS,
) -> tuple:
    """Walk forward daily bars up to max_hold_days.

    Uses intra-bar high/low detection (same convention as intraday backtest):
      - If the same bar tags both target and stop → conservative loss.
      - First level tagged within hold window wins/losses.
      - Neither tagged before timeout → timeout at final close.

    Returns
    -------
    (outcome: str, exit_price: float, hold_days: int)
    """
    is_fade_up = entry_price > target    # expect price to drop to target
    bars_to_check = forward_bars.iloc[:max_hold_days]

    for i, (_, bar) in enumerate(bars_to_check.iterrows(), start=1):
        hi = float(bar['high'])
        lo = float(bar['low'])

        if is_fade_up:
            stop_hit = hi >= stop
            target_hit = lo <= target
        else:
            stop_hit = lo <= stop
            target_hit = hi >= target

        if stop_hit and target_hit:
            # Conservative: assume stop hit first
            return 'loss', stop, i
        if target_hit:
            return 'win', target, i
        if stop_hit:
            return 'loss', stop, i

    # Timeout — use last available close
    n = len(bars_to_check)
    if n > 0:
        exit_price = float(bars_to_check['close'].iloc[-1])
        return 'timeout', exit_price, n
    return 'timeout', entry_price, 0


def _iso_date(ts) -> str:
    """Convert a pandas Timestamp or datetime to YYYY-MM-DD string."""
    try:
        return ts.date().isoformat()
    except AttributeError:
        return str(ts)[:10]


def walk_forward_daily(
    ticker: str,
    daily_bars: pd.DataFrame,
    vix_series: pd.Series,
) -> list:
    """Walk day-by-day through daily bars.

    Starting after burn-in (bar index >= 50), compute the swing signal on
    data up to and including that day's close.  If HIGH_SWING or MEDIUM_SWING
    fires (and direction is actionable), simulate the trade forward up to
    max_hold_days.

    Returns list[SwingBacktestTrade].
    """
    if daily_bars is None or len(daily_bars) < _MIN_BURN_IN + 1:
        return []

    trades = []

    for i in range(_MIN_BURN_IN, len(daily_bars) - 1):
        past = daily_bars.iloc[: i + 1]
        closes = past['close']
        spot = float(closes.iloc[-1])

        # Approximate VIX for this date
        entry_ts = past.index[-1]
        try:
            vix_today = float(
                vix_series.reindex([entry_ts], method='nearest').iloc[0]
            )
        except Exception:
            vix_today = 16.0

        # Compute factors
        bb_f = bollinger_factor(closes, spot=spot)
        rsi_f = daily_rsi_factor(closes)
        trend_f = trend_guard(closes)

        closes_20d = closes.iloc[-20:] if len(closes) >= 20 else closes
        regime_tag = approximate_gex_regime_daily(closes_20d, vix=vix_today)
        gex_f = _approx_gex_factor(regime_tag)

        comp = swing_composite_score(bb_f, rsi_f, gex_f, trend_f)

        if comp.composite < 60.0:
            continue

        direction = resolve_direction_daily(bb_f, rsi_f)
        if direction not in ('FADE_UP', 'FADE_DOWN'):
            continue

        grade = grade_swing(comp.composite)

        # ATR for stop
        atr = compute_atr(past, period=14)
        if atr is None:
            atr = spot * 0.01

        ma_20 = bb_f.ma_20
        target = (spot + ma_20) / 2.0
        if direction == 'FADE_UP':
            stop = spot + atr
        else:
            stop = spot - atr

        forward_bars = daily_bars.iloc[i + 1:]
        outcome, exit_price, hold_days = classify_swing_outcome(
            entry_price=spot,
            target=target,
            stop=stop,
            forward_bars=forward_bars,
            max_hold_days=_MAX_HOLD_DAYS,
        )

        forward_return_pct = (exit_price - spot) / spot * 100.0

        # Determine exit date
        if hold_days > 0 and hold_days <= len(forward_bars):
            exit_ts = forward_bars.index[hold_days - 1]
        elif len(forward_bars) > 0:
            exit_ts = forward_bars.index[-1]
        else:
            exit_ts = entry_ts

        trades.append(SwingBacktestTrade(
            ticker=ticker,
            entry_date=_iso_date(entry_ts),
            exit_date=_iso_date(exit_ts),
            hold_days=hold_days,
            swing_score=comp.composite,
            grade=grade,
            direction=direction,
            regime=regime_tag,
            entry_price=spot,
            target_price=target,
            stop_price=stop,
            exit_price=exit_price,
            outcome=outcome,
            forward_return_pct=forward_return_pct,
        ))

    return trades


def _empty_bucket() -> dict:
    return {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0, 'win_rate': 0.0}


def _tally(bucket: dict, outcome: str) -> None:
    bucket['n'] += 1
    if outcome == 'win':
        bucket['wins'] += 1
    elif outcome == 'loss':
        bucket['losses'] += 1
    else:
        bucket['timeouts'] += 1


def aggregate_swing_metrics(trades: list) -> dict:
    """Aggregate per-bucket win rate + count, with per-ticker and regime splits.

    No time-of-day split (daily bars have no meaningful intraday timing).
    Output shape mirrors intraday aggregate_metrics for comparability.
    """
    buckets: dict = {
        'high_swing': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
        'medium_swing': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
    }
    by_ticker: dict = {}
    by_regime: dict = {}

    for t in trades:
        b_key = 'high_swing' if t.swing_score >= 75.0 else 'medium_swing'
        _tally(buckets[b_key], t.outcome)

        # Per-ticker
        if t.ticker not in by_ticker:
            by_ticker[t.ticker] = {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0}
        _tally(by_ticker[t.ticker], t.outcome)

        # By regime
        regime = t.regime or 'UNKNOWN'
        if regime not in by_regime:
            by_regime[regime] = {
                'high_swing': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
                'medium_swing': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
            }
        _tally(by_regime[regime][b_key], t.outcome)

    # Finalize win_rates
    for b in buckets.values():
        b['win_rate'] = (b['wins'] / b['n']) if b['n'] > 0 else 0.0
    for tb in by_ticker.values():
        tb['win_rate'] = (tb['wins'] / tb['n']) if tb['n'] > 0 else 0.0
    for regime_buckets in by_regime.values():
        for rb in regime_buckets.values():
            rb['win_rate'] = (rb['wins'] / rb['n']) if rb['n'] > 0 else 0.0

    return {
        **buckets,
        'by_ticker': by_ticker,
        'by_regime': by_regime,
    }
