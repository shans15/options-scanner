"""Per-ticker orchestration for the swing / multi-day MR scanner.

`scan_ticker_daily` composes:
    daily bars → Bollinger factor + daily RSI factor + trend guard →
    GEX context → GEX regime factor → swing composite → grade →
    direction → target / stop → SwingSignal

Returns either a SwingSignal or a skip dict {'ticker': str, 'reason': str}.

Minimum data requirement: 50 daily bars (need 50 for trend guard slope).
"""
from __future__ import annotations

from typing import Callable, Union

import pandas as pd

from domain.mr_daily.types import SwingSignal, SwingGrade, Direction
from domain.mr_daily.bollinger import bollinger_factor
from domain.mr_daily.rsi_daily import daily_rsi_factor
from domain.mr_daily.trend_guard import trend_guard
from domain.mr_daily.composite import swing_composite_score
from domain.mr_daily.grading import grade_swing, resolve_direction_daily
from domain.mr_daily.atr import compute_atr
from domain.mr.gex_regime import gex_regime_factor
from domain.mr.types import GexRegimeFactor


SkipResult = dict   # {'ticker': str, 'reason': str}

_MIN_BARS = 50      # need 50 for trend_slope_50d + 20 for Bollinger


def _dummy_gex() -> GexRegimeFactor:
    """Fallback GEX factor when context is unavailable."""
    return GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)


def _compute_target_and_stop(
    spot: float,
    ma_20: float,
    direction: str,
    atr: float,
) -> tuple:
    """Target = 50% partial reversion (halfway between spot and 20-day MA).
    Stop   = 1.0 × ATR(14) against the direction.

    Returns (target, stop) — either may be None.
    """
    if direction not in ('FADE_UP', 'FADE_DOWN'):
        return None, None

    target = (spot + ma_20) / 2.0

    if direction == 'FADE_UP':
        stop = spot + atr    # price moves AGAINST fade (further above MA)
    else:
        stop = spot - atr    # price moves AGAINST fade (further below MA)

    return target, stop


def scan_ticker_daily(
    ticker: str,
    fetch_daily_bars: Callable,        # (ticker) -> pd.DataFrame with OHLCV
    fetch_gex_context: Callable,       # (ticker) -> GexContext | None
) -> Union[SwingSignal, SkipResult]:
    """Run the full swing MR pipeline for one ticker."""
    try:
        bars = fetch_daily_bars(ticker)
    except Exception as exc:
        return {'ticker': ticker, 'reason': f'bars_unavailable: {exc}'}

    if bars is None or len(bars) == 0:
        return {'ticker': ticker, 'reason': 'no_bars'}

    if len(bars) < _MIN_BARS:
        return {'ticker': ticker, 'reason': 'insufficient_history'}

    spot = float(bars['close'].iloc[-1])
    closes = bars['close']

    bb_f = bollinger_factor(closes, spot=spot)
    rsi_f = daily_rsi_factor(closes)
    trend_f = trend_guard(closes)

    # Provisional direction for GEX wall lookup
    provisional_dir = resolve_direction_daily(bb_f, rsi_f)

    try:
        ctx = fetch_gex_context(ticker)
    except Exception:
        ctx = None

    gex_f = gex_regime_factor(ctx, direction_bias=provisional_dir)

    comp = swing_composite_score(bb_f, rsi_f, gex_f, trend_f)
    grade = grade_swing(comp.composite)
    direction = resolve_direction_daily(bb_f, rsi_f)

    # Compute ATR for stop sizing
    atr = compute_atr(bars, period=14)
    if atr is None:
        atr = spot * 0.01    # 1% fallback if insufficient ATR history

    target, stop = _compute_target_and_stop(
        spot=spot,
        ma_20=bb_f.ma_20,
        direction=direction,
        atr=atr,
    )

    return SwingSignal(
        ticker=ticker,
        spot=spot,
        grade=grade,
        direction=direction,
        composite=comp,
        bb_factor=bb_f,
        rsi_factor=rsi_f,
        trend_factor=trend_f,
        gex_factor=gex_f,
        target_price=target,
        stop_price=stop,
    )
