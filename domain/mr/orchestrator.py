"""Per-ticker orchestration for the MR scanner.

`scan_ticker` composes: intraday bars → VWAP factor + RSI factor →
GEX context → GEX regime factor → composite → grade → direction →
optional contract → target/stop → MrSignal.

Returns either an MrSignal or a skip dict {'ticker': str, 'reason': str}.
"""
from __future__ import annotations
from typing import Callable, Optional, Union

from domain.mr.types import MrSignal, GexRegimeFactor
from domain.mr.vwap import vwap_factor, compute_vwap
from domain.mr.rsi import rsi_factor
from domain.mr.gex_regime import gex_regime_factor
from domain.mr.composite import composite_score
from domain.mr.grading import grade_signal, resolve_direction
from domain.mr.contract_selector import select_contract


SkipResult = dict     # {'ticker': str, 'reason': str}


def _dummy_gex() -> GexRegimeFactor:
    """Placeholder factor used only to satisfy resolve_direction's signature
    before we know the real GEX context. resolve_direction ignores it."""
    return GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)


def _pick_target_and_stop(
    bars,
    spot: float,
    direction: str,
):
    """Target = 50% partial mean reversion (halfway between spot and VWAP).
    Stop = 1.5% past current spot in same direction.

    Full-VWAP targeting misses too many setups where price reverts partially
    then drifts sideways — validated in the 60d backtest.
    Returns (target, stop) — either may be None if unresolvable.
    """
    vwap = compute_vwap(bars) if bars is not None else None
    if vwap is None:
        return None, None
    target = (spot + vwap) / 2.0
    if direction == 'FADE_UP':
        return target, spot * 1.015
    if direction == 'FADE_DOWN':
        return target, spot * 0.985
    return None, None


def scan_ticker(
    ticker: str,
    fetch_bars: Callable,             # (ticker) -> DataFrame
    fetch_gex_context: Callable,      # (ticker) -> GexContext | None
    fetch_chain: Callable,            # (ticker) -> list[RawContract]
) -> Union[MrSignal, SkipResult]:
    """Run the full MR pipeline for one ticker."""
    try:
        bars = fetch_bars(ticker)
    except Exception as exc:
        return {'ticker': ticker, 'reason': f'bars_unavailable: {exc}'}

    if bars is None or len(bars) == 0:
        return {'ticker': ticker, 'reason': 'no_bars'}

    spot = float(bars['close'].iloc[-1])

    vwap_f = vwap_factor(bars, spot=spot, window=30)
    rsi_f = rsi_factor(bars, period=14)

    # provisional direction from VWAP+RSI so GEX factor knows which wall to look at
    provisional_dir = resolve_direction(vwap_f, rsi_f, _dummy_gex())

    try:
        ctx = fetch_gex_context(ticker)
    except Exception:
        ctx = None

    gex_f = gex_regime_factor(ctx, direction_bias=provisional_dir)

    comp = composite_score(vwap_f, rsi_f, gex_f)
    grade = grade_signal(comp.composite)
    direction = resolve_direction(vwap_f, rsi_f, gex_f)

    contract = None
    if grade == 'HIGH_MR' and direction in ('FADE_UP', 'FADE_DOWN'):
        try:
            chain = fetch_chain(ticker) or []
        except Exception:
            chain = []
        if chain:
            contract = select_contract(chain, spot=spot, direction=direction)

    target, stop = _pick_target_and_stop(bars, spot, direction)

    return MrSignal(
        ticker=ticker, spot=spot,
        grade=grade, direction=direction,
        composite=comp,
        vwap_factor=vwap_f, rsi_factor=rsi_f, gex_factor=gex_f,
        contract=contract,
        target_price=target, stop_price=stop,
    )
