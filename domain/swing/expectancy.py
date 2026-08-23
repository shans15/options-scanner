from __future__ import annotations


def stop_level(entry: float, atr14: float, direction: str, k: float = 1.2) -> float:
    return entry - k * atr14 if direction == "bullish" else entry + k * atr14


def target_level(entry: float, direction: str, regime: str, atr14: float,
                 wall: float | None = None, mean_ref: float | None = None) -> float:
    bullish = direction == "bullish"
    if regime == "MOMENTUM":
        mm = entry + 2.0 * atr14 if bullish else entry - 2.0 * atr14
        if wall is not None and ((bullish and wall > entry) or (not bullish and wall < entry)):
            return wall
        return mm
    elif regime == "REVERSION":
        if mean_ref is not None:
            return mean_ref
        return entry + 1.5 * atr14 if bullish else entry - 1.5 * atr14
    else:
        # Non-tradeable regimes (e.g. NEUTRAL) should not normally reach here —
        # _build_universe and run_swing_backtest skip NEUTRAL rows upstream.
        # Fall back to a conservative REVERSION-style 1.5*ATR target as a safety net.
        return entry + 1.5 * atr14 if bullish else entry - 1.5 * atr14


def rr(entry: float, target: float, stop: float) -> float:
    reward, risk = abs(target - entry), abs(entry - stop)
    return reward / risk if risk > 0 else 0.0


def expectancy(pop: float, entry: float, target: float, stop: float) -> float:
    return pop * abs(target - entry) - (1.0 - pop) * abs(entry - stop)
