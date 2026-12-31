"""Edge-map: classify trade entry context and aggregate win/loss statistics."""
from __future__ import annotations

from typing import Dict, List

import pandas as pd


def time_bucket(entry_time: str) -> str:
    """Classify UTC hour of entry_time into session bucket.

    "2026-07-27T17:48:00+0000" -> hour=17 -> "MIDDAY"
    "2026-07-27T04:00:00+0000" -> hour=4  -> "UNKNOWN" (date-rounded stub)
    """
    try:
        hh = int(entry_time[11:13])
    except (ValueError, IndexError):
        return "UNKNOWN"
    if 13 <= hh <= 14:
        return "MORNING"
    if 15 <= hh <= 17:
        return "MIDDAY"
    if 18 <= hh <= 20:
        return "AFTERNOON"
    return "UNKNOWN"


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Simple rolling RSI using rolling mean of gains/losses (Wilder-ish).

    Returns a Series aligned to *series*.  First `period` values are NaN.
    """
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    # Avoid division by zero: when avg_loss is 0, RS is infinite -> RSI=100
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Where avg_loss was 0 and avg_gain > 0, RSI = 100
    rsi = rsi.fillna(pd.Series(
        [100.0 if ag > 0 else 50.0 for ag in avg_gain],
        index=series.index,
    ))
    return rsi


def trend_at(entry_ts: str, session_close: pd.Series, lookback: int = 6) -> str:
    """Classify underlying trend at trade entry.

    *session_close* must have a tz-aware UTC DatetimeIndex (5-minute bars for
    the trade session).  Returns "UP", "DOWN", "FLAT", or "UNKNOWN".

    Rules:
    - If entry UTC hour not in 13-20 -> "UNKNOWN".
    - Find the last bar at/before pd.Timestamp(entry_ts).
    - If fewer than lookback+1 bars exist up to and including that bar -> "UNKNOWN".
    - Compare entry-bar price to price lookback bars earlier:
        >+0.05% -> "UP", <-0.05% -> "DOWN", else "FLAT".
    """
    try:
        hh = int(entry_ts[11:13])
    except (ValueError, IndexError):
        return "UNKNOWN"
    if not (13 <= hh <= 20):
        return "UNKNOWN"

    try:
        entry_pd = pd.Timestamp(entry_ts)
    except Exception:
        return "UNKNOWN"

    # Bars up to and including entry
    bars_to_entry = session_close[session_close.index <= entry_pd]
    if len(bars_to_entry) < lookback + 1:
        return "UNKNOWN"

    current_price = float(bars_to_entry.iloc[-1])
    prior_price = float(bars_to_entry.iloc[-(lookback + 1)])

    if prior_price == 0.0:
        return "UNKNOWN"

    pct_change = (current_price - prior_price) / prior_price * 100.0
    if pct_change > 0.05:
        return "UP"
    if pct_change < -0.05:
        return "DOWN"
    return "FLAT"


def alignment(structure: str, trend: str) -> str:
    """Determine whether the trade structure aligns with prevailing trend.

    CALL + UP  -> "WITH"    CALL + DOWN -> "COUNTER"
    PUT  + DOWN -> "WITH"   PUT  + UP   -> "COUNTER"
    Any UNKNOWN/FLAT trend, or structure not containing CALL/PUT -> "UNKNOWN"
    """
    s = (structure or "").upper()
    is_call = "CALL" in s
    is_put = "PUT" in s
    if not (is_call or is_put):
        return "UNKNOWN"
    if trend in ("UNKNOWN", "FLAT"):
        return "UNKNOWN"
    if is_call:
        return "WITH" if trend == "UP" else "COUNTER"
    # is_put
    return "WITH" if trend == "DOWN" else "COUNTER"


def rsi_bucket(entry_ts: str, session_close: pd.Series, period: int = 14) -> str:
    """Classify RSI at entry into OVERSOLD / NEUTRAL / OVERBOUGHT.

    Returns "UNKNOWN" if:
    - entry UTC hour not in 13-20
    - fewer than period+1 bars before entry
    """
    try:
        hh = int(entry_ts[11:13])
    except (ValueError, IndexError):
        return "UNKNOWN"
    if not (13 <= hh <= 20):
        return "UNKNOWN"

    try:
        entry_pd = pd.Timestamp(entry_ts)
    except Exception:
        return "UNKNOWN"

    bars_to_entry = session_close[session_close.index <= entry_pd]
    if len(bars_to_entry) < period + 1:
        return "UNKNOWN"

    rsi_series = _rsi(bars_to_entry, period=period)
    val = rsi_series.iloc[-1]
    if pd.isna(val):
        return "UNKNOWN"
    val = float(val)
    if val < 30.0:
        return "OVERSOLD"
    if val > 70.0:
        return "OVERBOUGHT"
    return "NEUTRAL"


def build_edge_map(annotated: List[dict], dimension: str) -> Dict[str, dict]:
    """Aggregate annotated trade list by *dimension* into win/loss stats.

    Each item in *annotated* must have:
        {"pnl": float, "structure": str, "alignment": str,
         "time_bucket": str, "rsi_bucket": str}

    *dimension* is one of: "alignment", "time_bucket", "rsi_bucket", "structure",
    or the special value "structure_alignment" which groups by "<P|C>:<alignment>".

    Returns per-bucket dict:
        {"n": int, "wins": int, "losses": int, "win_rate": float,
         "net_pnl": float, "avg_pnl": float}
    Win = pnl > 0. win_rate and money values rounded (4dp and 2dp).
    """
    buckets: Dict[str, List[float]] = {}

    for item in annotated:
        pnl = float(item["pnl"])
        if dimension == "structure_alignment":
            s = (item.get("structure") or "").upper()
            if "CALL" in s:
                prefix = "C"
            elif "PUT" in s:
                prefix = "P"
            else:
                prefix = "EQ"
            key = f"{prefix}:{item.get('alignment', 'UNKNOWN')}"
        else:
            key = str(item.get(dimension, "UNKNOWN"))
        buckets.setdefault(key, []).append(pnl)

    result: Dict[str, dict] = {}
    for key, pnls in buckets.items():
        n = len(pnls)
        wins = sum(1 for p in pnls if p > 0)
        losses = sum(1 for p in pnls if p <= 0)
        net_pnl = round(sum(pnls), 2)
        avg_pnl = round(net_pnl / n, 2) if n > 0 else 0.0
        win_rate = round(wins / n, 4) if n > 0 else 0.0
        result[key] = {
            "n": n,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "net_pnl": net_pnl,
            "avg_pnl": avg_pnl,
        }
    return result
