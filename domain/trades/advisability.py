"""Model-advisability score for a trade entry (outcome-agnostic, Schwab-only).

Two components, blended:
  E = edge_rubric  — the user's own 90d win-rate by entry-context bucket. This is a
                     descriptive prior drawn from the same trades being scored, NOT an
                     out-of-sample model. Interpret accordingly.
  M = mr_lite      — the intraday MR model with GEX removed, VWAP+RSI renormalized.
"""
from __future__ import annotations

from typing import Dict, Optional

from domain.mr.types import VwapFactor, RsiFactor

_DIMS = ("alignment", "rsi_bucket", "time_bucket")


def edge_rubric(annotation: Dict, edge_maps: Dict, min_n: int = 5) -> Optional[float]:
    subs = []
    for dim in _DIMS:
        bucket = annotation.get(dim, "UNKNOWN")
        if bucket == "UNKNOWN":
            continue
        stats = (edge_maps.get(dim) or {}).get(bucket)
        if not stats or stats.get("n", 0) < min_n:
            continue
        subs.append(float(stats["win_rate"]) * 100.0)
    if not subs:
        return None
    return sum(subs) / len(subs)


def _direction(vwap: VwapFactor, rsi: RsiFactor, vwap_ok: bool) -> str:
    dv = vwap.direction if vwap_ok else "NONE"
    dr = rsi.direction
    if dv == "NONE" and dr == "NONE":
        return "NONE"
    if dv == "NONE":
        return dr
    if dr == "NONE":
        return dv
    return dv if dv == dr else "NONE"


def mr_lite(vwap: VwapFactor, rsi: RsiFactor, structure: str, vwap_ok: bool) -> Dict:
    if vwap_ok:
        raw = (0.5 * vwap.score + 0.5 * rsi.score) * 10.0
    else:
        raw = rsi.score * 10.0
    direction = _direction(vwap, rsi, vwap_ok)
    favored = {"FADE_UP": "PUT", "FADE_DOWN": "CALL"}.get(direction)
    s = (structure or "").upper()
    trade_side = "CALL" if "CALL" in s else "PUT" if "PUT" in s else None
    if favored and trade_side and favored != trade_side:
        raw *= 0.5
    return {"score": round(min(max(raw, 0.0), 100.0), 1),
            "direction": direction, "favored": favored}


def blend(edge: Optional[float], mr: Optional[float]) -> Optional[float]:
    if edge is None and mr is None:
        return None
    if mr is None:
        return edge
    if edge is None:
        return mr
    return 0.5 * edge + 0.5 * mr
