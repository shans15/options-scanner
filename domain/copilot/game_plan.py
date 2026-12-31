from __future__ import annotations
from typing import List, Optional

def classify(trend: str, spot: float, vwap: Optional[float]) -> str:
    if vwap is None:
        return "NEUTRAL"
    if spot < vwap and trend == "DOWN":
        return "PUT"
    if spot > vwap and trend == "UP":
        return "CALL"
    return "NEUTRAL"

def near_money_strikes(contracts: List[dict], spot: float, right: str, n: int = 3) -> List[dict]:
    want = "put" if right == "PUT" else "call"
    side = [c for c in contracts if c.get("option_type") == want]
    return sorted(side, key=lambda c: abs(float(c.get("strike", 0.0)) - spot))[:n]

def edge_note(right: str) -> str:
    if right == "PUT":
        return "EDGE (puts-with-trend, your 82% lane)"
    if right == "CALL":
        return "LEAK (calls — your documented bleed, caution)"
    return ""
