from __future__ import annotations
from typing import List, Optional

def intrinsic_at(contracts: List[dict], spot: float, weight: str = "volume") -> float:
    total = 0.0
    for c in contracts:
        k = float(c["strike"]); w = float(c.get(weight, 0) or 0)
        if c["option_type"] == "call":
            total += max(spot - k, 0.0) * w
        else:
            total += max(k - spot, 0.0) * w
    return total

def max_pain(contracts: List[dict], candidates: Optional[List[float]] = None,
             weight: str = "volume") -> Optional[float]:
    if not contracts:
        return None
    if candidates is None:
        candidates = sorted({float(c["strike"]) for c in contracts})
    if not candidates:
        return None
    best_s = None; best_v = None
    for s in candidates:
        v = intrinsic_at(contracts, s, weight)
        if best_v is None or v < best_v - 1e-9 or (abs(v - best_v) <= 1e-9 and s < best_s):
            best_v = v; best_s = s
    return best_s
