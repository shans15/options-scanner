from __future__ import annotations
from typing import Dict, List

def top_n(contracts: List[dict], n: int = 6) -> List[dict]:
    return sorted(
        contracts,
        key=lambda c: (-int(c.get("volume", 0)), -int(c.get("open_interest", 0)), float(c.get("strike", 0.0))),
    )[:n]
