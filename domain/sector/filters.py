from __future__ import annotations
import math


def approx_atm_option_cost(spot, atm_iv, dte) -> float | None:
    """Rough ATM option debit in dollars: spot * IV * sqrt(dte/252) * 100."""
    if spot is None or atm_iv is None or dte is None:
        return None
    if spot <= 0 or atm_iv <= 0 or dte <= 0:
        return None
    return spot * atm_iv * math.sqrt(dte / 252.0) * 100.0


def is_affordable(cost, max_risk_per_trade) -> bool:
    if cost is None:
        return False
    return cost <= max_risk_per_trade


def cap_candidates(candidates, n: int) -> list:
    return candidates[:n]
