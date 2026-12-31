"""Auto-select a single 0DTE contract per HIGH_MR signal.

Selection rules (spec Section 6):
    - direction FADE_UP  → puts
    - direction FADE_DOWN → calls
    - delta 0.35 to 0.50 absolute (practical ceiling 0.55 to admit
      ATM calls whose BS delta is ~0.507 due to r > 0)
    - half-spread ratio (ask-bid)/(ask+bid) < 5%
    - open interest > 500
    - bid > 0.05
    - pick cheapest qualifying strike; fall back to nearest expiry if 0DTE has none
"""
from __future__ import annotations
from datetime import date as _date
from typing import Optional

import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from py_vollib.black_scholes.greeks import analytical as bs_greeks

from data.sources.base import RawContract
from domain.mr.types import ContractCandidate, Direction


# Target delta range (advertised; used for display / reporting)
_MIN_DELTA = 0.35
_MAX_DELTA = 0.50

# Practical filter ceiling — ATM options with delta slightly above 0.50 are
# valid candidates (Black-Scholes for a call at exactly ATM with r > 0 gives
# delta ~0.507).  Deep ITM (> 0.55) are excluded.
_PRACTICAL_MAX_DELTA = 0.55


def target_delta_range() -> tuple:
    """Return the (low, high) absolute-delta target for contract selection."""
    return _MIN_DELTA, _MAX_DELTA


def _mid(c: RawContract) -> float:
    return (c.bid + c.ask) / 2.0


def _spread_pct(c: RawContract) -> float:
    total = c.bid + c.ask
    if total <= 0.0:
        return float('inf')
    return (c.ask - c.bid) / total


def filter_by_liquidity(
    chain: list,
    max_spread_pct: float = 0.05,
    min_oi: int = 500,
    min_bid: float = 0.05,
) -> list:
    """Keep only contracts with tight spread, adequate OI, non-stale bid."""
    out = []
    for c in chain:
        if c.bid is None or c.bid < min_bid:
            continue
        if c.open_interest is None or c.open_interest < min_oi:
            continue
        if _spread_pct(c) > max_spread_pct:
            continue
        out.append(c)
    return out


def _delta(c: RawContract, risk_free_rate: float = 0.045) -> Optional[float]:
    """Black-Scholes delta. Uses c.dte (days) → years."""
    t = max(c.dte / 365.0, 1.0 / 365.0)   # never 0
    try:
        flag = 'c' if c.option_type == 'call' else 'p'
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            d = float(bs_greeks.delta(flag, c.spot_price, c.strike, t,
                                      risk_free_rate, c.implied_volatility))
        return d
    except Exception:
        return None


def _in_delta_range(c: RawContract) -> bool:
    d = _delta(c)
    if d is None:
        return False
    return _MIN_DELTA <= abs(d) <= _PRACTICAL_MAX_DELTA


def _side_for_direction(direction: Direction) -> Optional[str]:
    if direction == 'FADE_UP':
        return 'put'
    if direction == 'FADE_DOWN':
        return 'call'
    return None


def _to_candidate(c: RawContract) -> ContractCandidate:
    m = _mid(c)
    d = _delta(c) or 0.0
    if c.option_type == 'call':
        break_even = c.strike + m
    else:
        break_even = c.strike - m
    symbol = (
        f"{c.ticker}_"
        f"{c.expiration.strftime('%m%d%y') if hasattr(c.expiration, 'strftime') else str(c.expiration)}"
        f"{'C' if c.option_type == 'call' else 'P'}"
        f"{int(c.strike)}"
    )
    exp_str = (
        c.expiration.isoformat()
        if hasattr(c.expiration, 'isoformat')
        else str(c.expiration)
    )
    return ContractCandidate(
        symbol=symbol,
        strike=c.strike,
        option_type=c.option_type,
        expiration=exp_str,
        dte=c.dte,
        mid=m,
        bid=c.bid,
        ask=c.ask,
        delta=abs(d),
        iv=c.implied_volatility,
        open_interest=c.open_interest,
        break_even=break_even,
    )


def _select_from_pool(pool: list) -> Optional[RawContract]:
    """Apply delta filter, sort by mid ascending, return top."""
    qualifying = [c for c in pool if _in_delta_range(c)]
    if not qualifying:
        return None
    qualifying.sort(key=_mid)
    return qualifying[0]


def select_contract(
    chain: list,
    spot: float,
    direction: Direction,
) -> Optional[ContractCandidate]:
    """Pick the best contract for a signal, or None if nothing qualifies.

    Preference order:
        1. 0DTE contracts on the correct side that pass all filters.
        2. Nearest expiry contracts on the correct side that pass filters.
    """
    del spot   # spot is embedded in each RawContract already
    side = _side_for_direction(direction)
    if side is None:
        return None
    side_chain = [c for c in chain if c.option_type == side]
    liquid = filter_by_liquidity(side_chain)
    if not liquid:
        return None

    zero_dte = [c for c in liquid if c.dte == 0]
    picked = _select_from_pool(zero_dte)
    if picked is not None:
        return _to_candidate(picked)

    # Fall back: nearest expiry
    nearest_dte = min((c.dte for c in liquid), default=None)
    if nearest_dte is None:
        return None
    near_pool = [c for c in liquid if c.dte == nearest_dte]
    picked = _select_from_pool(near_pool)
    if picked is None:
        return None
    return _to_candidate(picked)
