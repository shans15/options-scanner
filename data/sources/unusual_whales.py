from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

_UW_API = "https://api.unusualwhales.com"


class UnusualWhalesError(Exception):
    """Base error for the UnusualWhales client."""


class UnusualWhalesAuthError(UnusualWhalesError):
    """Missing API key, or a 401/403 from the API."""


class UnusualWhalesRateLimitError(UnusualWhalesError):
    """A 429 that survived all retries (daily quota / burst limit)."""


@dataclass(frozen=True)
class NetPremiumSnapshot:
    ticker: str
    net_call_premium: float
    net_put_premium: float
    net_premium: float
    tilt: Literal["bullish", "bearish", "neutral"]
    as_of: str


def parse_net_premium(payload: dict, ticker: str) -> NetPremiumSnapshot:
    """Map a net-prem-ticks payload to a snapshot. Pure — no I/O.

    Uses the last (most recent, cumulative) tick in payload["data"].
    """
    ticks = payload.get("data") or []
    if not ticks:
        raise UnusualWhalesError(f"no net premium data for {ticker}")
    last = ticks[-1]
    call_prem = float(last["net_call_premium"])
    put_prem = float(last["net_put_premium"])
    net = call_prem - put_prem
    tilt = "bullish" if net > 0 else "bearish" if net < 0 else "neutral"
    return NetPremiumSnapshot(
        ticker=ticker,
        net_call_premium=call_prem,
        net_put_premium=put_prem,
        net_premium=net,
        tilt=tilt,
        as_of=str(last.get("tape_time", "")),
    )
