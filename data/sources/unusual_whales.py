from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import requests

logger = logging.getLogger(__name__)

_UW_API = "https://api.unusualwhales.com"
_CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "unusual_whales"
_BACKOFFS = (1, 2, 4)  # seconds between retries on 429/5xx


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


class UnusualWhalesClient:
    """Standalone UnusualWhales enrichment client (not a DataSource)."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | None = None,
        cache_ttl_seconds: int = 3600,
        session: requests.Session | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("UNUSUAL_WHALES_API")
        self._cache_dir = cache_dir or _CACHE_DIR
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_ttl = cache_ttl_seconds
        self._session = session or requests.Session()
        self._clock = clock or time.time

    def _get(self, path: str, params: dict) -> dict:
        if not self._api_key:
            raise UnusualWhalesAuthError("UNUSUAL_WHALES_API not set")
        url = f"{_UW_API}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
        }
        for attempt in range(len(_BACKOFFS) + 1):
            resp = self._session.get(url, params=params, headers=headers, timeout=15)
            status = resp.status_code
            if status in (401, 403):
                raise UnusualWhalesAuthError(f"UnusualWhales auth failed ({status})")
            if status == 429 or status >= 500:
                if attempt < len(_BACKOFFS):
                    time.sleep(_BACKOFFS[attempt])
                    continue
                if status == 429:
                    raise UnusualWhalesRateLimitError("rate limit exceeded")
                raise UnusualWhalesError(f"server error {status}")
            if status != 200:
                raise UnusualWhalesError(f"unexpected status {status}")
            try:
                return resp.json()
            except ValueError as exc:
                raise UnusualWhalesError(f"invalid JSON from UnusualWhales: {exc}")
        raise UnusualWhalesError("request failed after retries")
