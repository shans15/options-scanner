from __future__ import annotations

import hashlib
import json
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


def daily_net_prem(ticks: list[dict]) -> float:
    """Σ net_call_premium − Σ net_put_premium over a day's per-minute ticks. Pure."""
    call = sum(float(t.get("net_call_premium", 0) or 0) for t in ticks)
    put = sum(float(t.get("net_put_premium", 0) or 0) for t in ticks)
    return call - put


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


def parse_gex_per_strike(payload: dict) -> dict[float, float]:
    """Net GEX per strike (call_gex + put_gex; put already signed). Pure."""
    out: dict[float, float] = {}
    for row in payload.get("data", []):
        try:
            k = float(row["strike"])
            g = float(row.get("call_gex", 0) or 0) + float(row.get("put_gex", 0) or 0)
        except (KeyError, TypeError, ValueError):
            continue
        out[k] = out.get(k, 0.0) + g
    return out


def parse_gex_regime(payload: dict, date: str) -> float:
    """Net dealer gamma (call_gamma + put_gamma) for `date`. Raises if absent."""
    for row in payload.get("data", []):
        if row.get("date") == date:
            return float(row.get("call_gamma", 0) or 0) + float(row.get("put_gamma", 0) or 0)
    raise UnusualWhalesError(f"no greek-exposure row for {date}")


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
            try:
                resp = self._session.get(url, params=params, headers=headers, timeout=15)
            except requests.RequestException as exc:
                if attempt < len(_BACKOFFS):
                    time.sleep(_BACKOFFS[attempt])
                    continue
                raise UnusualWhalesError(f"request failed: {exc}") from exc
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

    def _get_cached(self, path: str, params: dict) -> dict:
        key = self._cache_key(path, params)
        payload = self._read_cache(key)
        if payload is None:
            payload = self._get(path, params)
            self._write_cache(key, payload)
        return payload

    def net_premium(self, ticker: str, date: str | None = None) -> NetPremiumSnapshot:
        path = f"/api/stock/{ticker}/net-prem-ticks"
        params: dict = {} if date is None else {"date": date}
        payload = self._get_cached(path, params)
        return parse_net_premium(payload, ticker)

    def net_premium_daily(self, ticker: str, date: str) -> float:
        path = f"/api/stock/{ticker}/net-prem-ticks"
        payload = self._get_cached(path, {"date": date})
        return daily_net_prem(payload.get("data", []))

    def net_premium_series(self, ticker: str, dates: list[str]) -> list[float]:
        return [self.net_premium_daily(ticker, d) for d in dates]

    def gex_per_strike_native(self, ticker: str, date: str | None = None) -> dict[float, float]:
        path = f"/api/stock/{ticker}/greek-exposure/strike"
        params: dict = {} if date is None else {"date": date}
        return parse_gex_per_strike(self._get_cached(path, params))

    def gex_regime_daily(self, ticker: str, date: str) -> float:
        # one cached call per ticker fetches the whole daily series; filter in memory
        payload = self._get_cached(f"/api/stock/{ticker}/greek-exposure", {})
        return parse_gex_regime(payload, date)

    def _cache_key(self, path: str, params: dict) -> str:
        raw = path + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
        return hashlib.sha1(raw.encode()).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> dict | None:
        p = self._cache_path(key)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None
        if self._clock() - data.get("fetched_at", 0) >= self._cache_ttl:
            return None
        return data.get("payload")

    def _write_cache(self, key: str, payload: dict) -> None:
        self._cache_path(key).write_text(
            json.dumps({"fetched_at": self._clock(), "payload": payload}),
            encoding="utf-8",
        )
