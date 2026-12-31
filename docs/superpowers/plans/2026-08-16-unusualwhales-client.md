# UnusualWhales Client (Plumbing Slice) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, cached, well-tested `UnusualWhalesClient` with one proof-of-life endpoint (per-ticker net options premium), so later enrichment slices have a reliable foundation.

**Architecture:** A single module `data/sources/unusual_whales.py` holds a frozen result dataclass, a pure parser, typed errors, and the client. The client is deliberately **not** a `DataSource` — UW is enrichment, not a price/chain fallback. I/O (`requests` + file cache) is kept separate from the pure parser so everything is unit-testable offline via an injected fake HTTP session and an injected clock.

**Tech Stack:** Python 3, `requests`, `pytest`, `unittest.mock`, stdlib `json`/`hashlib`/`pathlib`/`time`.

**Spec:** `docs/superpowers/specs/2026-08-16-unusualwhales-client-design.md`

## Global Constraints

- **Standalone client only** — do NOT implement the `DataSource` ABC or touch `data/sources/factory.py`.
- **No consumer wiring** — do NOT modify `engine/scorer.py`, `domain/aplus/*`, or `domain/gex/*`. This slice is the client and its tests, nothing else.
- **Base URL:** `https://api.unusualwhales.com` (module constant `_UW_API`).
- **Auth header:** `Authorization: Bearer <UNUSUAL_WHALES_API>`; **Accept:** `application/json`.
- **API key source:** `os.getenv("UNUSUAL_WHALES_API")`; already present in `.env`.
- **Cache dir:** `cache/unusual_whales/` under repo root (`Path(__file__).resolve().parents[2] / "cache" / "unusual_whales"`). `cache/` is already gitignored.
- **All unit tests run offline** — inject a fake session and fake clock; patch `time.sleep`. Never hit the network in a non-smoke test.
- **Follow existing idioms:** module-level `_UW_API` / `_CACHE_DIR` constants, `logging.getLogger(__name__)`, frozen dataclasses (like `RawContract` in `data/sources/base.py`).
- **Endpoint path + field names are provisional.** The proof-of-life endpoint is assumed to be `GET /api/stock/{ticker}/net-prem-ticks` with tick fields `net_call_premium` / `net_put_premium` / `tape_time`. Confirm against `GET /api/openapi` during Task 4; if names differ, adjust the parser and the fixture — the test *structure* stays valid.

---

### Task 1: Errors, result dataclass, and pure parser

**Files:**
- Create: `data/sources/unusual_whales.py`
- Create: `tests/data/sources/fixtures/unusual_whales_net_premium.json`
- Test: `tests/data/sources/test_unusual_whales.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `class UnusualWhalesError(Exception)`
  - `class UnusualWhalesAuthError(UnusualWhalesError)`
  - `class UnusualWhalesRateLimitError(UnusualWhalesError)`
  - `@dataclass(frozen=True) class NetPremiumSnapshot` with fields `ticker: str`, `net_call_premium: float`, `net_put_premium: float`, `net_premium: float`, `tilt: str` (`"bullish"|"bearish"|"neutral"`), `as_of: str`
  - `def parse_net_premium(payload: dict, ticker: str) -> NetPremiumSnapshot` — pure, no I/O. Uses the **last** tick in `payload["data"]` (cumulative intraday), computes `net_premium = net_call_premium - net_put_premium`, derives `tilt` from its sign, and raises `UnusualWhalesError` when `payload["data"]` is missing/empty.

- [ ] **Step 1: Create the fixture**

Create `tests/data/sources/fixtures/unusual_whales_net_premium.json`:

```json
{
  "data": [
    {"tape_time": "2026-08-14T19:55:00Z", "net_call_premium": "500000.0", "net_put_premium": "500000.0"},
    {"tape_time": "2026-08-14T20:00:00Z", "net_call_premium": "1250000.5", "net_put_premium": "800000.5"}
  ]
}
```

- [ ] **Step 2: Write the failing tests**

Create `tests/data/sources/test_unusual_whales.py`:

```python
import json
from pathlib import Path

import pytest

from data.sources.unusual_whales import (
    NetPremiumSnapshot,
    UnusualWhalesError,
    parse_net_premium,
)

_FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((_FIXTURES / name).read_text())


def test_parse_net_premium_uses_last_tick_and_computes_net():
    payload = _load("unusual_whales_net_premium.json")
    snap = parse_net_premium(payload, "SPY")
    assert isinstance(snap, NetPremiumSnapshot)
    assert snap.ticker == "SPY"
    assert snap.net_call_premium == 1250000.5
    assert snap.net_put_premium == 800000.5
    assert snap.net_premium == pytest.approx(450000.0)
    assert snap.tilt == "bullish"
    assert snap.as_of == "2026-08-14T20:00:00Z"


def test_parse_net_premium_bearish_when_puts_dominate():
    payload = {"data": [{"tape_time": "t", "net_call_premium": "10", "net_put_premium": "40"}]}
    assert parse_net_premium(payload, "QQQ").tilt == "bearish"


def test_parse_net_premium_neutral_when_equal():
    payload = {"data": [{"tape_time": "t", "net_call_premium": "25", "net_put_premium": "25"}]}
    assert parse_net_premium(payload, "IWM").tilt == "neutral"


def test_parse_net_premium_raises_on_empty_data():
    with pytest.raises(UnusualWhalesError):
        parse_net_premium({"data": []}, "SPY")
    with pytest.raises(UnusualWhalesError):
        parse_net_premium({}, "SPY")
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/data/sources/test_unusual_whales.py -v`
Expected: FAIL — `ModuleNotFoundError` / `ImportError` (module and names don't exist yet).

- [ ] **Step 4: Write the minimal implementation**

Create `data/sources/unusual_whales.py`:

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/data/sources/test_unusual_whales.py -v`
Expected: PASS (4 tests).

- [ ] **Step 6: Commit**

```bash
git add data/sources/unusual_whales.py tests/data/sources/test_unusual_whales.py tests/data/sources/fixtures/unusual_whales_net_premium.json
git commit -m "feat(unusualwhales): net-premium parser, snapshot type, and errors"
```

---

### Task 2: HTTP transport (`_get`) — auth, retry, error mapping

**Files:**
- Modify: `data/sources/unusual_whales.py`
- Test: `tests/data/sources/test_unusual_whales.py`

**Interfaces:**
- Consumes: `UnusualWhalesError`, `UnusualWhalesAuthError`, `UnusualWhalesRateLimitError` (Task 1).
- Produces:
  - `class UnusualWhalesClient` with `__init__(self, api_key=None, cache_dir=None, cache_ttl_seconds=3600, session=None, clock=None)`. `api_key` defaults to `os.getenv("UNUSUAL_WHALES_API")`; `session` defaults to a real `requests.Session()`; `clock` defaults to `time.time`.
  - `def _get(self, path: str, params: dict) -> dict` — sets auth + accept headers, does bounded exponential backoff (`[1, 2, 4]` seconds) on `429`/`5xx`, maps `401`/`403` → `UnusualWhalesAuthError` (no retry), `429`-after-retries → `UnusualWhalesRateLimitError`, other failures → `UnusualWhalesError`. Missing key → `UnusualWhalesAuthError`. Returns parsed JSON dict on `200`.

- [ ] **Step 1: Add test helpers and failing transport tests**

Append to `tests/data/sources/test_unusual_whales.py`:

```python
from unittest.mock import patch

from data.sources.unusual_whales import (
    UnusualWhalesAuthError,
    UnusualWhalesClient,
    UnusualWhalesRateLimitError,
)


class _FakeResponse:
    def __init__(self, status_code, json_data=None):
        self.status_code = status_code
        self._json_data = json_data if json_data is not None else {}

    def json(self):
        return self._json_data


class _FakeSession:
    """Returns queued responses in order; records calls."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        return self._responses.pop(0)


def _client(session, **kw):
    kw.setdefault("api_key", "test-key")
    kw.setdefault("clock", lambda: 1000.0)
    return UnusualWhalesClient(session=session, **kw)


def test_get_sets_bearer_and_accept_headers():
    session = _FakeSession([_FakeResponse(200, {"ok": True})])
    client = _client(session)
    client._get("/api/ping", {})
    headers = session.calls[0]["headers"]
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["Accept"] == "application/json"


def test_get_missing_key_raises_auth_error():
    client = UnusualWhalesClient(api_key="", session=_FakeSession([]))
    with pytest.raises(UnusualWhalesAuthError):
        client._get("/api/ping", {})


@pytest.mark.parametrize("status", [401, 403])
def test_get_auth_status_raises_auth_error_without_retry(status):
    session = _FakeSession([_FakeResponse(status)])
    with pytest.raises(UnusualWhalesAuthError):
        _client(session)._get("/api/ping", {})
    assert len(session.calls) == 1  # no retry


def test_get_rate_limit_retries_then_raises():
    session = _FakeSession([_FakeResponse(429), _FakeResponse(429),
                            _FakeResponse(429), _FakeResponse(429)])
    with patch("data.sources.unusual_whales.time.sleep") as sleep:
        with pytest.raises(UnusualWhalesRateLimitError):
            _client(session)._get("/api/ping", {})
    assert len(session.calls) == 4      # initial + 3 retries
    assert sleep.call_count == 3


def test_get_server_error_retries_then_succeeds():
    session = _FakeSession([_FakeResponse(500), _FakeResponse(200, {"ok": True})])
    with patch("data.sources.unusual_whales.time.sleep"):
        assert _client(session)._get("/api/ping", {}) == {"ok": True}
    assert len(session.calls) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/data/sources/test_unusual_whales.py -v`
Expected: FAIL — `ImportError` for `UnusualWhalesClient` (not defined yet).

- [ ] **Step 3: Implement the client scaffold and `_get`**

Edit `data/sources/unusual_whales.py`. Add imports at the top (with the existing ones):

```python
import os
import time
from pathlib import Path
from typing import Callable

import requests
```

Add the module cache-dir constant below `_UW_API`:

```python
_CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "unusual_whales"
_BACKOFFS = (1, 2, 4)  # seconds between retries on 429/5xx
```

Add the client class at the end of the module:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/data/sources/test_unusual_whales.py -v`
Expected: PASS (all Task 1 + Task 2 tests).

- [ ] **Step 5: Commit**

```bash
git add data/sources/unusual_whales.py tests/data/sources/test_unusual_whales.py
git commit -m "feat(unusualwhales): HTTP transport with auth, retry, and typed errors"
```

---

### Task 3: Caching + `net_premium()` public method

**Files:**
- Modify: `data/sources/unusual_whales.py`
- Test: `tests/data/sources/test_unusual_whales.py`

**Interfaces:**
- Consumes: `UnusualWhalesClient._get`, `parse_net_premium`, `NetPremiumSnapshot` (Tasks 1–2).
- Produces:
  - `def net_premium(self, ticker: str, date: str | None = None) -> NetPremiumSnapshot` — checks the file cache first; on miss calls `_get("/api/stock/{ticker}/net-prem-ticks", params)`, writes the raw payload to cache, then returns `parse_net_premium(payload, ticker)`.
  - Private helpers `_cache_key(self, path, params) -> str` (sha1 of path + sorted params), `_cache_path(self, key) -> Path`, `_read_cache(self, key) -> dict | None` (returns `None` when absent or older than `cache_ttl_seconds` per `clock()`), `_write_cache(self, key, payload)` (stores `{"fetched_at": clock(), "payload": payload}`).

- [ ] **Step 1: Write failing cache tests**

Append to `tests/data/sources/test_unusual_whales.py`:

```python
def _net_prem_payload():
    return {"data": [{"tape_time": "t", "net_call_premium": "300", "net_put_premium": "100"}]}


def test_net_premium_returns_snapshot(tmp_path):
    session = _FakeSession([_FakeResponse(200, _net_prem_payload())])
    client = _client(session, cache_dir=tmp_path)
    snap = client.net_premium("SPY")
    assert snap.ticker == "SPY"
    assert snap.net_premium == pytest.approx(200.0)
    assert snap.tilt == "bullish"
    assert session.calls[0]["url"].endswith("/api/stock/SPY/net-prem-ticks")


def test_net_premium_cache_hit_skips_second_http_call(tmp_path):
    session = _FakeSession([_FakeResponse(200, _net_prem_payload())])
    client = _client(session, cache_dir=tmp_path)
    client.net_premium("SPY")
    client.net_premium("SPY")            # second call must not hit transport
    assert len(session.calls) == 1


def test_net_premium_refetches_after_ttl_expiry(tmp_path):
    now = {"t": 1000.0}
    session = _FakeSession([
        _FakeResponse(200, _net_prem_payload()),
        _FakeResponse(200, _net_prem_payload()),
    ])
    client = UnusualWhalesClient(
        api_key="test-key", session=session, cache_dir=tmp_path,
        cache_ttl_seconds=60, clock=lambda: now["t"],
    )
    client.net_premium("SPY")
    now["t"] += 61                       # advance past TTL
    client.net_premium("SPY")
    assert len(session.calls) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/data/sources/test_unusual_whales.py -v`
Expected: FAIL — `AttributeError: 'UnusualWhalesClient' object has no attribute 'net_premium'`.

- [ ] **Step 3: Implement caching and `net_premium`**

Add `import hashlib` and `import json` to the imports in `data/sources/unusual_whales.py`. Add these methods to `UnusualWhalesClient`:

```python
    def net_premium(self, ticker: str, date: str | None = None) -> NetPremiumSnapshot:
        path = f"/api/stock/{ticker}/net-prem-ticks"
        params: dict = {} if date is None else {"date": date}
        key = self._cache_key(path, params)
        payload = self._read_cache(key)
        if payload is None:
            payload = self._get(path, params)
            self._write_cache(key, payload)
        return parse_net_premium(payload, ticker)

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
            data = json.loads(p.read_text())
        except (ValueError, OSError):
            return None
        if self._clock() - data.get("fetched_at", 0) >= self._cache_ttl:
            return None
        return data.get("payload")

    def _write_cache(self, key: str, payload: dict) -> None:
        self._cache_path(key).write_text(
            json.dumps({"fetched_at": self._clock(), "payload": payload})
        )
```

- [ ] **Step 4: Run the full module test file**

Run: `pytest tests/data/sources/test_unusual_whales.py -v`
Expected: PASS (all tests across Tasks 1–3).

- [ ] **Step 5: Commit**

```bash
git add data/sources/unusual_whales.py tests/data/sources/test_unusual_whales.py
git commit -m "feat(unusualwhales): net_premium() with TTL file cache"
```

---

### Task 4: Live smoke test + endpoint/field confirmation

**Files:**
- Test: `tests/data/sources/test_unusual_whales.py`

**Interfaces:**
- Consumes: `UnusualWhalesClient.net_premium` (Task 3).
- Produces: one network test, skipped unless `UW_LIVE=1` and a real key are present.

- [ ] **Step 1: Confirm the real endpoint and field names**

Fetch the OpenAPI spec and locate the per-ticker net-premium operation:

Run: `curl -s -H "Authorization: Bearer $UNUSUAL_WHALES_API" -H "Accept: application/json" "https://api.unusualwhales.com/api/openapi" | python -m json.tool | grep -i "net-prem"`

Then hit the endpoint once for `SPY` and inspect the real field names:

Run: `curl -s -H "Authorization: Bearer $UNUSUAL_WHALES_API" -H "Accept: application/json" "https://api.unusualwhales.com/api/stock/SPY/net-prem-ticks" | python -m json.tool | head -40`

If the path or the tick field names differ from the assumed `net_call_premium` / `net_put_premium` / `tape_time`, update `net_premium()`'s path, `parse_net_premium()`, and `tests/data/sources/fixtures/unusual_whales_net_premium.json` to match, then re-run the Task 1–3 tests to confirm they still pass.

- [ ] **Step 2: Add the skip-by-default live smoke test**

Append to `tests/data/sources/test_unusual_whales.py`:

```python
import os as _os


@pytest.mark.skipif(
    _os.getenv("UW_LIVE") != "1" or not _os.getenv("UNUSUAL_WHALES_API"),
    reason="live UnusualWhales test; set UW_LIVE=1 and UNUSUAL_WHALES_API to run",
)
def test_net_premium_live_smoke(tmp_path):
    client = UnusualWhalesClient(cache_dir=tmp_path)
    snap = client.net_premium("SPY")
    assert snap.ticker == "SPY"
    assert snap.tilt in {"bullish", "bearish", "neutral"}
    assert isinstance(snap.net_premium, float)
```

- [ ] **Step 3: Run the offline suite (smoke skipped)**

Run: `pytest tests/data/sources/test_unusual_whales.py -v`
Expected: PASS; the live smoke test shows as SKIPPED.

- [ ] **Step 4: Run the live smoke test manually (optional, needs network + key)**

Run: `UW_LIVE=1 pytest tests/data/sources/test_unusual_whales.py::test_net_premium_live_smoke -v`
Expected: PASS with a populated `NetPremiumSnapshot` for SPY.

- [ ] **Step 5: Confirm no regressions across the repo suite**

Run: `pytest -q`
Expected: the existing suite still passes; the new module adds tests, breaks none.

- [ ] **Step 6: Commit**

```bash
git add data/sources/unusual_whales.py tests/data/sources/test_unusual_whales.py tests/data/sources/fixtures/unusual_whales_net_premium.json
git commit -m "test(unusualwhales): live smoke test; confirm endpoint + fields"
```

---

## Self-Review

**Spec coverage:**
- Standalone client, not `DataSource` → Task 2 (`UnusualWhalesClient`, no ABC). ✔
- Base URL / auth / accept headers → Task 2 (`_UW_API`, `_get` headers). ✔
- Net-premium proof-of-life endpoint → Task 3 (`net_premium`), confirmed in Task 4. ✔
- `NetPremiumSnapshot` frozen dataclass → Task 1. ✔
- Pure parser separated from I/O → Task 1 (`parse_net_premium`). ✔
- File cache under `cache/unusual_whales/`, TTL, hit-skips-HTTP → Task 3. ✔
- Typed errors (base/auth/rate-limit) → Task 1 (defined), Task 2 (raised). ✔
- Retry/backoff on 429/5xx; 401/403 no-retry → Task 2. ✔
- Injectable `session` + `clock` for offline tests → Task 2 (constructor). ✔
- Full test matrix (parse, headers, 401, 429-retry, 5xx-retry, cache-hit, TTL, missing-key) → Tasks 1–3. ✔
- Live smoke test, skip-by-default → Task 4. ✔
- Out-of-scope items (scorer/A+/GEX/factory/streaming) → untouched by every task. ✔

**Placeholder scan:** No TBD/TODO/"handle edge cases"/vague steps — every code step has real code. The provisional endpoint/field names are explicitly resolved in Task 4 Step 1, not left open. ✔

**Type consistency:** `NetPremiumSnapshot` fields, `parse_net_premium(payload, ticker)`, `UnusualWhalesClient(api_key, cache_dir, cache_ttl_seconds, session, clock)`, `_get(path, params)`, `net_premium(ticker, date)`, and the three error classes are named identically across Tasks 1–4 and their tests. ✔
