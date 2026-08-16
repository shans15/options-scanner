# UnusualWhales Client — Plumbing Slice (Design)

**Date:** 2026-08-16
**Status:** Approved design, pre-implementation
**Scope:** Foundation only — a standalone, cached, well-tested client with one
proof-of-life endpoint. No scoring, A+, GEX, or pipeline wiring in this slice.

## Problem

`UNUSUAL_WHALES_API` has lived in `.env` for a while but is referenced nowhere
in the codebase. UnusualWhales (UW) exposes data that fills gaps our own design
docs already flag — real OI change (A+ liquidity placeholder), native/historical
GEX (approximated in the intraday-MR and EOD-shakeout specs), net options
premium / flow (no smart-money term exists anywhere today), and dark-pool prints
(EOD tactical layer). Before any of those consumer slices can be built, we need
a reliable, rate-limit-aware, testable way to *talk to UW at all*.

This slice builds exactly that and nothing more.

## Non-Goals (YAGNI)

- No changes to `engine/scorer.py`, `domain/aplus/*`, or `domain/gex/*`.
- No wiring into the `DataSource` fallback chain (`data/sources/factory.py`).
- No GEX, dark-pool, greeks, or flow-alert endpoints yet — only net premium.
- No websocket / streaming client.
- No CLI command. The client is a library called by future slices.

The client is deliberately built so each of the above is a small, additive
follow-up, not a rewrite.

## Architecture Decision: standalone client, not a `DataSource`

The `DataSource` ABC (`data/sources/base.py`) is defined around price/chain
fetching — `fetch_spot`, `fetch_price_history`, `fetch_option_chain`,
`fetch_price_history_ohlcv`. UW's value-add (net premium, flow, GEX, dark pool)
does not map onto that interface. Implementing `DataSource` would force four
`NotImplementedError` stubs and imply UW belongs in the Schwab→yahoo→yf→stooq
fallback chain, which it does not — it is an *enrichment* source, called
explicitly, never a substitute for a price/chain provider.

Therefore: a standalone `UnusualWhalesClient` living at
`data/sources/unusual_whales.py`, beside the other sources but outside the ABC.

## API Contract (verified 2026-08-16)

- **Base URL:** `https://api.unusualwhales.com`
- **Auth header:** `Authorization: Bearer <UNUSUAL_WHALES_API>`
- **Accept header:** `application/json`
- **Proof-of-life endpoint:** per-ticker net premium ticks —
  `GET /api/stock/{ticker}/net-prem-ticks` (intraday net call/put premium).
  Exact path + field names to be confirmed against the OpenAPI spec at
  `GET /api/openapi` during implementation (the doc site was reachable but the
  individual operation page 404'd on fetch; OpenAPI is the source of truth).
- **Rate limits:** 30k req/day (trial) · 40k (basic) · unlimited (advanced).
  History: 90d (trial) / 2y (paid). **Caching is mandatory**, not optional —
  the daily quota is the binding constraint, so a cache hit must avoid the HTTP
  call entirely.

## Components

### 1. `UnusualWhalesClient` (`data/sources/unusual_whales.py`)

```python
class UnusualWhalesClient:
    def __init__(
        self,
        api_key: str | None = None,        # defaults to os.getenv("UNUSUAL_WHALES_API")
        cache_dir: Path | None = None,     # defaults to cache/unusual_whales/
        cache_ttl_seconds: int = 3600,     # net premium is intraday; tune per endpoint later
        session: requests.Session | None = None,  # injectable for tests
        clock: Callable[[], float] | None = None,  # defaults to time.time; injectable for TTL tests
    ) -> None: ...

    def net_premium(self, ticker: str, date: str | None = None) -> NetPremiumSnapshot: ...

    # private
    def _get(self, path: str, params: dict) -> dict: ...
    def _cache_path(self, key: str) -> Path: ...
```

- `api_key` missing/empty → raise `UnusualWhalesAuthError` at call time (not
  construction — mirrors lazy failure of the other sources).
- Follows existing idioms: module-level `_UW_API` and `_CACHE_DIR` constants,
  `cache/unusual_whales/` under the repo root
  (`Path(__file__).resolve().parents[2] / "cache" / "unusual_whales"`),
  `logging.getLogger(__name__)`, `requests`.
- **Divergence from existing sources (deliberate):** `session` and `clock` are
  injectable. Existing sources call `requests.get`/`time.sleep` directly, which
  makes them awkward to unit-test without network. Injecting a transport + clock
  lets every test in this slice run offline and deterministically. This is the
  "improve the pattern you're working in" call; it does not change behavior when
  the args are omitted (defaults to a real `requests.Session` and `time.time`).

### 2. `_get` — the transport

- Sets `Authorization: Bearer <key>` and `Accept: application/json`.
- Bounded exponential backoff on `429` and `5xx` (e.g. 3 attempts, 1s/2s/4s).
- `401`/`403` → `UnusualWhalesAuthError` immediately (no retry — creds are wrong).
- `429` after exhausting retries → `UnusualWhalesRateLimitError`.
- Any other `requests` failure or JSON decode error after retries →
  `UnusualWhalesError`.
- Routes through the cache: cache key = endpoint path + sorted params (+ date).
  On hit within TTL, return cached JSON without any HTTP call.

### 3. `NetPremiumSnapshot` (frozen dataclass)

Matches the `RawContract` / `GexContext` idiom (`@dataclass(frozen=True)`).
Exact fields finalized against the real response, but the intended shape:

```python
@dataclass(frozen=True)
class NetPremiumSnapshot:
    ticker: str
    net_call_premium: float     # $ premium into calls
    net_put_premium: float      # $ premium into puts
    net_premium: float          # net_call_premium - net_put_premium
    tilt: Literal["bullish", "bearish", "neutral"]  # derived from net_premium sign/threshold
    as_of: str                  # timestamp/date from the response
```

### 4. Pure parsing, separated from I/O

A module-level pure function `parse_net_premium(payload: dict, ticker: str) ->
NetPremiumSnapshot` does the JSON→dataclass mapping with **no** network or file
access. `net_premium()` = cache/`_get` (I/O) + `parse_net_premium` (pure). This
is what makes the parser unit-testable against a saved fixture.

### 5. Caching

- File-based under `cache/unusual_whales/`, one JSON file per cache key
  (`<sha1-or-safe-key>.json`), created with `mkdir(parents=True, exist_ok=True)`
  in `__init__` (like `CoinbaseSource`).
- Each cache file stores `{ "fetched_at": <epoch>, "payload": <raw json> }`.
- On read: if `clock() - fetched_at < cache_ttl_seconds`, use it; else refetch.

### 6. Errors (`data/sources/unusual_whales.py`)

```python
class UnusualWhalesError(Exception): ...            # base
class UnusualWhalesAuthError(UnusualWhalesError): ...      # missing key / 401 / 403
class UnusualWhalesRateLimitError(UnusualWhalesError): ... # 429 after retries
```

## Data Flow

```
caller
  → client.net_premium(ticker)
      → _cache_path(key) exists & fresh?  ── yes ──▶ load JSON ─┐
      → no: _get(path, params)                                  │
            → requests.get (auth + accept headers)              │
            → retry/backoff on 429/5xx                          │
            → write { fetched_at, payload } to cache            │
            → return payload ───────────────────────────────────┤
  → parse_net_premium(payload, ticker)  ◀───────────────────────┘
  → NetPremiumSnapshot
```

## Testing (TDD)

All unit tests inject a fake transport (a stub `session` whose `.get` returns
canned `Response`-like objects) and a fake `clock` — **no live network**.
Fixture: one saved real net-premium JSON payload under `tests/fixtures/`.

1. `parse_net_premium` maps a fixture payload to the right `NetPremiumSnapshot`
   (including `net_premium` arithmetic and `tilt` derivation).
2. `_get` sets `Authorization: Bearer <key>` and `Accept: application/json`.
3. `401`/`403` → `UnusualWhalesAuthError`, no retry.
4. `429` retried N times then → `UnusualWhalesRateLimitError`.
5. `5xx` retried then succeeds on a later attempt (transport returns 500 then 200).
6. Cache hit: second `net_premium` call for same key makes **zero** additional
   transport calls (assert call count == 1).
7. Cache TTL expiry: advancing the fake clock past TTL triggers a refetch.
8. Missing/empty API key → `UnusualWhalesAuthError`.

One live smoke test hitting real net-premium for `SPY`, marked skip-by-default
(e.g. `@pytest.mark.skipif` on absence of a real key / a `UW_LIVE=1` env gate),
so CI stays offline but the real endpoint can be validated on demand.

## Files Touched

| File | Change |
|---|---|
| `data/sources/unusual_whales.py` | New — client, snapshot dataclass, parser, errors |
| `tests/data/sources/test_unusual_whales.py` | New — the 8 unit tests above |
| `tests/fixtures/unusual_whales_net_premium.json` | New — one saved real payload |
| `cache/unusual_whales/` | New cache dir (created at runtime; gitignored like other caches) |

## Verification of "done"

- `pytest tests/data/sources/test_unusual_whales.py` green, all offline.
- Manual/live: `UW_LIVE=1 pytest -k smoke` (or a one-liner in a REPL) returns a
  populated `NetPremiumSnapshot` for `SPY` against the real API.

## Follow-up slices (not this spec)

Each is additive on this foundation: `net_premium → A+/composite` scoring term;
`gex()` → real/historical GEX into `domain/gex`; `dark_pool()` + `max_pain()`
→ EOD tactical layer; OI-change → A+ liquidity placeholder.
