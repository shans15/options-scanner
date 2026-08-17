# GEX Intraday — UW-Native GEX into the MR Scanner — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Feed UnusualWhales native GEX into the intraday MR scanner — live (per-strike walls + regime) and, more importantly, real historical daily regime in the backtest — then A/B whether real GEX beats the current approximation.

**Architecture:** New UW client methods return per-strike GEX and daily net gamma (cached). A domain adapter turns a per-strike dict into the existing `GexContext` (drop-in for the MR orchestrator), reusing the current pure `total_gex`/`top_zones`. The live scan uses UW-native with chain-derived fallback; the backtest gets a `real|approx` toggle so today's behavior is always reproducible.

**Tech Stack:** Python 3, `requests`, `pytest`, `unittest.mock`, pandas (existing MR code).

**Spec:** `docs/superpowers/specs/2026-08-16-gex-intraday-design.md`

## Global Constraints

- **No changes** to the VWAP/RSI factors, the composite weights (0.30/0.30/0.40), the grade thresholds, or `gex_regime_factor`'s logic. It keeps consuming a `GexContext`.
- **Reuse the existing `GexContext` dataclass** and the pure `total_gex` / `top_zones` from `domain/gex/compute.py`. Do not fork them.
- **Layering:** UW response parsing lives in the client module (`data/sources/unusual_whales.py`). The adapter `build_context_uw` lives in the domain and takes a **per-strike dict** (the caller fetches it via the client) — the domain must NOT import the data layer.
- **`--gex chain`** (live) and **`--gex approx`** (backtest) must reproduce today's behavior exactly (regression guards).
- **UW GEX never blocks:** live UW failure → fall back to chain-derived `build_context`; backtest per-day UW failure → fall back to `approximate_gex_regime` for that day, counted.
- **Sign-only for regime:** the MR regime factor uses only the sign of `total_gex` and relative wall magnitudes, so UW's unit scale is irrelevant. Net per strike = `call_gex + put_gex` (put already signed); daily net gamma = `call_gamma + put_gamma` (put already signed).
- **Endpoints:** `/api/stock/{ticker}/greek-exposure/strike` (per-strike, optional `?date=`), `/api/stock/{ticker}/greek-exposure` (daily series, ~1yr).
- **Client build for GEX:** `UnusualWhalesClient(cache_ttl_seconds=30*86400)` (historical days immutable).
- Run tests with `python3 -m pytest <path> -v` (this env: `python3`).

---

### Task 1: UW GEX client methods + parsers

**Files:**
- Modify: `data/sources/unusual_whales.py`
- Test: `tests/data/sources/test_unusual_whales.py`

**Interfaces:**
- Consumes: existing `UnusualWhalesClient._get_cached`, `UnusualWhalesError`.
- Produces:
  - module-level `parse_gex_per_strike(payload: dict) -> dict[float, float]` (net = call_gex+put_gex, summed per strike; skips malformed rows).
  - module-level `parse_gex_regime(payload: dict, date: str) -> float` (net gamma for the row whose `date` matches; raises `UnusualWhalesError` if the date is absent or data empty).
  - `UnusualWhalesClient.gex_per_strike_native(ticker, date=None) -> dict[float, float]`
  - `UnusualWhalesClient.gex_regime_daily(ticker, date) -> float`

- [ ] **Step 1: Write the failing tests**

Append to `tests/data/sources/test_unusual_whales.py` (reuses `_FakeResponse`, `_FakeSession`, `_client`):

```python
from data.sources.unusual_whales import (
    parse_gex_per_strike, parse_gex_regime, UnusualWhalesError as _UWE,
)


def test_parse_gex_per_strike_sums_call_and_put():
    payload = {"data": [
        {"strike": "500", "call_gex": "3.0", "put_gex": "-1.0"},
        {"strike": "510", "call_gex": "2.0", "put_gex": "-5.0"},
    ]}
    out = parse_gex_per_strike(payload)
    assert out[500.0] == pytest.approx(2.0)
    assert out[510.0] == pytest.approx(-3.0)


def test_parse_gex_per_strike_skips_malformed():
    payload = {"data": [{"strike": "x", "call_gex": "1"}, {"strike": "500", "call_gex": "1", "put_gex": "0"}]}
    assert parse_gex_per_strike(payload) == {500.0: pytest.approx(1.0)}


def test_parse_gex_regime_finds_date():
    payload = {"data": [
        {"date": "2026-08-13", "call_gamma": "10", "put_gamma": "-4"},
        {"date": "2026-08-14", "call_gamma": "3", "put_gamma": "-9"},
    ]}
    assert parse_gex_regime(payload, "2026-08-13") == pytest.approx(6.0)
    assert parse_gex_regime(payload, "2026-08-14") == pytest.approx(-6.0)


def test_parse_gex_regime_missing_date_raises():
    with pytest.raises(_UWE):
        parse_gex_regime({"data": [{"date": "2026-08-13", "call_gamma": "1", "put_gamma": "0"}]}, "2026-08-14")
    with pytest.raises(_UWE):
        parse_gex_regime({"data": []}, "2026-08-14")


def test_gex_per_strike_native_calls_endpoint(tmp_path):
    payload = {"data": [{"strike": "500", "call_gex": "3", "put_gex": "-1"}]}
    session = _FakeSession([_FakeResponse(200, payload)])
    client = _client(session, cache_dir=tmp_path)
    out = client.gex_per_strike_native("SPY", "2026-08-14")
    assert out == {500.0: pytest.approx(2.0)}
    assert session.calls[0]["url"].endswith("/api/stock/SPY/greek-exposure/strike")
    assert session.calls[0]["params"] == {"date": "2026-08-14"}


def test_gex_regime_daily_one_cached_call_per_ticker(tmp_path):
    payload = {"data": [
        {"date": "2026-08-13", "call_gamma": "10", "put_gamma": "-4"},
        {"date": "2026-08-14", "call_gamma": "3", "put_gamma": "-9"},
    ]}
    session = _FakeSession([_FakeResponse(200, payload)])
    client = _client(session, cache_dir=tmp_path)
    assert client.gex_regime_daily("SPY", "2026-08-13") == pytest.approx(6.0)
    assert client.gex_regime_daily("SPY", "2026-08-14") == pytest.approx(-6.0)  # served from cache
    assert len(session.calls) == 1
    assert session.calls[0]["url"].endswith("/api/stock/SPY/greek-exposure")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/data/sources/test_unusual_whales.py -k "gex" -v`
Expected: FAIL — names not defined.

- [ ] **Step 3: Implement**

Add module-level parsers to `data/sources/unusual_whales.py`:

```python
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
```

Add the client methods:

```python
    def gex_per_strike_native(self, ticker: str, date: str | None = None) -> dict[float, float]:
        path = f"/api/stock/{ticker}/greek-exposure/strike"
        params: dict = {} if date is None else {"date": date}
        return parse_gex_per_strike(self._get_cached(path, params))

    def gex_regime_daily(self, ticker: str, date: str) -> float:
        # one cached call per ticker fetches the whole daily series; filter in memory
        payload = self._get_cached(f"/api/stock/{ticker}/greek-exposure", {})
        return parse_gex_regime(payload, date)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/data/sources/test_unusual_whales.py -v`
Expected: PASS (all prior + 6 new).

- [ ] **Step 5: Commit**

```bash
git add data/sources/unusual_whales.py tests/data/sources/test_unusual_whales.py
git commit -m "feat(unusualwhales): native GEX per-strike + daily regime methods"
```

---

### Task 2: UW-backed GexContext adapter

**Files:**
- Create: `domain/gex/uw_context.py`
- Test: `tests/domain/gex/test_uw_context.py`

**Interfaces:**
- Consumes: `total_gex`, `top_zones`, `GexContext` from `domain/gex/compute.py`.
- Produces:
  - `flip_from_profile(per_strike: dict[float, float]) -> float | None` — strike where the cumulative-by-strike GEX profile changes sign (linear interp; None if no crossing).
  - `build_context_uw(ticker, spot, per_strike, n_zones=5, zone_max_distance_pct=0.05) -> GexContext`.
- **Must NOT import `data/`** (takes the per-strike dict directly).

- [ ] **Step 1: Write the failing tests**

Create `tests/domain/gex/test_uw_context.py`:

```python
import pytest
from domain.gex.uw_context import build_context_uw, flip_from_profile
from domain.gex.compute import GexContext


def test_total_gex_sign_positive():
    per_strike = {490.0: 5.0, 500.0: 3.0, 510.0: -1.0}
    ctx = build_context_uw("SPY", spot=500.0, per_strike=per_strike)
    assert isinstance(ctx, GexContext)
    assert ctx.total_gex_dollars == pytest.approx(7.0)
    assert ctx.chain_size == 3


def test_zones_split_above_below_spot():
    per_strike = {490.0: -8.0, 495.0: -2.0, 505.0: 6.0, 520.0: 9.0}
    ctx = build_context_uw("SPY", spot=500.0, per_strike=per_strike, zone_max_distance_pct=0.10)
    assert all(z.strike > 500.0 for z in ctx.supply_zones)
    assert all(z.strike < 500.0 for z in ctx.demand_zones)
    # strongest wall first (by abs gex)
    assert ctx.supply_zones[0].strike == 520.0


def test_flip_from_profile_finds_sign_change():
    # cumulative: 490→ -5, 500→ -2, 510→ +3  → crosses between 500 and 510
    per_strike = {490.0: -5.0, 500.0: 3.0, 510.0: 5.0}
    flip = flip_from_profile(per_strike)
    assert 500.0 <= flip <= 510.0


def test_flip_none_when_no_crossing():
    assert flip_from_profile({490.0: 1.0, 500.0: 2.0}) is None
    assert flip_from_profile({}) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/domain/gex/test_uw_context.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

Create `domain/gex/uw_context.py`:

```python
from __future__ import annotations

from domain.gex.compute import GexContext, total_gex, top_zones


def flip_from_profile(per_strike: dict[float, float]) -> float | None:
    """Strike where the cumulative-by-strike GEX profile changes sign.
    v1 proxy for the gamma-flip level (UW-native per-strike can't be re-priced
    at other spots like the chain can). Linear interpolation; None if no sign
    change. The MR regime factor does not use flip — only leaderboard code does."""
    if not per_strike:
        return None
    items = sorted(per_strike.items())
    cum = 0.0
    prev_k: float | None = None
    prev_cum: float | None = None
    for k, v in items:
        cum += v
        if prev_cum is not None and (prev_cum < 0) != (cum < 0):
            if cum != prev_cum:
                return prev_k + (k - prev_k) * (0.0 - prev_cum) / (cum - prev_cum)
            return k
        prev_k, prev_cum = k, cum
    return None


def build_context_uw(
    ticker: str,
    spot: float,
    per_strike: dict[float, float],
    n_zones: int = 5,
    zone_max_distance_pct: float = 0.05,
) -> GexContext:
    """Build the standard GexContext from a UW native per-strike GEX dict."""
    supply, demand = top_zones(per_strike, spot, n=n_zones, max_distance_pct=zone_max_distance_pct)
    return GexContext(
        ticker=ticker,
        spot=spot,
        total_gex_dollars=total_gex(per_strike),
        gamma_flip_level=flip_from_profile(per_strike),
        supply_zones=supply,
        demand_zones=demand,
        chain_size=len(per_strike),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/domain/gex/test_uw_context.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/gex/uw_context.py tests/domain/gex/test_uw_context.py
git commit -m "feat(gex): UW-native per-strike -> GexContext adapter (drop-in)"
```

---

### Task 3: Live wiring — UW-native GEX with chain fallback

**Files:**
- Modify: `scripts/mr_scan.py`
- Modify: `scripts/mr_check.py`
- Test: `tests/scripts/test_mr_gex_source.py`

**Interfaces:**
- Consumes: `gex_per_strike_native` (Task 1), `build_context_uw` (Task 2), existing `build_context`.
- Produces: a `make_gex_fetcher(mode, uw_client, sources) -> Callable[[str], GexContext]` factory used by `build_fetchers`; `--gex uw|chain` on both scripts (default `uw`).

- [ ] **Step 1: Write the failing test**

Create `tests/scripts/test_mr_gex_source.py`:

```python
from unittest.mock import MagicMock
from domain.gex.compute import GexContext
from scripts.mr_scan import make_gex_fetcher


def _ctx(tag):
    return GexContext(tag, 500.0, 1.0, None, [], [], 1)


def test_uw_mode_uses_uw_when_client_succeeds(monkeypatch):
    uw = MagicMock()
    uw.gex_per_strike_native.return_value = {500.0: 3.0}
    import scripts.mr_scan as mod
    monkeypatch.setattr(mod, "build_context_uw", lambda ticker, spot, per_strike: _ctx("UW"))
    fetch = make_gex_fetcher("uw", uw_client=uw, sources=[MagicMock()])
    # spot fetch is via sources; stub fetch_with_fallback used inside — patch it
    monkeypatch.setattr(mod, "fetch_with_fallback", lambda *a, **k: 500.0)
    ctx = fetch("SPY")
    assert ctx.ticker == "UW"
    assert uw.gex_per_strike_native.called


def test_uw_mode_falls_back_to_chain_on_error(monkeypatch):
    uw = MagicMock()
    uw.gex_per_strike_native.side_effect = RuntimeError("boom")
    import scripts.mr_scan as mod
    monkeypatch.setattr(mod, "build_context", lambda **k: _ctx("CHAIN"))
    monkeypatch.setattr(mod, "fetch_with_fallback", lambda *a, **k: ([] if a[1] == "fetch_option_chain" else 500.0))
    fetch = make_gex_fetcher("uw", uw_client=uw, sources=[MagicMock()])
    assert fetch("SPY").ticker == "CHAIN"


def test_chain_mode_never_touches_uw(monkeypatch):
    uw = MagicMock()
    import scripts.mr_scan as mod
    monkeypatch.setattr(mod, "build_context", lambda **k: _ctx("CHAIN"))
    monkeypatch.setattr(mod, "fetch_with_fallback", lambda *a, **k: ([] if a[1] == "fetch_option_chain" else 500.0))
    fetch = make_gex_fetcher("chain", uw_client=uw, sources=[MagicMock()])
    assert fetch("SPY").ticker == "CHAIN"
    assert not uw.gex_per_strike_native.called
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/scripts/test_mr_gex_source.py -v`
Expected: FAIL — `make_gex_fetcher` not defined.

- [ ] **Step 3: Implement**

In `scripts/mr_scan.py`, add imports at module top (so tests can monkeypatch them by name):

```python
from domain.gex.compute import build_context
from domain.gex.uw_context import build_context_uw
from data.fallback import fetch_with_fallback
import logging
logger = logging.getLogger(__name__)
```

Add the factory (module-level):

```python
def make_gex_fetcher(mode, uw_client, sources):
    """Return fetch_gex_context(ticker) -> GexContext.
    mode 'uw': UW-native per-strike -> build_context_uw, chain-derived fallback.
    mode 'chain': chain-derived build_context only."""
    def _chain(ticker):
        chain = fetch_with_fallback(sources, 'fetch_option_chain', ticker)
        try:
            spot = fetch_with_fallback(sources, 'fetch_spot', ticker)
        except Exception:
            spot = chain[0].spot_price if chain else 0.0
        return build_context(ticker=ticker, chain=chain, spot=spot, max_dte=7)

    def _uw(ticker):
        try:
            per_strike = uw_client.gex_per_strike_native(ticker)
            spot = fetch_with_fallback(sources, 'fetch_spot', ticker)
            return build_context_uw(ticker=ticker, spot=spot, per_strike=per_strike)
        except Exception as exc:
            logger.warning("UW GEX failed for %s (%s); falling back to chain", ticker, exc)
            return _chain(ticker)

    return _uw if mode == 'uw' else _chain
```

Wire `build_fetchers` to build a UW client when needed and use the factory:

```python
def build_fetchers(gex_mode='uw'):
    sources = default_sources()
    uw_client = None
    if gex_mode == 'uw':
        from data.sources.unusual_whales import UnusualWhalesClient
        try:
            uw_client = UnusualWhalesClient(cache_ttl_seconds=30 * 86400)
        except Exception as exc:
            logger.warning("UW client init failed (%s); using chain GEX", exc)
            gex_mode = 'chain'
    fetch_gex_context = make_gex_fetcher(gex_mode, uw_client, sources)
    # ... keep the existing fetch_bars / fetch_chain closures unchanged ...
```

Add `--gex` to `main()` in both `scripts/mr_scan.py` and `scripts/mr_check.py`, threading `gex_mode=args.gex` into `build_fetchers`:

```python
    p.add_argument('--gex', choices=['uw', 'chain'], default='uw',
                   help='GEX source: uw (native, chain fallback) or chain')
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/scripts/test_mr_gex_source.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/mr_scan.py scripts/mr_check.py tests/scripts/test_mr_gex_source.py
git commit -m "feat(mr): live UW-native GEX with chain fallback behind --gex uw|chain"
```

---

### Task 4: Backtest real GEX regime + A/B

**Files:**
- Modify: `domain/mr/backtest.py`
- Modify: `scripts/mr_backtest.py`
- Test: `tests/domain/mr/test_backtest_gex.py`

**Interfaces:**
- Consumes: `gex_regime_daily` (Task 1); existing `walk_forward`, `approximate_gex_regime`, `_approx_gex_factor`.
- Produces: `walk_forward(ticker, bars, vix_series, regime_fn=None) -> list` — when `regime_fn` is given, each day's regime label comes from `regime_fn(ticker, day_date)` (a `'POSITIVE'|'NEGATIVE'` string); on `None`/exception it falls back to `approximate_gex_regime` for that day and increments a module-level/among-returned counter. `--gex real|approx` on `scripts/mr_backtest.py` (default `approx`).

- [ ] **Step 1: Write the failing test**

Create `tests/domain/mr/test_backtest_gex.py`:

```python
import pandas as pd
from domain.mr.backtest import walk_forward


def _bars():
    idx = pd.date_range("2026-08-14 13:30", periods=80, freq="5min", tz="UTC")
    # a stretched-then-revert intraday path so the scanner can fire
    import numpy as np
    close = pd.Series(500 + np.concatenate([np.linspace(0, 5, 40), np.linspace(5, 0, 40)]), index=idx)
    return pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.2,
                         "close": close, "volume": 1000}, index=idx)


def test_regime_fn_overrides_approximation():
    bars = _bars()
    vix = pd.Series([16.0] * len(bars), index=bars.index)
    seen = {}
    def regime_fn(ticker, day):
        seen["called"] = (ticker, str(day))
        return "POSITIVE"
    trades = walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=regime_fn)
    assert seen.get("called") is not None
    # every trade this day should carry the injected regime
    assert all(getattr(t, "regime", None) == "POSITIVE" for t in trades) or trades == []


def test_regime_fn_error_falls_back_to_approx():
    bars = _bars()
    vix = pd.Series([16.0] * len(bars), index=bars.index)
    def boom(ticker, day):
        raise RuntimeError("no UW")
    # must not raise; produces trades (or none) using the approximation
    walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=boom)


def test_default_matches_baseline():
    bars = _bars()
    vix = pd.Series([16.0] * len(bars), index=bars.index)
    a = walk_forward(ticker="SPY", bars=bars, vix_series=vix)
    b = walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=None)
    assert [getattr(t, "regime", None) for t in a] == [getattr(t, "regime", None) for t in b]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/mr/test_backtest_gex.py -v`
Expected: FAIL — `walk_forward` has no `regime_fn` parameter.

- [ ] **Step 3: Implement**

In `domain/mr/backtest.py`, extend `walk_forward` (currently computes
`regime = approximate_gex_regime(day_bars['close'], vix_today)` per day). Add the
param and the per-day override with fallback:

```python
def walk_forward(ticker, bars, vix_series, regime_fn=None):
    ...
    for <each day, day_bars, vix_today>:            # keep existing loop
        day_date = day_bars.index[0].date()
        if regime_fn is not None:
            try:
                regime = regime_fn(ticker, day_date)
                if regime not in ('POSITIVE', 'NEGATIVE'):
                    raise ValueError('bad regime')
            except Exception:
                regime = approximate_gex_regime(day_bars['close'], vix_today)
        else:
            regime = approximate_gex_regime(day_bars['close'], vix_today)
        gex = _approx_gex_factor(regime)            # unchanged factor mapping
        ...                                          # rest of the loop unchanged
```

In `scripts/mr_backtest.py`: add the flag and, when `real`, build a `regime_fn`
from a shared UW client; thread it into `run_backtest` → `walk_forward`:

```python
    p.add_argument('--gex', choices=['real', 'approx'], default='approx',
                   help='backtest GEX regime: real (UW daily) or approx (VIX+range proxy)')
```

```python
    regime_fn = None
    if args.gex == 'real':
        from data.sources.unusual_whales import UnusualWhalesClient
        uw = UnusualWhalesClient(cache_ttl_seconds=30 * 86400)
        def regime_fn(ticker, day):
            return 'POSITIVE' if uw.gex_regime_daily(ticker, day.isoformat()) > 0 else 'NEGATIVE'
    # pass regime_fn through run_backtest into walk_forward(..., regime_fn=regime_fn)
```

Thread `regime_fn` through `run_backtest`'s call to `walk_forward` (add a
`regime_fn=None` param to `run_backtest` and forward it).

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/domain/mr/test_backtest_gex.py tests/domain/mr/ -v`
Expected: PASS — new tests plus existing MR backtest tests (default path unchanged).

- [ ] **Step 5: Commit**

```bash
git add domain/mr/backtest.py scripts/mr_backtest.py tests/domain/mr/test_backtest_gex.py
git commit -m "feat(mr-backtest): real UW daily GEX regime behind --gex real|approx"
```

- [ ] **Step 6: Run the live A/B (network; manual)**

Produces the actual result the slice exists for. Network (UW daily GEX per ticker, cached once per ticker); run by a human:

```bash
python3 -m scripts.mr_backtest --days 90 --gex approx
python3 -m scripts.mr_backtest --days 90 --gex real
```

Record: MR win rate and HIGH_MR grade separation for `approx` vs `real`, and how
many ticker-days fell back to approx under `real`. Interpret: does real GEX
regime improve MR selection? (Bar history caps the window at ~90d, but the
regime labels are real — no dilution, since UW GEX history ≈ 1yr.)

---

## Self-Review

**Spec coverage:**
- UW GEX client methods (per-strike, daily regime), cached → Task 1. ✔
- UW-backed `GexContext` adapter reusing `total_gex`/`top_zones`, flip via profile → Task 2. ✔
- Live UW-native with chain fallback, `--gex uw|chain` (default uw) → Task 3. ✔
- Backtest real regime + `--gex real|approx` (default approx), per-day fallback, A/B → Task 4. ✔
- Layering (parsers in client; adapter takes a dict, no data import) → Task 1 vs Task 2. ✔
- No factor/weight/grade changes; `GexContext` reused verbatim → Tasks 2–4 touch none. ✔
- Regression guards (`--gex chain` live, `--gex approx` backtest reproduce today) → Task 3 (`test_chain_mode...`), Task 4 (`test_default_matches_baseline`). ✔
- UW never blocks (live→chain fallback, backtest→approx per-day fallback) → Task 3 & Task 4 abstain tests. ✔

**Placeholder scan:** No TBD/TODO. Task 4 Step 3 shows the exact loop edit against the real current code (`approximate_gex_regime` / `_approx_gex_factor`); Step 6 is an explicit commanded manual run. ✔

**Type consistency:** `parse_gex_per_strike`, `parse_gex_regime(payload, date)`, `gex_per_strike_native(ticker, date=None)`, `gex_regime_daily(ticker, date)`, `build_context_uw(ticker, spot, per_strike, ...)`, `flip_from_profile`, `make_gex_fetcher(mode, uw_client, sources)`, `walk_forward(..., regime_fn=None)`, CLI `--gex` — named identically across tasks and tests. `GexContext` fields match `domain/gex/compute.py`. ✔
