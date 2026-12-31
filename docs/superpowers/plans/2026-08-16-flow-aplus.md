# Flow → A+ (Weekly Swing) + 90-Day A/B Backtest — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a direction-aware UnusualWhales net-premium flow feature to the A+ Technical category and validate it with a 90-day A/B backtest.

**Architecture:** A pure flow-scoring function (`domain/aplus/flow.py`) turns a trailing series of daily net-premium values into a `[0,10]` direction-aware score. The UnusualWhales client gains daily-aggregation + series methods (cached). The A+ feature layer wires the score into the Technical category as a 6th feature (no weight/threshold changes). The live watchlist and the 90-day backtest both attach the trailing flow series to each candidate; the backtest A/B-compares grades with vs without flow.

**Tech Stack:** Python 3, `requests`, `pytest`, `unittest.mock`, stdlib only for the pure scorer.

**Spec:** `docs/superpowers/specs/2026-08-16-flow-aplus-design.md`

## Global Constraints

- **No changes to A+ weights, grade thresholds, the expansion kill-switch, `types.py`, `grading.py`, or `structure.py`.** Flow is one new feature inside the existing Technical category only.
- **Flow abstains, never raises.** Missing/short/errored flow data → the scorer returns neutral `5.0`; grading proceeds unaffected; the abstention is logged.
- **`--flow off` / `--no-flow` must reproduce pre-slice behavior exactly** (regression guard).
- **Layering:** UW response parsing (`daily_net_prem`) lives in the client module (`data/sources/unusual_whales.py`); flow *scoring* (`score_flow_slope`) lives in the domain (`domain/aplus/flow.py`). The data layer must not import the domain layer.
- **Flow metric:** `daily_net_prem = Σ net_call_premium − Σ net_put_premium` over a day's per-minute ticks; trailing `window=6` sessions; self-normalized OLS slope; bounded ±1 acceleration tie-breaker; direction-aware (bullish setup → rising flow high; bearish flips).
- **Endpoint:** `GET /api/stock/{ticker}/net-prem-ticks?date=YYYY-MM-DD`, response `{"data": [ {"net_call_premium": "..", "net_put_premium": "..", "tape_time": ".."}, ... ]}`.
- **Client build for flow:** construct `UnusualWhalesClient(cache_ttl_seconds=30*86400)` so historical (immutable) days stay cached across a run.
- Run tests with `python3 -m pytest <path> -v` (this environment: `python3`, not `python`).

---

### Task 1: Pure flow scorer — `domain/aplus/flow.py`

**Files:**
- Create: `domain/aplus/flow.py`
- Test: `tests/domain/aplus/test_flow.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `def score_flow_slope(series: list[float | None] | None, setup_direction: str, window: int = 6) -> float` — pure; returns `[0,10]`. Neutral `5.0` when fewer than 3 usable values or when `mean(|series|) == 0`.

- [ ] **Step 1: Write the failing tests**

Create `tests/domain/aplus/test_flow.py`:

```python
import pytest
from domain.aplus.flow import score_flow_slope


def test_rising_flow_bullish_scores_high():
    s = score_flow_slope([1, 2, 3, 4, 5, 6], "bullish")
    assert s >= 9.0


def test_falling_flow_bullish_scores_low():
    s = score_flow_slope([6, 5, 4, 3, 2, 1], "bullish")
    assert s <= 1.0


def test_flat_flow_is_neutral():
    assert score_flow_slope([3, 3, 3, 3, 3, 3], "bullish") == pytest.approx(5.0, abs=0.5)


def test_bearish_flips_direction():
    # falling flow CONFIRMS a bearish setup -> high
    assert score_flow_slope([6, 5, 4, 3, 2, 1], "bearish") >= 9.0
    # rising flow CONFLICTS with a bearish setup -> low
    assert score_flow_slope([1, 2, 3, 4, 5, 6], "bearish") <= 1.0


def test_insufficient_data_is_neutral():
    assert score_flow_slope([5, 5], "bullish") == 5.0
    assert score_flow_slope([], "bullish") == 5.0
    assert score_flow_slope(None, "bullish") == 5.0


def test_all_zero_scale_is_neutral():
    assert score_flow_slope([0, 0, 0, 0, 0, 0], "bullish") == 5.0


def test_nones_are_dropped():
    # three usable values, rising -> above neutral
    assert score_flow_slope([None, None, None, 1, 2, 3], "bullish") > 5.0


def test_score_is_clamped():
    s = score_flow_slope([1, 10, 100, 1000, 10000, 100000], "bullish")
    assert 0.0 <= s <= 10.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/domain/aplus/test_flow.py -v`
Expected: FAIL — `ModuleNotFoundError: domain.aplus.flow`.

- [ ] **Step 3: Write the implementation**

Create `domain/aplus/flow.py`:

```python
from __future__ import annotations


def _ols_slope(ys: list[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / denom


def score_flow_slope(
    series: list[float | None] | None,
    setup_direction: str,
    window: int = 6,
) -> float:
    """Direction-aware flow score in [0, 10] from trailing daily net premium.

    Pure. Rising net premium confirms a bullish setup (high score); falling
    confirms a bearish setup. Neutral 5.0 when there is too little signal.
    """
    vals = [float(x) for x in (series or []) if x is not None]
    vals = vals[-window:]
    if len(vals) < 3:
        return 5.0
    scale = sum(abs(v) for v in vals) / len(vals)
    if scale == 0:
        return 5.0
    norm = [v / scale for v in vals]

    slope = _ols_slope(norm)
    aligned = slope if setup_direction == "bullish" else -slope
    score = 5.0 + max(-1.0, min(1.0, aligned)) * 5.0

    # bounded acceleration tie-breaker (+/-1) when a full window is present
    if len(norm) >= 6:
        first_a = _ols_slope(norm[:3])
        last_a = _ols_slope(norm[3:])
        if setup_direction != "bullish":
            first_a, last_a = -first_a, -last_a
        if last_a > first_a and last_a > 0:
            score += 1.0
        elif last_a < first_a and last_a < 0:
            score -= 1.0

    return max(0.0, min(10.0, score))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/domain/aplus/test_flow.py -v`
Expected: PASS (8 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/aplus/flow.py tests/domain/aplus/test_flow.py
git commit -m "feat(flow): pure direction-aware net-premium slope scorer"
```

---

### Task 2: Client daily-aggregation + series methods

**Files:**
- Modify: `data/sources/unusual_whales.py`
- Test: `tests/data/sources/test_unusual_whales.py`

**Interfaces:**
- Consumes: existing `UnusualWhalesClient` (`_get`, `_cache_key`, `_read_cache`, `_write_cache`), `parse_net_premium` (unchanged).
- Produces:
  - `def daily_net_prem(ticks: list[dict]) -> float` — module-level pure parser: `Σ net_call_premium − Σ net_put_premium`.
  - `UnusualWhalesClient._get_cached(self, path, params) -> dict` — extracted cache-read/`_get`/cache-write helper (existing `net_premium` refactored to call it; behavior identical).
  - `UnusualWhalesClient.net_premium_daily(self, ticker: str, date: str) -> float`
  - `UnusualWhalesClient.net_premium_series(self, ticker: str, dates: list[str]) -> list[float]`

- [ ] **Step 1: Write the failing tests**

Append to `tests/data/sources/test_unusual_whales.py` (reuses the existing `_FakeResponse`, `_FakeSession`, `_client` helpers):

```python
from data.sources.unusual_whales import daily_net_prem


def test_daily_net_prem_sums_signed_premiums():
    ticks = [
        {"net_call_premium": "500000", "net_put_premium": "200000"},
        {"net_call_premium": "100000", "net_put_premium": "-50000"},
    ]
    # calls 600000 - puts 150000 = 450000
    assert daily_net_prem(ticks) == pytest.approx(450000.0)


def test_daily_net_prem_empty_is_zero():
    assert daily_net_prem([]) == 0.0


def _ticks_payload(call, put):
    return {"data": [{"net_call_premium": str(call), "net_put_premium": str(put),
                      "tape_time": "t"}]}


def test_net_premium_daily_aggregates(tmp_path):
    session = _FakeSession([_FakeResponse(200, _ticks_payload(300, 100))])
    client = _client(session, cache_dir=tmp_path)
    assert client.net_premium_daily("SPY", "2026-08-14") == pytest.approx(200.0)
    assert session.calls[0]["url"].endswith("/api/stock/SPY/net-prem-ticks")
    assert session.calls[0]["params"] == {"date": "2026-08-14"}


def test_net_premium_daily_is_cached(tmp_path):
    session = _FakeSession([_FakeResponse(200, _ticks_payload(300, 100))])
    client = _client(session, cache_dir=tmp_path)
    client.net_premium_daily("SPY", "2026-08-14")
    client.net_premium_daily("SPY", "2026-08-14")
    assert len(session.calls) == 1  # second call served from cache


def test_net_premium_series_one_call_per_date(tmp_path):
    session = _FakeSession([
        _FakeResponse(200, _ticks_payload(300, 100)),
        _FakeResponse(200, _ticks_payload(500, 100)),
    ])
    client = _client(session, cache_dir=tmp_path)
    out = client.net_premium_series("SPY", ["2026-08-13", "2026-08-14"])
    assert out == [pytest.approx(200.0), pytest.approx(400.0)]
    assert len(session.calls) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/data/sources/test_unusual_whales.py -k "daily or series" -v`
Expected: FAIL — `ImportError` for `daily_net_prem` / `AttributeError` for `net_premium_daily`.

- [ ] **Step 3: Add `daily_net_prem` and refactor caching**

In `data/sources/unusual_whales.py`, add the module-level parser near `parse_net_premium`:

```python
def daily_net_prem(ticks: list[dict]) -> float:
    """Σ net_call_premium − Σ net_put_premium over a day's per-minute ticks. Pure."""
    call = sum(float(t.get("net_call_premium", 0) or 0) for t in ticks)
    put = sum(float(t.get("net_put_premium", 0) or 0) for t in ticks)
    return call - put
```

Extract the cache dance into a helper on `UnusualWhalesClient` and route `net_premium` through it. Replace the body of `net_premium` that does read-cache/`_get`/write-cache with a call to `_get_cached`:

```python
    def _get_cached(self, path: str, params: dict) -> dict:
        key = self._cache_key(path, params)
        payload = self._read_cache(key)
        if payload is None:
            payload = self._get(path, params)
            self._write_cache(key, payload)
        return payload
```

`net_premium` becomes:

```python
    def net_premium(self, ticker: str, date: str | None = None) -> NetPremiumSnapshot:
        path = f"/api/stock/{ticker}/net-prem-ticks"
        params: dict = {} if date is None else {"date": date}
        payload = self._get_cached(path, params)
        return parse_net_premium(payload, ticker)
```

- [ ] **Step 4: Add the daily + series methods**

Add to `UnusualWhalesClient`:

```python
    def net_premium_daily(self, ticker: str, date: str) -> float:
        path = f"/api/stock/{ticker}/net-prem-ticks"
        payload = self._get_cached(path, {"date": date})
        return daily_net_prem(payload.get("data", []))

    def net_premium_series(self, ticker: str, dates: list[str]) -> list[float]:
        return [self.net_premium_daily(ticker, d) for d in dates]
```

- [ ] **Step 5: Run the full client test file**

Run: `python3 -m pytest tests/data/sources/test_unusual_whales.py -v`
Expected: PASS — all prior tests (incl. the refactored `net_premium` cache-hit test) plus the 5 new ones.

- [ ] **Step 6: Commit**

```bash
git add data/sources/unusual_whales.py tests/data/sources/test_unusual_whales.py
git commit -m "feat(unusualwhales): daily net-premium aggregation + trailing series (cached)"
```

---

### Task 3: A+ Technical feature wiring

**Files:**
- Modify: `domain/aplus/features.py`
- Modify: `domain/aplus/scoring.py`
- Test: `tests/domain/aplus/test_flow_feature.py`

**Interfaces:**
- Consumes: `score_flow_slope` (Task 1); existing `extract_features(candidate, market_context, days_to_earnings=None)`, `score_categories`, `assign_grade`.
- Produces: `extract_features` sets `values['tech_flow_slope']` from `candidate.get('flow_net_prem_series')` and `candidate.get('setup_direction', 'bullish')`; `scoring._CATEGORY_FEATURES['technical']` includes `'tech_flow_slope'` (Technical now averages 6 features).

- [ ] **Step 1: Write the failing tests**

Create `tests/domain/aplus/test_flow_feature.py`:

```python
import pytest

from domain.aplus.features import extract_features
from domain.aplus.scoring import score_categories, _CATEGORY_FEATURES
from domain.aplus.market_context import MarketContext


def _mc():
    return MarketContext(
        spx_trend_score=7.0, sector_rotation_rank={"XLK": 1},
        dxy_trend_score=5.0, yield_10y_score=5.0, vvix_score=7.0,
        days_to_macro_event=10,
    )


def _cand(direction, series):
    return {
        "contract": {"ticker": "AAPL", "spot_price": 200.0, "bid": 0.99, "ask": 1.01,
                     "implied_volatility": 0.25, "volume": 1000, "open_interest": 2000},
        "strategy": "long_call" if direction == "bullish" else "long_put",
        "setup_name": "compression_breakout", "setup_direction": direction,
        "setup_strength": 0.9, "weekly_ribbon_agreement": True,
        "pct_change_1w": 0.02, "pct_change_4w": 0.05,
        "vix_regime": "neutral", "vix_pct_vs_7d": 0.0,
        "flow_net_prem_series": series,
    }


def test_flow_feature_is_in_technical_category():
    assert "tech_flow_slope" in _CATEGORY_FEATURES["technical"]


def test_aligned_flow_scores_higher_than_conflicting():
    up = [1, 2, 3, 4, 5, 6]
    down = [6, 5, 4, 3, 2, 1]
    fs_aligned = extract_features(_cand("bullish", up), _mc())
    fs_conflict = extract_features(_cand("bullish", down), _mc())
    assert fs_aligned.values["tech_flow_slope"] > fs_conflict.values["tech_flow_slope"]
    cs_aligned = score_categories(fs_aligned)
    cs_conflict = score_categories(fs_conflict)
    assert cs_aligned.technical > cs_conflict.technical


def test_conflicting_flow_can_pull_technical_below_floor():
    fs = extract_features(_cand("bullish", [6, 5, 4, 3, 2, 1]), _mc())
    # strong conflict (0) averaged into an otherwise strong technical set drags it down
    assert score_categories(fs).technical < 8.0


def test_missing_flow_series_is_neutral_and_nonbreaking():
    cand = _cand("bullish", None)
    del cand["flow_net_prem_series"]
    fs = extract_features(cand, _mc())
    assert fs.values["tech_flow_slope"] == 5.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/domain/aplus/test_flow_feature.py -v`
Expected: FAIL — `tech_flow_slope` not in `_CATEGORY_FEATURES` / not set by `extract_features`.

- [ ] **Step 3: Wire the feature**

In `domain/aplus/scoring.py`, append to the `technical` list in `_CATEGORY_FEATURES`:

```python
        'tech_volume_zscore',
        'tech_flow_slope',      # NEW: UW net-premium slope (direction-aware)
```

In `domain/aplus/features.py`, add the import at the top:

```python
from domain.aplus.flow import score_flow_slope
```

In `extract_features`, where `setup_dir` is already read, set the feature (missing series → `score_flow_slope(None, ...)` returns 5.0):

```python
    values['tech_flow_slope'] = score_flow_slope(
        candidate.get('flow_net_prem_series'),
        candidate.get('setup_direction', 'bullish'),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/domain/aplus/test_flow_feature.py tests/domain/aplus/ -v`
Expected: PASS — new tests plus the existing A+ domain tests (the added feature defaults to 5.0 for candidates without a series, so existing fixtures are unaffected).

- [ ] **Step 5: Commit**

```bash
git add domain/aplus/features.py domain/aplus/scoring.py tests/domain/aplus/test_flow_feature.py
git commit -m "feat(aplus): flow slope as 6th Technical feature (direction-aware, neutral-on-missing)"
```

---

### Task 4: Live watchlist wiring + CLI flag

**Files:**
- Modify: `scripts/aplus_watchlist.py`
- Modify: `main.py`
- Test: `tests/scripts/test_aplus_watchlist_flow.py`

**Interfaces:**
- Consumes: `UnusualWhalesClient.net_premium_series` (Task 2); existing `render_watchlist(scan_path, out_dir, account_size=..., today=...)`.
- Produces: `render_watchlist(..., flow_enabled: bool = True, flow_client=None)` — when enabled, attaches `cand['flow_net_prem_series']` (trailing 6 sessions ending the day before `today`) before `extract_features`; `main.py` and `scripts/aplus_watchlist.py:main` gain `--flow/--no-flow` (default on). `flow_client` is injectable for tests.

- [ ] **Step 1: Write the failing test**

Create `tests/scripts/test_aplus_watchlist_flow.py`:

```python
import json
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

from scripts.aplus_watchlist import render_watchlist


def _write_scan(tmp_path):
    scan = {"candidates": [{
        "contract": {"ticker": "AAPL", "spot_price": 200.0, "bid": 0.99, "ask": 1.01,
                     "implied_volatility": 0.25, "volume": 1000, "open_interest": 2000},
        "strategy": "long_call", "setup_name": "compression_breakout",
        "setup_direction": "bullish", "setup_strength": 0.9,
        "weekly_ribbon_agreement": True, "pct_change_1w": 0.02, "pct_change_4w": 0.05,
        "vix_regime": "neutral", "vix_pct_vs_7d": 0.0,
    }]}
    p = tmp_path / "scan.json"
    p.write_text(json.dumps(scan))
    return p


def test_flow_enabled_attaches_series(tmp_path, monkeypatch):
    # avoid the earnings network call
    monkeypatch.setattr("scripts.aplus_watchlist._fetch_days_to_earnings", lambda t: 10)
    client = MagicMock()
    client.net_premium_series.return_value = [1, 2, 3, 4, 5, 6]
    captured = {}
    import scripts.aplus_watchlist as mod
    orig = mod.extract_features
    monkeypatch.setattr(mod, "extract_features",
                        lambda cand, mc, days_to_earnings=None: captured.setdefault("cand", cand) or orig(cand, mc, days_to_earnings=days_to_earnings))

    render_watchlist(_write_scan(tmp_path), tmp_path, today=date(2026, 8, 14),
                     flow_enabled=True, flow_client=client)
    assert captured["cand"]["flow_net_prem_series"] == [1, 2, 3, 4, 5, 6]
    assert client.net_premium_series.called


def test_flow_client_error_abstains(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.aplus_watchlist._fetch_days_to_earnings", lambda t: 10)
    client = MagicMock()
    client.net_premium_series.side_effect = RuntimeError("boom")
    # must not raise, and must still produce output
    render_watchlist(_write_scan(tmp_path), tmp_path, today=date(2026, 8, 14),
                     flow_enabled=True, flow_client=client)
    assert (tmp_path / "latest.json").exists()


def test_flow_disabled_makes_no_client(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.aplus_watchlist._fetch_days_to_earnings", lambda t: 10)
    # flow_enabled False must not require or call a client
    render_watchlist(_write_scan(tmp_path), tmp_path, today=date(2026, 8, 14),
                     flow_enabled=False)
    assert (tmp_path / "latest.json").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/scripts/test_aplus_watchlist_flow.py -v`
Expected: FAIL — `render_watchlist` has no `flow_enabled`/`flow_client` params.

- [ ] **Step 3: Add the trailing-dates helper and wire the loop**

In `scripts/aplus_watchlist.py`, add imports and a small helper:

```python
from datetime import date, timedelta
import logging

logger = logging.getLogger(__name__)


def _trailing_sessions(today: date, n: int = 6) -> list[str]:
    """The n most recent weekdays strictly before `today`, oldest first (YYYY-MM-DD)."""
    out: list[str] = []
    d = today - timedelta(days=1)
    while len(out) < n:
        if d.weekday() < 5:  # Mon-Fri
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return list(reversed(out))
```

Change the signature and the per-candidate loop. Signature:

```python
def render_watchlist(
    scan_path: Path,
    out_dir: Path,
    account_size: float = 10000.0,
    today: Optional[date] = None,
    flow_enabled: bool = True,
    flow_client=None,
) -> list[GradedCandidate]:
```

Near the top of the body (after `today` is resolved), lazily build a client and the trailing dates:

```python
    if flow_enabled and flow_client is None:
        from data.sources.unusual_whales import UnusualWhalesClient
        try:
            flow_client = UnusualWhalesClient(cache_ttl_seconds=30 * 86400)
        except Exception as exc:      # missing key etc. — degrade gracefully
            logger.warning("flow disabled (client init failed): %s", exc)
            flow_enabled = False
    flow_dates = _trailing_sessions(today) if flow_enabled else []
```

Inside the loop, before `extract_features`, attach the series (errors abstain):

```python
        if flow_enabled:
            try:
                cand['flow_net_prem_series'] = flow_client.net_premium_series(ticker, flow_dates)
            except Exception as exc:
                logger.warning("flow abstain for %s: %s", ticker, exc)
```

- [ ] **Step 4: Add the CLI flags**

In `scripts/aplus_watchlist.py:main`, add the flag and pass it through:

```python
    p.add_argument('--flow', dest='flow', action='store_true', default=True,
                   help='attach UnusualWhales net-premium flow (default on)')
    p.add_argument('--no-flow', dest='flow', action='store_false',
                   help='disable flow enrichment')
```

and pass `flow_enabled=args.flow` into `render_watchlist(...)`.

In `main.py`, add the same flag to the `aplus_watchlist` subparser and thread it through `cmd_aplus_watchlist`:

```python
    a.add_argument('--flow', dest='flow', action='store_true', default=True)
    a.add_argument('--no-flow', dest='flow', action='store_false')
```

```python
    render_watchlist(scan_path, Path(args.out), account_size=args.account_size,
                     flow_enabled=args.flow)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/scripts/test_aplus_watchlist_flow.py -v`
Expected: PASS (3 tests).

- [ ] **Step 6: Commit**

```bash
git add scripts/aplus_watchlist.py main.py tests/scripts/test_aplus_watchlist_flow.py
git commit -m "feat(aplus): attach UW flow to live watchlist behind --flow/--no-flow"
```

---

### Task 5: 90-day A/B backtest + flow readout

**Files:**
- Modify: `scripts/aplus_backtest_90d.py`
- Test: `tests/scripts/test_aplus_backtest_flow.py`

**Interfaces:**
- Consumes: `UnusualWhalesClient.net_premium_series` (Task 2); existing `grade_row(row, helpers, liq_profile='neutral')`, the tertile/Wilson-CI helpers, and `_win_rate`.
- Produces:
  - `grade_row(..., flow_enabled: bool = False, flow_client=None, flow_dates_fn=None)` — when enabled, attaches `flow_net_prem_series` to the candidate before scoring (per-`(ticker, as_of)`; series = 6 sessions ending the day before `as_of`); when disabled, behaves exactly as today.
  - `--flow {on,off}` CLI flag (default `off` for reproducibility).
  - A flow readout: win rate of top-tertile vs bottom-tertile `cat_technical`-flow rows, and A+/A win-rate with `--flow on` vs `off`, using the existing helpers.

- [ ] **Step 1: Write the failing test**

Create `tests/scripts/test_aplus_backtest_flow.py`:

```python
from unittest.mock import MagicMock

import scripts.aplus_backtest_90d as bt


def _helpers():
    # minimal helpers; grade_row tolerates neutral macro when slices are short
    import pandas as pd
    empty = pd.DataFrame({"close": []})
    return {"spy": empty, "sector_dfs": {}, "vix_series": pd.Series(dtype=float)}


def _row(direction="bullish"):
    return {
        "as_of": "2026-08-14", "ticker": "AAPL", "setup_name": "compression_breakout",
        "direction": direction, "strength": 0.9, "spot_at_setup": 200.0,
        "vix_at_setup": 15.0, "vix_regime": "neutral",
        "weekly_ribbon_agreement": "True", "pct_change_1w": 0.02, "pct_change_4w": 0.05,
        "correct_1d": "True", "correct_5d": "True",
    }


def test_flow_off_matches_baseline():
    graded_off = bt.grade_row(_row(), _helpers(), flow_enabled=False)
    graded_default = bt.grade_row(_row(), _helpers())
    assert graded_off["composite_score"] == graded_default["composite_score"]


def test_flow_on_uses_client_series_and_shifts_technical():
    client = MagicMock()
    client.net_premium_series.return_value = [1, 2, 3, 4, 5, 6]   # rising, aligned bullish
    up = bt.grade_row(_row("bullish"), _helpers(), flow_enabled=True, flow_client=client)
    client.net_premium_series.return_value = [6, 5, 4, 3, 2, 1]   # falling, conflicting
    down = bt.grade_row(_row("bullish"), _helpers(), flow_enabled=True, flow_client=client)
    assert up["cat_technical"] > down["cat_technical"]
    assert client.net_premium_series.called


def test_flow_client_error_abstains_to_baseline():
    client = MagicMock()
    client.net_premium_series.side_effect = RuntimeError("boom")
    graded = bt.grade_row(_row(), _helpers(), flow_enabled=True, flow_client=client)
    baseline = bt.grade_row(_row(), _helpers(), flow_enabled=False)
    assert graded["cat_technical"] == baseline["cat_technical"]  # abstained to 5.0 neutral
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/scripts/test_aplus_backtest_flow.py -v`
Expected: FAIL — `grade_row` has no `flow_enabled` parameter.

- [ ] **Step 3: Thread flow into `grade_row`**

In `scripts/aplus_backtest_90d.py`, add a trailing-dates helper (weekdays before `as_of`):

```python
from datetime import date as _date, timedelta as _timedelta


def _trailing_sessions_before(as_of: str, n: int = 6) -> list[str]:
    d = _date.fromisoformat(as_of) - _timedelta(days=1)
    out: list[str] = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= _timedelta(days=1)
    return list(reversed(out))
```

Extend `grade_row`'s signature and, right before the candidate is scored, attach the series (errors abstain — do NOT set the key, so the feature defaults to 5.0):

```python
def grade_row(row, helpers, liq_profile="neutral",
              flow_enabled=False, flow_client=None):
    ...
    candidate = { ... }   # existing construction
    if flow_enabled and flow_client is not None:
        try:
            candidate['flow_net_prem_series'] = flow_client.net_premium_series(
                ticker, _trailing_sessions_before(row['as_of']))
        except Exception as exc:
            logging.getLogger(__name__).warning("flow abstain %s %s: %s",
                                                ticker, row.get('as_of'), exc)
    ...
```

(The rest of `grade_row` is unchanged: `extract_features` picks up the series via Task 3, or defaults to neutral when absent.)

- [ ] **Step 4: Run the grade_row tests**

Run: `python3 -m pytest tests/scripts/test_aplus_backtest_flow.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Add the `--flow` CLI flag, client, and flow readout**

In `main()` of `scripts/aplus_backtest_90d.py`:

```python
    parser.add_argument('--flow', choices=['on', 'off'], default='off',
                        help='attach UW net-premium flow to the Technical score')
```

Build a client once when `--flow on` and pass it into each `grade_row`:

```python
    flow_client = None
    if args.flow == 'on':
        from data.sources.unusual_whales import UnusualWhalesClient
        flow_client = UnusualWhalesClient(cache_ttl_seconds=30 * 86400)
    ...
    graded = [grade_row(r, helpers, liq_profile=args.liq,
                        flow_enabled=(args.flow == 'on'), flow_client=flow_client)
              for r in rows]
```

Add a flow readout after the existing category section (reuse `_win_rate`, the tertile split at 33rd/66th percentile of `cat_technical`, and `wilson_ci`), printing:
- 1d/5d win rate for top-tertile vs bottom-tertile `cat_technical` (a flow-sensitive proxy when `--flow on`), with Wilson CIs and the lift;
- a one-line note reminding that with `--flow off` this reduces to the pre-existing Technical tertile split.

Guard the readout so it prints for both modes but labels which mode produced it.

- [ ] **Step 6: Run the full suite (offline)**

Run: `python3 -m pytest tests/scripts/test_aplus_backtest_flow.py tests/domain/aplus/ tests/data/sources/test_unusual_whales.py -v`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add scripts/aplus_backtest_90d.py tests/scripts/test_aplus_backtest_flow.py
git commit -m "feat(aplus-backtest): --flow on|off A/B with flow tertile readout"
```

- [ ] **Step 8: Regenerate the sample and run the live A/B (network; manual)**

This step produces the actual result the slice exists for. It hits the network (scanner history + UW flow) and is run by a human, not asserted in CI:

```bash
# 1. Regenerate a 90-day setup sample anchored to today (lands in the UW window)
python3 -m scripts.scanner_90d_backtest --days 90 --universe MEGA --use-cache

# 2. A/B the grader over that fresh CSV (replace with the printed path)
python3 -m scripts.aplus_backtest_90d --csv output/backtest/scanner_90d_<ts>.csv --liq good --flow off
python3 -m scripts.aplus_backtest_90d --csv output/backtest/scanner_90d_<ts>.csv --liq good --flow on
```

Record in the run notes: A+/A 1d & 5d win rates for `off` vs `on`, and the flow top-vs-bottom tertile lift with its Wilson CI. Interpret against the honest caveat: ~90-day sample, underpowered — a directional read, not proof. Setups dated before ~2026-05-15 will have abstained (neutral) flow; note how many.

---

## Self-Review

**Spec coverage:**
- Flow metric (daily_net_prem + trailing-6 slope + ±1 accel + direction-aware) → Task 1 (`score_flow_slope`) + Task 2 (`daily_net_prem`). ✔
- Client daily-aggregation + series, long-TTL cache → Task 2. ✔
- Flow as 6th Technical feature, no weight/threshold changes → Task 3. ✔
- Missing/error → neutral 5.0, never raises → Tasks 3 (feature), 4 (watchlist), 5 (backtest) all abstain-tested. ✔
- Live watchlist wiring + `--flow/--no-flow` → Task 4. ✔
- Backtest A/B `--flow on|off`, reproduces baseline off, flow tertile readout, regenerated sample → Task 5. ✔
- Layering (parsing in client, scoring in domain; data layer doesn't import domain) → Task 1 vs Task 2 split; `features.py` (domain) imports `flow.py` (domain). ✔
- `--flow off`/`--no-flow` regression guard → Task 4 (`test_flow_disabled...`), Task 5 (`test_flow_off_matches_baseline`). ✔

**Placeholder scan:** No TBD/TODO. Task 5 Step 5's readout is described with the exact helpers to reuse and exact outputs to print (not "add a readout"); Step 8 is an explicit, commanded manual run, not a vague "validate". ✔

**Type consistency:** `score_flow_slope(series, setup_direction, window)`, `daily_net_prem(ticks)`, `net_premium_daily(ticker, date)`, `net_premium_series(ticker, dates)`, `_get_cached(path, params)`, candidate key `flow_net_prem_series`, feature key `tech_flow_slope`, `render_watchlist(..., flow_enabled, flow_client)`, `grade_row(..., flow_enabled, flow_client)`, CLI `--flow` — all named identically across tasks and tests. ✔
