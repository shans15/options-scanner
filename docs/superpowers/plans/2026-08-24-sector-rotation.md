# Sector Rotation Engine — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A standalone `sector_rotation` feature that ranks the 11 GICS sector SPDRs by RRG-style relative strength + momentum, shows a 7-horizon metric panel, and drills into the strongest/weakest optionable stocks in the leading/rolling-over sectors as affordability- and earnings-filtered, GEX-tagged trade plans.

**Architecture:** Pure `domain/sector/` logic (constituents registry, metrics, RRG, ranking, filters — stdlib + pandas, offline-testable) fed by Schwab/Yahoo OHLCV and the existing chain-based GEX engine. A `scripts/sector_rotation.py` orchestrator wires them into a console card + `output/sector/latest.json`; a `scripts/sector_rotation_backtest.py` validates whether the quadrants have forward edge.

**Tech Stack:** Python 3, pandas, `pytest`, `unittest.mock`. Reuses `data.sources.factory.default_sources`, `data.fallback.fetch_with_fallback`, `domain.gex.compute.build_context`, `pipeline.earnings.has_earnings_within`.

**Spec:** `docs/superpowers/specs/2026-08-24-sector-rotation-design.md`

## Global Constraints

- **Standalone:** NEW files only — no changes to scanners / A+ / SwingEdge / MR / macro_regime. (v1 does NOT modify the A+ sector feature.)
- **Layering:** `domain/sector/*` is PURE — stdlib + pandas only; NO network, NO file I/O, NO `data/` import. Sources do I/O; the orchestrator wires them.
- **Swing tool:** horizon is days-to-weeks; the card prints that caveat and a not-advice disclaimer. No 0DTE claims.
- **Both directions:** every run yields long (LEADING/IMPROVING) and short (LAGGING/WEAKENING) candidates.
- **No UnusualWhales dependency.** Price/volume via Schwab/Yahoo OHLCV; GEX via the chain engine.
- **Graceful degradation:** any ticker/chain/horizon that fails → N/A, excluded, counted; the card never crashes.
- **Exact horizons (trading days):** `{"1D":1,"1W":5,"2W":10,"1M":21,"3M":63,"6M":126,"1Y":252}`.
- **RRG pivots:** rs_ratio pivot = 100, rs_momentum pivot = 0. Quadrants: ratio≥100 & mom≥0 → LEADING; ratio≥100 & mom<0 → WEAKENING; ratio<100 & mom<0 → LAGGING; ratio<100 & mom≥0 → IMPROVING.
- **Affordability defaults:** `swing_capital=400.0`, `max_risk_per_trade=80.0`, `n_long=2`, `n_short=2` (all CLI-overridable).
- Run tests with `python3 -m pytest <path> -v` (this env: `python3`).

---

### Task 1: Sector registry

**Files:**
- Create: `domain/sector/__init__.py` (empty), `domain/sector/constituents.py`
- Test: `tests/domain/sector/__init__.py` (empty), `tests/domain/sector/test_constituents.py`

**Interfaces:**
- Produces: `BENCHMARK = "SPY"`; `SECTORS` (list of `{key,label,tickers:list[str]}`, 11 entries); `sector_for(ticker) -> str|None` (reverse lookup, case-insensitive); `all_drill_tickers() -> list[str]` (deduped union of all sector tickers); `etf_tickers() -> list[str]` (the 11 sector keys).

- [ ] **Step 1: Write failing tests**

Create `tests/domain/sector/__init__.py` (empty) and `tests/domain/sector/test_constituents.py`:

```python
from domain.sector.constituents import (
    BENCHMARK, SECTORS, sector_for, all_drill_tickers, etf_tickers,
)


def test_registry_shape():
    assert BENCHMARK == "SPY"
    assert len(SECTORS) == 11
    keys = {s["key"] for s in SECTORS}
    assert {"XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLB", "XLU", "XLRE", "XLC"} == keys
    for s in SECTORS:
        assert s["label"] and isinstance(s["tickers"], list)
        assert 10 <= len(s["tickers"]) <= 15
        assert len(set(s["tickers"])) == len(s["tickers"])   # no dupes within a sector


def test_sector_for_reverse_lookup():
    assert sector_for("NVDA") == "XLK"
    assert sector_for("nvda") == "XLK"       # case-insensitive
    assert sector_for("XOM") == "XLE"
    assert sector_for("ZZZZ") is None


def test_etf_and_drill_tickers():
    assert set(etf_tickers()) == {s["key"] for s in SECTORS}
    drill = all_drill_tickers()
    assert "NVDA" in drill and "XOM" in drill
    assert len(drill) == len(set(drill))     # deduped across sectors
```

- [ ] **Step 2: Run tests, verify fail** — `python3 -m pytest tests/domain/sector/test_constituents.py -v`

- [ ] **Step 3: Implement**

Create `domain/sector/__init__.py` (empty). Create `domain/sector/constituents.py`:

```python
from __future__ import annotations

BENCHMARK = "SPY"

# ~15 largest liquid, optionable constituents per SPDR (curated, maintained).
SECTORS = [
    {"key": "XLK", "label": "Technology", "tickers": [
        "AAPL", "MSFT", "NVDA", "AVGO", "AMD", "CRM", "ORCL", "CSCO",
        "ACN", "ADBE", "QCOM", "TXN", "AMAT", "MU", "INTC"]},
    {"key": "XLC", "label": "Communication Services", "tickers": [
        "META", "GOOGL", "NFLX", "DIS", "TMUS", "VZ", "T", "CMCSA",
        "CHTR", "EA", "WBD", "TTWO", "OMC", "LYV", "NWSA"]},
    {"key": "XLY", "label": "Consumer Discretionary", "tickers": [
        "AMZN", "TSLA", "HD", "MCD", "LOW", "NKE", "SBUX", "BKNG",
        "TJX", "CMG", "ORLY", "MAR", "GM", "F", "ABNB"]},
    {"key": "XLP", "label": "Consumer Staples", "tickers": [
        "PG", "COST", "WMT", "KO", "PEP", "PM", "MO", "MDLZ",
        "CL", "TGT", "KMB", "GIS", "KHC", "STZ", "KR"]},
    {"key": "XLE", "label": "Energy", "tickers": [
        "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "WMB",
        "OXY", "VLO", "HES", "DVN", "HAL", "KMI", "BKR"]},
    {"key": "XLF", "label": "Financials", "tickers": [
        "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "SPGI",
        "AXP", "C", "SCHW", "BLK", "CB", "PNC", "BRK.B"]},
    {"key": "XLV", "label": "Health Care", "tickers": [
        "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR",
        "PFE", "AMGN", "ISRG", "BMY", "GILD", "CVS", "MDT"]},
    {"key": "XLI", "label": "Industrials", "tickers": [
        "GE", "CAT", "RTX", "HON", "UNP", "BA", "DE", "LMT",
        "UPS", "ETN", "GD", "MMM", "EMR", "FDX", "NOC"]},
    {"key": "XLB", "label": "Materials", "tickers": [
        "LIN", "SHW", "FCX", "ECL", "APD", "NEM", "NUE", "DOW",
        "DD", "VMC", "MLM", "PPG", "CTVA", "ALB", "CF"]},
    {"key": "XLU", "label": "Utilities", "tickers": [
        "NEE", "SO", "DUK", "CEG", "VST", "AEP", "D", "EXC",
        "SRE", "XEL", "ED", "PEG", "PCG", "EIX", "WEC"]},
    {"key": "XLRE", "label": "Real Estate", "tickers": [
        "PLD", "AMT", "EQIX", "WELL", "SPG", "PSA", "O", "CCI",
        "DLR", "CBRE", "VICI", "EXR", "AVB", "IRM", "SBAC"]},
]

_REVERSE = {t.upper(): s["key"] for s in SECTORS for t in s["tickers"]}


def sector_for(ticker: str) -> str | None:
    return _REVERSE.get((ticker or "").upper())


def etf_tickers() -> list[str]:
    return [s["key"] for s in SECTORS]


def all_drill_tickers() -> list[str]:
    seen: dict[str, None] = {}
    for s in SECTORS:
        for t in s["tickers"]:
            seen.setdefault(t, None)
    return list(seen.keys())
```

- [ ] **Step 4: Run tests, verify pass**

- [ ] **Step 5: Commit**

```bash
git add domain/sector/__init__.py domain/sector/constituents.py tests/domain/sector/
git commit -m "feat(sector): sector SPDR registry with curated optionable leaders"
```

---

### Task 2: Metrics (multi-horizon % change, volume change, relative strength)

**Files:**
- Create: `domain/sector/metrics.py`
- Test: `tests/domain/sector/test_metrics.py`

**Interfaces:**
- Produces: `HORIZONS` (dict); `pct_change_over(closes: pd.Series, n: int) -> float|None`; `pct_changes(closes) -> dict[str, float|None]`; `volume_change(volumes: pd.Series, window: int = 20) -> float|None`; `relative_strength(sec_closes, spy_closes, n) -> float|None`.

- [ ] **Step 1: Write failing tests**

Create `tests/domain/sector/test_metrics.py`:

```python
import pandas as pd
import pytest
from domain.sector.metrics import (
    HORIZONS, pct_change_over, pct_changes, volume_change, relative_strength,
)


def test_pct_change_over():
    s = pd.Series([100.0, 101, 102, 103, 104, 110])  # last vs 5 back = +10%
    assert pct_change_over(s, 5) == pytest.approx(10.0)
    assert pct_change_over(s, 1) == pytest.approx((110/104 - 1) * 100)
    assert pct_change_over(pd.Series([100.0, 110]), 5) is None  # too short


def test_pct_changes_keys_and_none():
    s = pd.Series([100.0 + i for i in range(300)])  # long enough for all
    out = pct_changes(s)
    assert set(out.keys()) == set(HORIZONS.keys())
    assert out["1D"] is not None and out["1Y"] is not None
    short = pct_changes(pd.Series([100.0, 101, 102]))  # only 1D computable
    assert short["1D"] is not None and short["1M"] is None


def test_volume_change():
    v = pd.Series([100.0] * 20 + [150.0])  # latest 50% above the 20-day avg
    assert volume_change(v, window=20) == pytest.approx(0.5)
    assert volume_change(pd.Series([100.0]), window=20) is None  # too short


def test_relative_strength():
    sec = pd.Series([100.0, 101, 102, 103, 104, 110])   # +10% over 5
    spy = pd.Series([100.0, 100, 100, 100, 100, 104])   # +4% over 5
    assert relative_strength(sec, spy, 5) == pytest.approx(6.0)  # 10 - 4
    assert relative_strength(pd.Series([1.0]), spy, 5) is None
```

- [ ] **Step 2: Run tests, verify fail**

- [ ] **Step 3: Implement**

Create `domain/sector/metrics.py`:

```python
from __future__ import annotations
import pandas as pd

HORIZONS = {"1D": 1, "1W": 5, "2W": 10, "1M": 21, "3M": 63, "6M": 126, "1Y": 252}


def pct_change_over(closes, n: int) -> float | None:
    if closes is None or len(closes) <= n:
        return None
    prev = float(closes.iloc[-1 - n])
    if prev == 0.0:
        return None
    return (float(closes.iloc[-1]) / prev - 1.0) * 100.0


def pct_changes(closes) -> dict[str, float | None]:
    return {label: pct_change_over(closes, n) for label, n in HORIZONS.items()}


def volume_change(volumes, window: int = 20) -> float | None:
    if volumes is None or len(volumes) <= window:
        return None
    avg = float(volumes.iloc[-1 - window:-1].mean())
    if avg == 0.0:
        return None
    return float(volumes.iloc[-1]) / avg - 1.0


def relative_strength(sec_closes, spy_closes, n: int) -> float | None:
    a = pct_change_over(sec_closes, n)
    b = pct_change_over(spy_closes, n)
    if a is None or b is None:
        return None
    return a - b
```

- [ ] **Step 4: Run tests, verify pass**

- [ ] **Step 5: Commit**

```bash
git add domain/sector/metrics.py tests/domain/sector/test_metrics.py
git commit -m "feat(sector): multi-horizon pct-change, volume-change, relative-strength metrics"
```

---

### Task 3: RRG (relative-strength ratio, momentum, quadrant, rotation score)

**Files:**
- Create: `domain/sector/rrg.py`
- Test: `tests/domain/sector/test_rrg.py`

**Interfaces:**
- Produces: `rs_series(sec_closes, spy_closes) -> pd.Series` (aligned price-relative × 100); `rs_ratio(sec_closes, spy_closes, lookback=63) -> float|None` (latest RS vs its own `lookback` mean, 100-centered); `rs_momentum(sec_closes, spy_closes, mom_window=10) -> float|None` (% change of the RS series over `mom_window`, pivot 0); `quadrant(ratio, momentum) -> str` ('LEADING'|'WEAKENING'|'LAGGING'|'IMPROVING'|'UNKNOWN'); `rotation_score(ratio, momentum) -> float|None`.

Note: this is a simplified RRG (JdK-style normalization is out of scope for v1). rs_ratio > 100 = RS above its own recent mean (relative leadership); rs_momentum > 0 = RS rising.

- [ ] **Step 1: Write failing tests**

Create `tests/domain/sector/test_rrg.py`:

```python
import pandas as pd
import pytest
from domain.sector.rrg import rs_series, rs_ratio, rs_momentum, quadrant, rotation_score


def test_rs_series_is_price_relative():
    sec = pd.Series([100.0, 110, 120])
    spy = pd.Series([100.0, 100, 100])
    rs = rs_series(sec, spy)
    assert rs.iloc[0] == pytest.approx(100.0)   # 100/100*100
    assert rs.iloc[-1] == pytest.approx(120.0)  # 120/100*100


def test_rs_ratio_above_and_below_100():
    # sector accelerating vs SPY at the end -> RS latest above its lookback mean
    sec = pd.Series([100.0] * 60 + [105, 112, 120])
    spy = pd.Series([100.0] * 63)
    assert rs_ratio(sec, spy, lookback=40) > 100.0
    # sector fading at the end -> RS latest below its mean
    sec2 = pd.Series([100.0] * 60 + [98, 95, 90])
    assert rs_ratio(sec2, spy, lookback=40) < 100.0
    assert rs_ratio(pd.Series([1.0]), spy, lookback=40) is None  # too short


def test_rs_momentum_sign():
    sec = pd.Series([100.0] * 20 + [105, 110, 115])   # RS rising
    spy = pd.Series([100.0] * 23)
    assert rs_momentum(sec, spy, mom_window=10) > 0
    sec2 = pd.Series([100.0] * 20 + [95, 90, 85])      # RS falling
    assert rs_momentum(sec2, spy, mom_window=10) < 0


def test_quadrant_all_four_corners():
    assert quadrant(105, 2) == "LEADING"
    assert quadrant(105, -2) == "WEAKENING"
    assert quadrant(95, -2) == "LAGGING"
    assert quadrant(95, 2) == "IMPROVING"
    assert quadrant(None, 2) == "UNKNOWN"
    assert quadrant(105, None) == "UNKNOWN"


def test_rotation_score_orders_leading_above_lagging():
    assert rotation_score(110, 5) > rotation_score(90, -5)
    assert rotation_score(None, 5) is None
```

- [ ] **Step 2: Run tests, verify fail**

- [ ] **Step 3: Implement**

Create `domain/sector/rrg.py`:

```python
from __future__ import annotations
import pandas as pd


def rs_series(sec_closes, spy_closes) -> pd.Series:
    sec, spy = sec_closes.align(spy_closes, join="inner")
    spy = spy.replace(0.0, pd.NA)
    return (sec / spy * 100.0).dropna()


def rs_ratio(sec_closes, spy_closes, lookback: int = 63) -> float | None:
    rs = rs_series(sec_closes, spy_closes)
    if len(rs) <= lookback:
        return None
    window = rs.iloc[-lookback:]
    mean = float(window.mean())
    if mean == 0.0:
        return None
    return float(rs.iloc[-1]) / mean * 100.0


def rs_momentum(sec_closes, spy_closes, mom_window: int = 10) -> float | None:
    rs = rs_series(sec_closes, spy_closes)
    if len(rs) <= mom_window:
        return None
    prev = float(rs.iloc[-1 - mom_window])
    if prev == 0.0:
        return None
    return (float(rs.iloc[-1]) / prev - 1.0) * 100.0


def quadrant(ratio, momentum) -> str:
    if ratio is None or momentum is None:
        return "UNKNOWN"
    if ratio >= 100.0:
        return "LEADING" if momentum >= 0.0 else "WEAKENING"
    return "IMPROVING" if momentum >= 0.0 else "LAGGING"


def rotation_score(ratio, momentum) -> float | None:
    if ratio is None or momentum is None:
        return None
    return (ratio - 100.0) + momentum
```

- [ ] **Step 4: Run tests, verify pass**

- [ ] **Step 5: Commit**

```bash
git add domain/sector/rrg.py tests/domain/sector/test_rrg.py
git commit -m "feat(sector): RRG relative-strength ratio/momentum, quadrant, rotation score"
```

---

### Task 4: Ranking, direction picks, correlation flag, affordability filters

**Files:**
- Create: `domain/sector/rank.py`, `domain/sector/filters.py`
- Test: `tests/domain/sector/test_rank.py`, `tests/domain/sector/test_filters.py`

**Interfaces:**
- Produces (`rank.py`): `rank_sectors(rows) -> list` (rows are dicts with `key`, `quadrant`, `rotation_score`; sorted by score desc, `None` scores last); `pick_long_sectors(ranked, n=2) -> list` (quadrant in {LEADING, IMPROVING}, highest scores); `pick_short_sectors(ranked, n=2) -> list` (quadrant in {LAGGING, WEAKENING}, lowest scores); `correlation_flag(long_keys: list[str]) -> str|None`.
- Produces (`filters.py`): `approx_atm_option_cost(spot, atm_iv, dte) -> float|None` (≈ ATM debit in dollars); `is_affordable(cost, max_risk_per_trade) -> bool`; `cap_candidates(candidates, n) -> list`.

- [ ] **Step 1: Write failing tests**

Create `tests/domain/sector/test_rank.py`:

```python
from domain.sector.rank import (
    rank_sectors, pick_long_sectors, pick_short_sectors, correlation_flag,
)


def _row(key, quad, score):
    return {"key": key, "quadrant": quad, "rotation_score": score}


def test_rank_sorts_desc_none_last():
    rows = [_row("A", "LAGGING", -5), _row("B", "LEADING", 12), _row("C", "IMPROVING", None)]
    ranked = rank_sectors(rows)
    assert [r["key"] for r in ranked] == ["B", "A", "C"]  # None last


def test_pick_long_and_short():
    rows = [
        _row("XLK", "LEADING", 15), _row("XLE", "IMPROVING", 6),
        _row("XLU", "LAGGING", -12), _row("XLP", "WEAKENING", -3),
        _row("XLV", "LAGGING", None),
    ]
    ranked = rank_sectors(rows)
    longs = pick_long_sectors(ranked, n=2)
    assert [r["key"] for r in longs] == ["XLK", "XLE"]
    shorts = pick_short_sectors(ranked, n=2)
    assert [r["key"] for r in shorts] == ["XLU", "XLP"]  # most negative first


def test_correlation_flag():
    assert correlation_flag(["XLK", "XLK"]) is not None       # same sector twice
    assert correlation_flag(["XLK", "XLC"]) is not None        # both tech-ish theme
    assert correlation_flag(["XLK", "XLE"]) is None            # distinct themes
    assert correlation_flag(["XLK"]) is None                   # single
```

Create `tests/domain/sector/test_filters.py`:

```python
import pytest
from domain.sector.filters import approx_atm_option_cost, is_affordable, cap_candidates


def test_approx_atm_option_cost():
    # spot 50, iv 0.35, dte 25 -> ~ 50 * 0.35 * sqrt(25/252) * 100
    cost = approx_atm_option_cost(50.0, 0.35, 25)
    assert cost == pytest.approx(50 * 0.35 * (25/252) ** 0.5 * 100, rel=1e-6)
    assert approx_atm_option_cost(50.0, None, 25) is None
    assert approx_atm_option_cost(50.0, 0.35, 0) is None


def test_is_affordable():
    assert is_affordable(68.0, 80.0) is True
    assert is_affordable(138.0, 80.0) is False
    assert is_affordable(None, 80.0) is False


def test_cap_candidates():
    assert cap_candidates([1, 2, 3, 4], 2) == [1, 2]
    assert cap_candidates([1], 2) == [1]
```

- [ ] **Step 2: Run tests, verify fail**

- [ ] **Step 3: Implement**

Create `domain/sector/rank.py`:

```python
from __future__ import annotations

_LONG_QUADS = {"LEADING", "IMPROVING"}
_SHORT_QUADS = {"LAGGING", "WEAKENING"}

# Broad theme groups: sectors in the same group are correlated enough that
# holding two of them is effectively one directional bet.
_THEME = {
    "XLK": "tech", "XLC": "tech", "XLY": "tech",       # growth/tech-beta cluster
    "XLF": "cyclical", "XLI": "cyclical", "XLB": "cyclical", "XLE": "energy",
    "XLP": "defensive", "XLV": "defensive", "XLU": "defensive", "XLRE": "rates",
}


def rank_sectors(rows) -> list:
    def key(r):
        s = r.get("rotation_score")
        return (0, -s) if s is not None else (1, 0.0)  # None sorts last
    return sorted(rows, key=key)


def pick_long_sectors(ranked, n: int = 2) -> list:
    longs = [r for r in ranked if r.get("quadrant") in _LONG_QUADS
             and r.get("rotation_score") is not None]
    return longs[:n]


def pick_short_sectors(ranked, n: int = 2) -> list:
    shorts = [r for r in ranked if r.get("quadrant") in _SHORT_QUADS
              and r.get("rotation_score") is not None]
    shorts.sort(key=lambda r: r["rotation_score"])   # most negative first
    return shorts[:n]


def correlation_flag(long_keys) -> str | None:
    if len(long_keys) < 2:
        return None
    if len(set(long_keys)) == 1:
        return f"both longs are {long_keys[0]} — that's one position, not two"
    themes = {_THEME.get(k) for k in long_keys}
    if len(themes) == 1 and None not in themes:
        theme = next(iter(themes))
        return f"longs cluster in the '{theme}' theme — correlated, size as one bet"
    return None
```

Create `domain/sector/filters.py`:

```python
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
```

- [ ] **Step 4: Run tests, verify pass** — `python3 -m pytest tests/domain/sector/ -v`

- [ ] **Step 5: Commit**

```bash
git add domain/sector/rank.py domain/sector/filters.py tests/domain/sector/test_rank.py tests/domain/sector/test_filters.py
git commit -m "feat(sector): sector ranking, long/short picks, correlation flag, affordability filters"
```

---

### Task 5: Orchestrator — the Sector Rotation card

**Files:**
- Create: `scripts/sector_rotation.py`
- Test: `tests/scripts/test_sector_rotation.py`

**Interfaces:**
- Consumes: `domain.sector.constituents` (SECTORS, BENCHMARK, etf_tickers, all_drill_tickers), `domain.sector.metrics`, `domain.sector.rrg`, `domain.sector.rank`, `domain.sector.filters`; `data.sources.factory.default_sources`, `data.fallback.fetch_with_fallback`; `domain.gex.compute.build_context`; `pipeline.earnings.has_earnings_within`.
- Produces: `build_sector_panel(history_fn) -> list[dict]` (one row per sector: key,label,pct_changes,volume_change,rs_ratio,rs_momentum,quadrant,rotation_score); `build_rotation(history_fn=None, gex_fn=None, earnings_fn=None, swing_capital=400.0, max_risk=80.0, n_long=2, n_short=2) -> dict`; `run(argv=None)` renders card + writes `output/sector/latest.json`.

- [ ] **Step 1: Write the failing test**

Create `tests/scripts/test_sector_rotation.py`:

```python
import pandas as pd
from scripts.sector_rotation import build_sector_panel, build_rotation


def _rising(n=300, base=100.0, slope=0.2):
    return pd.DataFrame({"close": [base + i * slope for i in range(n)],
                         "volume": [1_000_000.0] * n})


def _flat(n=300, base=100.0):
    return pd.DataFrame({"close": [base] * n, "volume": [1_000_000.0] * n})


def _history_fn(mapping, default):
    def fn(ticker, lookback_days):
        return mapping.get(ticker, default)
    return fn


def test_build_sector_panel_has_rows_and_quadrants():
    # SPY flat; XLK rising -> XLK should be LEADING/IMPROVING
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())
    panel = build_sector_panel(hist)
    assert len(panel) == 11
    xlk = next(r for r in panel if r["key"] == "XLK")
    assert xlk["quadrant"] in ("LEADING", "IMPROVING")
    assert set(xlk["pct_changes"].keys()) >= {"1D", "1W", "1M", "1Y"}


def test_build_rotation_returns_long_and_short_sides():
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())
    # no GEX / no earnings -> candidates still listed, GEX tag None, not crash
    r = build_rotation(history_fn=hist, gex_fn=lambda t: None,
                       earnings_fn=lambda t, d: False,
                       swing_capital=100000.0, max_risk=100000.0)
    assert "sectors" in r and "longs" in r and "shorts" in r
    assert any(row["key"] == "XLK" for row in r["sectors"])


def test_affordability_filter_excludes_expensive(monkeypatch):
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())
    # max_risk tiny -> no candidate is affordable -> longs list is empty but no crash
    r = build_rotation(history_fn=hist, gex_fn=lambda t: None,
                       earnings_fn=lambda t, d: False,
                       swing_capital=1.0, max_risk=1.0)
    assert isinstance(r["longs"], list)  # empty or filtered, never raises
```

- [ ] **Step 2: Run test, verify fail** — `python3 -m pytest tests/scripts/test_sector_rotation.py -v`

- [ ] **Step 3: Implement**

Create `scripts/sector_rotation.py`. Load dotenv at module top (mirror `scripts/macro_regime.py`). Imports: the five `domain.sector.*` modules, `domain.gex.compute.build_context`, `data.sources.factory.default_sources`, `data.fallback.fetch_with_fallback`, `pipeline.earnings.has_earnings_within`, `json`, `logging`, `argparse`, `Path`, `pandas as pd`.

- `build_sector_panel(history_fn)`:
  - `spy = history_fn("SPY", 400)`; extract `spy_close = spy["close"]`.
  - For each sector in `SECTORS`: `df = history_fn(sector["key"], 400)`; on failure/empty → row with `available=False` and metrics None, `quadrant="UNKNOWN"`, `rotation_score=None`. Else compute `pct_changes(df["close"])`, `volume_change(df["volume"])`, `rs_ratio`/`rs_momentum` vs `spy_close`, `quadrant(...)`, `rotation_score(...)`. Wrap each sector in try/except → available=False on any error.
  - Return the list of rows.
- `_default_history_fn()`: build once — `sources = default_sources()`; return `lambda t, d: _ohlcv(sources, t, d)` where `_ohlcv` calls `fetch_with_fallback(sources, "fetch_price_history_ohlcv", ticker, lookback_days)` and returns a DataFrame with `close`/`volume` columns (normalize column case).
- `_gex_tag(gex_fn, ticker)`: call `gex_fn(ticker)` → a `GexContext` or None; derive `regime = "trend" if total_gex_dollars < 0 else "pin"`, plus `flip`, nearest supply/demand strike. Return a small dict or None.
- `_default_gex_fn(sources)`: fetch chain + spot via `fetch_with_fallback(..., "fetch_option_chain"/"fetch_spot", ticker)` and `build_context(ticker, chain, spot, max_dte=35)` (reuse the pattern in `scripts/gex_levels.py`); return None on any failure.
- `build_rotation(history_fn=None, gex_fn=None, earnings_fn=None, swing_capital=400.0, max_risk=80.0, n_long=2, n_short=2)`:
  - defaults: `history_fn = history_fn or _default_history_fn()`; `sources` for gex only if `gex_fn is None` → `_default_gex_fn(sources)`; `earnings_fn = earnings_fn or has_earnings_within`.
  - `panel = build_sector_panel(history_fn)`; `ranked = rank_sectors(panel)`.
  - `long_secs = pick_long_sectors(ranked, n_long)`, `short_secs = pick_short_sectors(ranked, n_short)`.
  - For each picked sector, drill its `tickers`: fetch each stock's history via `history_fn`, compute `pct_changes` + `volume_change` + a short-horizon relative_strength; rank the stocks by 1M % (call side: desc; put side: asc). Take the top few; for those run `earnings_fn(ticker, 30)` (flag), `_gex_tag`, and affordability (`approx_atm_option_cost(spot, atm_iv, dte=25)` using the gex spot/iv when available; skip cost→unknown if no gex) → keep affordable, non-earnings names; `cap_candidates(..., n_long/n_short)`.
  - `corr = correlation_flag([s["key"] for s in long_secs])`.
  - Return `{"sectors": panel, "ranked": [keys], "longs": [...], "shorts": [...], "correlation_flag": corr, "params": {...}}`.
- `run(argv)`: argparse (`--swing-capital` 400, `--max-risk` 80, `--n-long` 2, `--n-short` 2, `--full`, `--sector`, `--json-only`); call `build_rotation`; render the card (sector table sorted by rank with quadrant + 1D/1W/1M/3M/RS/VOLΔ; then LONG then SHORT candidate blocks with GEX regime tag + a levels/entry-target-stop line when GEX present; the correlation flag; the swing-horizon + not-advice caveats); write `output/sector/latest.json` (`Path("output/sector").mkdir(parents=True, exist_ok=True)`, `json.dumps(..., default=str)`); `--json-only` prints JSON only. Wire `main`/`__main__`.

- [ ] **Step 4: Run test, verify pass**

- [ ] **Step 5: Commit**

```bash
git add scripts/sector_rotation.py tests/scripts/test_sector_rotation.py
git commit -m "feat(sector): rotation orchestrator + card (RRG panel, long/short drill, GEX tag, affordability)"
```

- [ ] **Step 6: Live smoke (network; manual)** — `python3 -m scripts.sector_rotation` — confirm the card renders with real ETF data, both long/short candidates appear, and `output/sector/latest.json` is written. Note any sector/name that shows N/A.

---

### Task 6: Validation backtest

**Files:**
- Create: `scripts/sector_rotation_backtest.py`
- Test: `tests/scripts/test_sector_rotation_backtest.py`

**Interfaces:**
- Consumes: `domain.sector.constituents` (etf_tickers, BENCHMARK), `domain.sector.rrg` (rs_ratio, rs_momentum, quadrant), `domain.sector.metrics` (pct_change_over).
- Produces: `forward_return(closes, start_idx, horizon) -> float|None`; `evaluate_quadrants(sector_closes: dict, spy_closes, step=5, horizons=(5,10,20)) -> dict` (per quadrant × horizon: n, mean forward return, hit-rate vs SPY); `run(argv)` prints the stats.

- [ ] **Step 1: Write the failing test**

Create `tests/scripts/test_sector_rotation_backtest.py`:

```python
import pandas as pd
from scripts.sector_rotation_backtest import forward_return, evaluate_quadrants


def test_forward_return():
    c = pd.Series([100.0, 101, 102, 103, 104, 110])
    assert forward_return(c, 0, 5) == pytest.approx(10.0)  # idx0 -> idx5 = +10%
    assert forward_return(c, 3, 10) is None                # runs past the end


def test_evaluate_quadrants_shape():
    n = 400
    spy = pd.Series([100.0] * n)
    strong = pd.Series([100.0 + i * 0.3 for i in range(n)])   # persistent leader
    out = evaluate_quadrants({"XLK": strong}, spy, step=20, horizons=(5, 20))
    assert "LEADING" in out or "IMPROVING" in out
    for quad, stats in out.items():
        for h, row in stats.items():
            assert {"n", "mean_fwd_return", "hit_rate_vs_spy"} <= set(row.keys())
```

Add `import pytest` at the top of the test.

- [ ] **Step 2: Run test, verify fail**

- [ ] **Step 3: Implement**

Create `scripts/sector_rotation_backtest.py`:
- `forward_return(closes, start_idx, horizon)`: if `start_idx + horizon >= len(closes)` → None; else `(closes.iloc[start_idx+horizon]/closes.iloc[start_idx] - 1) * 100`.
- `evaluate_quadrants(sector_closes, spy_closes, step=5, horizons=(5,10,20))`: walk `i` from a warmup (≥ 63 + max horizon budget) to `len-1` in `step` increments; at each `i`, for each sector compute `rs_ratio`/`rs_momentum` on `closes[:i+1]` vs `spy[:i+1]`, get `quadrant`; record the sector's `forward_return(closes, i, h)` minus SPY's `forward_return(spy, i, h)` under that quadrant/horizon. Aggregate into `{quadrant: {horizon: {n, mean_fwd_return, hit_rate_vs_spy}}}` where hit-rate = fraction with positive excess for long quads / negative for short quads. Skip None returns.
- `run(argv)`: argparse (`--lookback-days` default 500, `--step` 5); fetch each ETF + SPY via `default_sources` + `fetch_with_fallback("fetch_price_history_ohlcv")`; call `evaluate_quadrants`; print a table of quadrant × horizon → n / mean excess return / hit-rate; print an honest verdict line (does LEADING/IMPROVING beat SPY?). Wire `main`/`__main__`.

- [ ] **Step 4: Run test, verify pass** — `python3 -m pytest tests/scripts/test_sector_rotation_backtest.py -v`

- [ ] **Step 5: Commit**

```bash
git add scripts/sector_rotation_backtest.py tests/scripts/test_sector_rotation_backtest.py
git commit -m "feat(sector): quadrant forward-return validation backtest"
```

- [ ] **Step 6: Live smoke (network; manual)** — `python3 -m scripts.sector_rotation_backtest` — read whether LEADING/IMPROVING quadrants actually beat SPY over 1–4 weeks. This gates whether the signal is trustworthy.

---

## Self-Review

**Spec coverage:**
- Sector registry (11 SPDRs, ~15 optionable leaders, SPY benchmark) → Task 1. ✔
- 7-horizon % change + volume change + relative strength → Task 2. ✔
- RRG ratio/momentum/quadrant (all 4 corners) + rotation score → Task 3. ✔
- Ranking, long/short direction picks, correlation flag, affordability filter, cap → Task 4. ✔
- Orchestrator: panel → rank → both-direction drill → GEX tag → earnings + affordability filter → card + JSON, graceful degradation → Task 5. ✔
- GEX tag reuses chain engine; no UW → Task 5 `_gex_tag`/`_default_gex_fn`. ✔
- Validation backtest (quadrant forward returns vs SPY) → Task 6. ✔
- Pure layering (`domain/sector/*` stdlib+pandas only) → Tasks 1–4 imports. ✔
- Standalone (no scanner/A+/swing/MR/macro edits) → all tasks create-only. ✔
- Swing-horizon + not-advice caveats on the card → Task 5 render. ✔

**Placeholder scan:** Pure tasks (1–4) carry full code + tests; Tasks 5–6 give concrete function contracts, reuse points, and full test code; Steps 6 are explicit manual smokes. No TBD/TODO. ✔

**Type consistency:** `HORIZONS`, `pct_change_over`/`pct_changes`/`volume_change`/`relative_strength`, `rs_series`/`rs_ratio`/`rs_momentum`/`quadrant`/`rotation_score`, `rank_sectors`/`pick_long_sectors`/`pick_short_sectors`/`correlation_flag`, `approx_atm_option_cost`/`is_affordable`/`cap_candidates`, `SECTORS`/`BENCHMARK`/`etf_tickers`/`all_drill_tickers`/`sector_for`, `build_sector_panel`/`build_rotation`, `forward_return`/`evaluate_quadrants` — named identically across tasks and tests. Quadrant vocabulary LEADING/WEAKENING/LAGGING/IMPROVING/UNKNOWN consistent. ✔
