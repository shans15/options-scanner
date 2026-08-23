# Market Regime Assessor — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A standalone `macro_regime` card that fuses valuation (Buffett, CAPE, avg P/S) and credit/cycle (GDP, unemployment, jobless claims, credit-card & commercial-loan delinquencies, HY spread) indicators into one honest "where's the market" read.

**Architecture:** A FRED API source + a multpl scraper feed pure scoring logic (`domain/macro/`): each indicator → percentile/trend → RISK_ON/NEUTRAL/RISK_OFF, aggregated into a **valuation** ("stakes") and a **cycle** ("trigger") family, combined into a 3×3 headline regime + risk-posture. A `scripts/macro_regime.py` orchestrator fetches, scores, and renders the card, degrading gracefully per-indicator.

**Tech Stack:** Python 3, pandas, stdlib `urllib`/`json`/`re`, `pytest`, `unittest.mock`.

**Spec:** `docs/superpowers/specs/2026-08-23-market-regime-design.md`

## Global Constraints

- **Standalone:** no changes to the scanners, A+, SwingEdge, or MR. New files only.
- **Layering:** `domain/macro/*` is PURE (stdlib + pandas; no network, no file I/O, no `data/` import). Sources (`data/sources/*`) do all I/O. The orchestrator wires them.
- **Two-family model:** valuation and cycle are scored and reported SEPARATELY, then `combine`d — never averaged into one number.
- **FRED via API + key:** `api.stlouisfed.org/fred/series/observations`, key from `os.getenv("FRED_KEY")` (already in `.env`). Missing key → typed `FredError`.
- **Graceful degradation:** any single indicator failing (network/parse/empty) → marked UNAVAILABLE, excluded from its family score, counted; the card never crashes.
- **Honest caveats printed on the card:** months-to-years backdrop (NOT a 0DTE/EOD entry signal); delinquencies are quarterly/lagged → read the trend; suggested posture is a mechanical summary with a not-advice disclaimer.
- **Signal bands (exact):** `level_pct` ≥ 80 = extreme-high, ≤ 20 = extreme-low, else neutral; `trend` uses a ±2% change over the lookback → RISING/FALLING/FLAT. Family score maps RISK_ON=0 / NEUTRAL=50 / RISK_OFF=100, averaged over available indicators. Band: ≥66 HIGH, ≤33 LOW, else MID.
- Run tests with `python3 -m pytest <path> -v` (this env: `python3`).

---

### Task 1: FRED source

**Files:**
- Create: `data/sources/fred_source.py`
- Test: `tests/data/sources/test_fred_source.py`

**Interfaces:**
- Produces: `class FredError(Exception)`; `parse_fred_observations(payload: dict) -> pd.Series` (pure; drops "."/empty; date-indexed ascending); `FredSource(api_key=None, cache_dir=None, cache_ttl_seconds=21600, session=None, clock=None)` with `.series(series_id, limit=None) -> pd.Series` and `.latest(series_id) -> tuple[str, float]`. `session` is an injectable transport with `.get(url) -> dict` (tests); default None uses urllib.

- [ ] **Step 1: Write failing tests**

Create `tests/data/sources/test_fred_source.py`:

```python
import pytest
from data.sources.fred_source import FredSource, FredError, parse_fred_observations


def _payload():
    return {"observations": [
        {"date": "2026-01-01", "value": "4.0"},
        {"date": "2026-02-01", "value": "."},      # missing -> dropped
        {"date": "2026-03-01", "value": "4.2"},
    ]}


class _FakeSession:
    def __init__(self, payloads): self._p = list(payloads); self.calls = []
    def get(self, url): self.calls.append(url); return self._p.pop(0)


def test_parse_drops_missing_and_sorts():
    s = parse_fred_observations(_payload())
    assert list(s.values) == [4.0, 4.2]
    assert str(s.index[0].date()) == "2026-01-01"


def test_series_calls_api_and_parses(tmp_path):
    sess = _FakeSession([_payload()])
    fs = FredSource(api_key="k", cache_dir=tmp_path, clock=lambda: 1000.0, session=sess)
    s = fs.series("UNRATE")
    assert list(s.values) == [4.0, 4.2]
    assert "series_id=UNRATE" in sess.calls[0] and "api_key=k" in sess.calls[0]


def test_series_cached(tmp_path):
    sess = _FakeSession([_payload()])
    fs = FredSource(api_key="k", cache_dir=tmp_path, clock=lambda: 1000.0, session=sess)
    fs.series("UNRATE"); fs.series("UNRATE")
    assert len(sess.calls) == 1  # second served from cache


def test_latest_returns_last(tmp_path):
    fs = FredSource(api_key="k", cache_dir=tmp_path, clock=lambda: 1000.0,
                    session=_FakeSession([_payload()]))
    d, v = fs.latest("UNRATE")
    assert v == 4.2


def test_missing_key_raises(tmp_path):
    with pytest.raises(FredError):
        FredSource(api_key="", cache_dir=tmp_path).series("UNRATE")
```

- [ ] **Step 2: Run tests, verify fail** — `python3 -m pytest tests/data/sources/test_fred_source.py -v`

- [ ] **Step 3: Implement**

Create `data/sources/fred_source.py`:

```python
from __future__ import annotations
import os, json, time, hashlib, urllib.request, urllib.error
from pathlib import Path
import pandas as pd

_FRED_API = "https://api.stlouisfed.org/fred/series/observations"
_CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "macro"


class FredError(Exception):
    """FRED fetch/config error."""


def parse_fred_observations(payload: dict) -> pd.Series:
    dates, vals = [], []
    for o in payload.get("observations", []):
        v = o.get("value")
        if v in (None, ".", ""):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        dates.append(pd.Timestamp(o["date"]))
        vals.append(fv)
    return pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()


class FredSource:
    def __init__(self, api_key=None, cache_dir=None, cache_ttl_seconds=21600,
                 session=None, clock=None):
        self._key = api_key if api_key is not None else os.getenv("FRED_KEY")
        self._cache_dir = cache_dir or _CACHE_DIR
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl = cache_ttl_seconds
        self._session = session
        self._clock = clock or time.time

    def _get(self, url: str) -> dict:
        if self._session is not None:
            return self._session.get(url)
        req = urllib.request.Request(url, headers={"User-Agent": "options-scanner"})
        for attempt in range(3):
            try:
                return json.load(urllib.request.urlopen(req, timeout=30))
            except (urllib.error.URLError, ValueError, TimeoutError) as exc:
                if attempt == 2:
                    raise FredError(f"FRED fetch failed: {exc}")
                time.sleep(1.5 * (attempt + 1))
        raise FredError("FRED fetch failed")

    def _fetch(self, series_id: str, limit):
        if not self._key:
            raise FredError("FRED_KEY not set")
        order = "desc" if limit else "asc"
        url = (f"{_FRED_API}?series_id={series_id}&api_key={self._key}"
               f"&file_type=json&sort_order={order}")
        if limit:
            url += f"&limit={limit}"
        ck = hashlib.sha1(f"{series_id}|{limit}".encode()).hexdigest()
        cf = self._cache_dir / f"fred_{ck}.json"
        if cf.exists():
            try:
                blob = json.loads(cf.read_text())
                if self._clock() - blob.get("_at", 0) < self._ttl:
                    return blob["payload"]
            except (ValueError, OSError):
                pass
        payload = self._get(url)
        cf.write_text(json.dumps({"_at": self._clock(), "payload": payload}))
        return payload

    def series(self, series_id: str, limit=None) -> pd.Series:
        s = parse_fred_observations(self._fetch(series_id, limit))
        return s.sort_index()

    def latest(self, series_id: str):
        s = self.series(series_id, limit=1)
        if s.empty:
            raise FredError(f"no data for {series_id}")
        return (s.index[-1].strftime("%Y-%m-%d"), float(s.iloc[-1]))
```

- [ ] **Step 4: Run tests, verify pass**

- [ ] **Step 5: Commit**

```bash
git add data/sources/fred_source.py tests/data/sources/test_fred_source.py
git commit -m "feat(macro): FRED API source (cached, key-based) + observation parser"
```

---

### Task 2: multpl source (CAPE + P/S)

**Files:**
- Create: `data/sources/multpl_source.py`
- Test: `tests/data/sources/test_multpl_source.py`

**Interfaces:**
- Produces: `parse_multpl_table(html: str) -> pd.Series` (pure; regex over the `Date, Value` rows; ascending); `fetch_cape(session=None) -> pd.Series`; `fetch_price_to_sales(session=None) -> pd.Series` (session injectable: `.get(url) -> html str`; default urllib). Raises `MultplError` on failure so callers can abstain.

- [ ] **Step 1: Write failing tests**

Create `tests/data/sources/test_multpl_source.py`:

```python
import pytest
from data.sources.multpl_source import parse_multpl_table, fetch_cape, MultplError

_HTML = """
<table id="datatable"><tbody>
<tr><td>Aug 1, 2026</td><td>34.12</td></tr>
<tr><td>Jul 1, 2026</td><td>33.80</td></tr>
<tr><td class="left">Jun 1, 2026</td><td>1,234.5</td></tr>
</tbody></table>
"""


def test_parse_multpl_sorts_ascending_and_cleans():
    s = parse_multpl_table(_HTML)
    assert len(s) == 3
    assert str(s.index[0].date()) == "2026-06-01"   # ascending
    assert s.iloc[-1] == pytest.approx(34.12)        # latest = Aug
    assert s.iloc[0] == pytest.approx(1234.5)        # comma stripped


def test_parse_empty_returns_empty_series():
    assert len(parse_multpl_table("<html>no rows</html>")) == 0


class _S:
    def __init__(self, html): self._h = html
    def get(self, url): return self._h


def test_fetch_cape_via_session():
    s = fetch_cape(session=_S(_HTML))
    assert s.iloc[-1] == pytest.approx(34.12)


def test_fetch_raises_on_empty():
    with pytest.raises(MultplError):
        fetch_cape(session=_S("<html>nothing</html>"))
```

- [ ] **Step 2: Run tests, verify fail**

- [ ] **Step 3: Implement**

Create `data/sources/multpl_source.py`:

```python
from __future__ import annotations
import re, urllib.request, urllib.error
import pandas as pd

_CAPE_URL = "https://www.multpl.com/shiller-pe/table/by-month"
_PS_URL = "https://www.multpl.com/s-p-500-price-to-sales/table/by-quarter"
_ROW = re.compile(
    r"<td[^>]*>\s*([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})\s*</td>\s*<td[^>]*>\s*([-\d.,]+)",
    re.I)


class MultplError(Exception):
    """multpl scrape/parse error."""


def parse_multpl_table(html: str) -> pd.Series:
    dates, vals = [], []
    for d, v in _ROW.findall(html or ""):
        try:
            dates.append(pd.Timestamp(d))
            vals.append(float(v.replace(",", "").rstrip(".")))
        except (ValueError, TypeError):
            continue
    return pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()


def _fetch(url: str, session) -> pd.Series:
    if session is not None:
        html = session.get(url)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 options-scanner"})
        try:
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise MultplError(f"multpl fetch failed: {exc}")
    s = parse_multpl_table(html)
    if s.empty:
        raise MultplError(f"multpl returned no rows for {url}")
    return s


def fetch_cape(session=None) -> pd.Series:
    return _fetch(_CAPE_URL, session)


def fetch_price_to_sales(session=None) -> pd.Series:
    return _fetch(_PS_URL, session)
```

- [ ] **Step 4: Run tests, verify pass**

- [ ] **Step 5: Commit**

```bash
git add data/sources/multpl_source.py tests/data/sources/test_multpl_source.py
git commit -m "feat(macro): multpl CAPE + price/sales scraper with regex parser"
```

---

### Task 3: Regime scorer + indicator registry

**Files:**
- Create: `domain/macro/__init__.py`, `domain/macro/regime.py`, `domain/macro/indicators.py`
- Test: `tests/domain/macro/__init__.py`, `tests/domain/macro/test_regime.py`

**Interfaces:**
- Produces (pure, `regime.py`): `level_percentile(series) -> float|None`; `trend_signal(series, lookback=6) -> 'RISING'|'FALLING'|'FLAT'`; `indicator_signal(kind, value, polarity) -> 'RISK_ON'|'NEUTRAL'|'RISK_OFF'`; `family_score(signals) -> float|None`; `band(score) -> 'HIGH'|'MID'|'LOW'|'UNKNOWN'`; `combine(valuation_score, cycle_score) -> dict`.
- Produces (`indicators.py`): `INDICATORS` — list of dicts `{key,label,family,source,signal_kind,polarity}` per the spec's table.

- [ ] **Step 1: Write failing tests**

Create `tests/domain/macro/__init__.py` (empty) and `tests/domain/macro/test_regime.py`:

```python
import pandas as pd
import pytest
from domain.macro.regime import (
    level_percentile, trend_signal, indicator_signal, family_score, band, combine,
)
from domain.macro.indicators import INDICATORS


def test_level_percentile():
    s = pd.Series([1, 2, 3, 4, 10])   # latest=10 is the max
    assert level_percentile(s) == pytest.approx(100.0)
    assert level_percentile(pd.Series([5, 4, 3, 2, 1])) == pytest.approx(20.0)  # latest=1 lowest
    assert level_percentile(pd.Series([], dtype=float)) is None


def test_trend_signal():
    assert trend_signal(pd.Series([1, 1.05]), lookback=6) == "RISING"
    assert trend_signal(pd.Series([1, 0.95]), lookback=6) == "FALLING"
    assert trend_signal(pd.Series([1, 1.001]), lookback=6) == "FLAT"


def test_indicator_signal_level_polarity():
    # high reading = risk-off (e.g. valuation): 90th pct -> RISK_OFF, 10th -> RISK_ON
    assert indicator_signal("level_pct", 90, "high_risk_off") == "RISK_OFF"
    assert indicator_signal("level_pct", 10, "high_risk_off") == "RISK_ON"
    assert indicator_signal("level_pct", 50, "high_risk_off") == "NEUTRAL"
    assert indicator_signal("level_pct", None, "high_risk_off") == "NEUTRAL"


def test_indicator_signal_trend_polarity():
    # rising delinquency (high_risk_off) -> RISK_OFF; rising GDP (high_risk_on) -> RISK_ON
    assert indicator_signal("trend", "RISING", "high_risk_off") == "RISK_OFF"
    assert indicator_signal("trend", "RISING", "high_risk_on") == "RISK_ON"
    assert indicator_signal("trend", "FLAT", "high_risk_off") == "NEUTRAL"


def test_family_score_ignores_unavailable():
    assert family_score(["RISK_OFF", "RISK_OFF"]) == pytest.approx(100.0)
    assert family_score(["RISK_ON", "RISK_OFF"]) == pytest.approx(50.0)
    assert family_score(["RISK_ON", None, "NEUTRAL"]) == pytest.approx(25.0)  # None dropped
    assert family_score([None, None]) is None


def test_band_and_combine_corners():
    assert band(80) == "HIGH" and band(20) == "LOW" and band(50) == "MID" and band(None) == "UNKNOWN"
    # Expensive (val HIGH) + Contracting (cyc HIGH) -> Defensive
    assert combine(85, 85)["posture"] == "Defensive"
    # Cheap (val LOW) + Expanding (cyc LOW) -> Risk-On
    assert combine(15, 15)["posture"] == "Risk-On"
    # Expensive + Expanding -> Risk-On but fragile
    assert combine(85, 15)["posture"] == "Risk-On but fragile"


def test_registry_shape():
    keys = {i["key"] for i in INDICATORS}
    assert {"buffett", "cape", "ps", "unemployment", "cc_delinq", "hy_spread"} <= keys
    for i in INDICATORS:
        assert i["family"] in ("VALUATION", "CYCLE")
        assert i["signal_kind"] in ("level_pct", "trend")
        assert i["polarity"] in ("high_risk_off", "high_risk_on")
```

- [ ] **Step 2: Run tests, verify fail**

- [ ] **Step 3: Implement**

Create `domain/macro/__init__.py` (empty). Create `domain/macro/regime.py`:

```python
from __future__ import annotations
import pandas as pd


def level_percentile(series) -> float | None:
    if series is None or len(series) == 0:
        return None
    cur = float(series.iloc[-1])
    n = len(series)
    below = sum(1 for x in series.values if x <= cur)
    return below / n * 100.0


def trend_signal(series, lookback: int = 6) -> str:
    if series is None or len(series) < 2:
        return "FLAT"
    recent = series.iloc[-min(lookback, len(series)):]
    first = float(recent.iloc[0])
    chg = float(recent.iloc[-1]) - first
    pct = chg / (abs(first) or 1.0)
    if pct > 0.02:
        return "RISING"
    if pct < -0.02:
        return "FALLING"
    return "FLAT"


def indicator_signal(kind: str, value, polarity: str) -> str:
    if kind == "level_pct":
        if value is None:
            return "NEUTRAL"
        hi, lo = value >= 80, value <= 20
        if polarity == "high_risk_off":
            return "RISK_OFF" if hi else "RISK_ON" if lo else "NEUTRAL"
        return "RISK_ON" if hi else "RISK_OFF" if lo else "NEUTRAL"
    # trend
    if value == "FLAT" or value is None:
        return "NEUTRAL"
    rising = value == "RISING"
    if polarity == "high_risk_off":
        return "RISK_OFF" if rising else "RISK_ON"
    return "RISK_ON" if rising else "RISK_OFF"


_MAP = {"RISK_ON": 0.0, "NEUTRAL": 50.0, "RISK_OFF": 100.0}


def family_score(signals) -> float | None:
    vals = [s for s in signals if s in _MAP]
    if not vals:
        return None
    return sum(_MAP[s] for s in vals) / len(vals)


def band(score) -> str:
    if score is None:
        return "UNKNOWN"
    if score >= 66:
        return "HIGH"
    if score <= 33:
        return "LOW"
    return "MID"


def combine(valuation_score, cycle_score) -> dict:
    val, cyc = band(valuation_score), band(cycle_score)
    val_label = {"HIGH": "Expensive", "MID": "Fair", "LOW": "Cheap", "UNKNOWN": "Valuation n/a"}[val]
    cyc_label = {"HIGH": "Contracting", "MID": "Neutral", "LOW": "Expanding", "UNKNOWN": "Cycle n/a"}[cyc]
    if cyc == "HIGH":
        posture = "Defensive" if val == "HIGH" else "Cautious"
    elif cyc == "LOW":
        posture = "Risk-On but fragile" if val == "HIGH" else "Risk-On"
    else:
        posture = "Neutral-Cautious" if val == "HIGH" else "Neutral"
    return {"valuation_band": val, "cycle_band": cyc,
            "headline": f"{val_label} + {cyc_label}", "posture": posture}
```

Create `domain/macro/indicators.py`:

```python
from __future__ import annotations

# source: "fred:<ID>" | "multpl:cape" | "multpl:ps" | "derived:buffett"
INDICATORS = [
    {"key": "buffett",      "label": "Buffett Indicator", "family": "VALUATION",
     "source": "derived:buffett",       "signal_kind": "level_pct", "polarity": "high_risk_off"},
    {"key": "cape",         "label": "CAPE (Shiller)",    "family": "VALUATION",
     "source": "multpl:cape",           "signal_kind": "level_pct", "polarity": "high_risk_off"},
    {"key": "ps",           "label": "S&P avg P/S",       "family": "VALUATION",
     "source": "multpl:ps",             "signal_kind": "level_pct", "polarity": "high_risk_off"},
    {"key": "gdp_growth",   "label": "GDP (YoY)",         "family": "CYCLE",
     "source": "fred:GDP",              "signal_kind": "trend",     "polarity": "high_risk_on"},
    {"key": "unemployment", "label": "Unemployment",      "family": "CYCLE",
     "source": "fred:UNRATE",           "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "claims",       "label": "Jobless claims",    "family": "CYCLE",
     "source": "fred:ICSA",             "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "cc_delinq",    "label": "Credit-card delinq","family": "CYCLE",
     "source": "fred:DRCCLACBS",        "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "loan_delinq",  "label": "Business-loan delinq","family": "CYCLE",
     "source": "fred:DRBLACBS",         "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "hy_spread",    "label": "HY credit spread",  "family": "CYCLE",
     "source": "fred:BAMLH0A0HYM2",     "signal_kind": "level_pct", "polarity": "high_risk_off"},
]
```

- [ ] **Step 4: Run tests, verify pass** — `python3 -m pytest tests/domain/macro/ -v`

- [ ] **Step 5: Commit**

```bash
git add domain/macro/ tests/domain/macro/
git commit -m "feat(macro): pure regime scorer (percentile/trend/family/combine) + indicator registry"
```

---

### Task 4: Orchestrator — the Market Regime card

**Files:**
- Create: `scripts/macro_regime.py`
- Test: `tests/scripts/test_macro_regime.py`

**Interfaces:**
- Consumes: `FredSource` (Task 1), `fetch_cape`/`fetch_price_to_sales` (Task 2), `domain.macro.regime` + `INDICATORS` (Task 3).
- Produces: `assess_indicator(spec, fred, cape_series, ps_series) -> dict` (per-indicator: value, signal, or `available=False`); `build_regime(fred=None, cape_series=None, ps_series=None) -> dict` (families + `combine` + per-indicator rows + unavailable count); `run(argv)` renders the card + writes `output/macro/latest.json`. CLI `--json-only`.

- [ ] **Step 1: Write the failing test**

Create `tests/scripts/test_macro_regime.py`:

```python
import pandas as pd
from scripts.macro_regime import build_regime


class _FakeFred:
    def __init__(self, data, fail=()):
        self._data = data; self._fail = set(fail)
    def series(self, sid, limit=None):
        if sid in self._fail:
            raise RuntimeError("boom")
        return self._data[sid]


def _rising(n=12, base=2.0): return pd.Series([base + i*0.05 for i in range(n)])
def _falling(n=12, base=5.0): return pd.Series([base - i*0.05 for i in range(n)])


def test_build_regime_assembles_families():
    fred = _FakeFred({
        "GDP": _rising(), "UNRATE": _falling(), "ICSA": _falling(),
        "DRCCLACBS": _rising(), "DRBLACBS": _rising(),
        "BAMLH0A0HYM2": pd.Series([2.0]*11 + [8.0]),   # latest high -> wide -> risk-off
        "WILL5000INDFC": pd.Series([100, 110, 120]), "GDP_LEVEL": pd.Series([90, 95, 100]),
    })
    cape = pd.Series([20]*11 + [40])   # latest high -> expensive
    ps = pd.Series([1.0]*11 + [3.0])
    r = build_regime(fred=fred, cape_series=cape, ps_series=ps)
    assert "valuation_score" in r and "cycle_score" in r
    assert r["combine"]["posture"] in (
        "Risk-On", "Risk-On but fragile", "Neutral", "Neutral-Cautious", "Cautious", "Defensive")
    assert any(row["key"] == "cape" and row["available"] for row in r["indicators"])


def test_failed_indicator_marked_unavailable_not_crash():
    fred = _FakeFred({"GDP": _rising(), "UNRATE": _falling(), "ICSA": _falling(),
                      "DRCCLACBS": _rising(), "DRBLACBS": _rising(),
                      "BAMLH0A0HYM2": pd.Series([2.0, 2.1]),
                      "WILL5000INDFC": pd.Series([100, 110]), },
                     fail=("DRCCLACBS",))
    r = build_regime(fred=fred, cape_series=None, ps_series=None)  # multpl down too
    unavailable = [row for row in r["indicators"] if not row["available"]]
    assert any(row["key"] == "cc_delinq" for row in unavailable)
    assert any(row["key"] == "cape" for row in unavailable)
    assert r["unavailable_count"] >= 2   # card still built
```

- [ ] **Step 2: Run test, verify fail**

- [ ] **Step 3: Implement**

Create `scripts/macro_regime.py`. Import at module top: `from data.sources.fred_source import FredSource, FredError`, `from data.sources.multpl_source import fetch_cape, fetch_price_to_sales, MultplError`, `from domain.macro import regime as R`, `from domain.macro.indicators import INDICATORS`, `json`, `logging`, `Path`, `pandas as pd`.

- `assess_indicator(spec, fred, cape_series, ps_series)`:
  - Resolve the series: `derived:buffett` → `fred.series("WILL5000INDFC")` ÷ reindex-ffill `fred.series("GDP")` (a ratio series; if either missing → unavailable); `multpl:cape`/`multpl:ps` → the passed cape/ps series (None → unavailable); `fred:<ID>` → `fred.series(ID)` (`GDP` growth uses YoY: convert to `series.pct_change(4)` for trend).
  - Wrap in try/except → on any error return `{"key":spec["key"], "label":..., "family":..., "available": False}`.
  - Compute `signal_kind`: `level_pct` → `R.level_percentile(series)` → `R.indicator_signal("level_pct", pct, polarity)`; `trend` → `R.trend_signal(series)` → `R.indicator_signal("trend", trend, polarity)`.
  - Return `{key,label,family,available:True,value:<latest>,metric:<pct or trend>,signal}`.
- `build_regime(fred=None, cape_series=None, ps_series=None)`:
  - `fred = fred or FredSource()`; if cape/ps not passed, try `fetch_cape()/fetch_price_to_sales()` inside try/except → None on failure.
  - Map each `INDICATORS` spec via `assess_indicator`; split available signals by family; `val_score = R.family_score([...VALUATION signals...])`, `cyc_score = R.family_score([...CYCLE signals...])`; `combine = R.combine(val_score, cyc_score)`; count unavailable.
  - Return `{valuation_score, cycle_score, combine, indicators:[rows], unavailable_count}`.
- `run(argv)`: `build_regime()`, render the card (per-indicator lines grouped by family, the two family bands, the headline + posture, and the fixed caveats), write `output/macro/latest.json`. `--json-only` prints JSON only. `main`/`__main__` wired.

- [ ] **Step 4: Run test, verify pass** — `python3 -m pytest tests/scripts/test_macro_regime.py -v`

- [ ] **Step 5: Commit**

```bash
git add scripts/macro_regime.py tests/scripts/test_macro_regime.py
git commit -m "feat(macro): market-regime orchestrator + card (graceful per-indicator abstain)"
```

- [ ] **Step 6: Live smoke (network; manual)**

Run by a human (needs FRED_KEY + multpl reachable):

```bash
python3 -m scripts.macro_regime
```

Confirm the card renders with real values (valuation family from Buffett/CAPE/PS, cycle family from FRED), and `output/macro/latest.json` is written. Note any indicator that shows UNAVAILABLE.

---

## Self-Review

**Spec coverage:**
- FRED source (key, cached, parser) → Task 1. ✔
- multpl CAPE + P/S scraper → Task 2. ✔
- Two-family scorer (percentile/trend/signal/family/combine) + registry → Task 3. ✔
- Orchestrator card + JSON + graceful per-indicator abstain → Task 4. ✔
- Buffett = Wilshire ÷ GDP (derived) → Task 4 `assess_indicator`. ✔
- HY spread as fast credit signal → registry (Task 3) + fetched (Task 4). ✔
- Caveats on the card (months-horizon, delinquency-trend, not-advice) → Task 4 render. ✔
- Graceful degradation (unavailable count, no crash) → Task 4 tests. ✔
- Pure layering (domain/macro stdlib+pandas only) → Task 3 imports. ✔
- Standalone (no scanner/A+/swing edits) → all tasks create-only. ✔

**Placeholder scan:** No TBD/TODO. Pure tasks (1–3) carry full code; Task 4 gives concrete `assess_indicator`/`build_regime` logic + reuse points; Step 6 is an explicit manual command. ✔

**Type consistency:** `parse_fred_observations`, `FredSource.series/latest`, `FredError`, `parse_multpl_table`, `fetch_cape`/`fetch_price_to_sales`, `MultplError`, `level_percentile`, `trend_signal`, `indicator_signal`, `family_score`, `band`, `combine`, `INDICATORS` (keys/family/signal_kind/polarity), `assess_indicator`, `build_regime` — named identically across tasks and tests. Signal vocabulary RISK_ON/NEUTRAL/RISK_OFF and bands HIGH/MID/LOW/UNKNOWN consistent. ✔
