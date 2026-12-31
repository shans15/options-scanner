# Market Regime Assessor (Design)

**Date:** 2026-08-23
**Status:** Approved design, pre-implementation

## Problem

The toolkit reads intraday/EOD structure (GEX, flow, levels) but has no view of
the **macro backdrop** — where we are in the valuation and credit/business cycle.
The user wants one feature that fuses valuation (Buffett Indicator, CAPE, avg
P/S) with the credit/labor cycle (GDP, unemployment, jobless claims, credit-card
& commercial-loan delinquencies, HY credit spreads) into a single, honest read of
"where the market is" — a **risk-posture backdrop**, not a trade timer.

## Guiding principle (from the earlier discussion)

Valuation and cycle answer **different** questions, so they are NOT averaged into
one number:

- **Valuation family** = *how expensive* → sets the **stakes** (size of an
  eventual drawdown), predicts long-horizon returns, NOT timing.
- **Cycle family** = *where in the credit/business cycle* → the **trigger/timing**
  (risk-on ↔ risk-off, recession odds).

The card reports both, then a combined regime. It carries an explicit caveat:
**months-to-years horizon; risk-posture context, not a 0DTE/EOD entry signal**
(the user's actual trading horizon). Delinquency series are quarterly and lagged
~2 months, so their **trend**, not the latest print, is the signal.

## Non-Goals (YAGNI)

- No scheduling/alerts — an on-demand card.
- No ML; no regime-vs-forward-returns backtest (possible follow-up).
- No changes to the scanners/A+/SwingEdge — a standalone read.
- Not investment advice — the suggested posture is a mechanical summary with a
  printed disclaimer.

## Verified data reachability (2026-08-23)

- **FRED API** (`api.stlouisfed.org`, `FRED_KEY` in `.env`) — confirmed live:
  UNRATE 4.1, DRCCLACBS 2.92, BAMLH0A0HYM2 2.75, GDP 32475. Backbone for all
  macro/credit/labor/GDP + the Buffett numerator (WILL5000INDFC).
- **multpl.com** — confirmed reachable; source for **CAPE** and **avg P/S**
  (FRED has no clean free series for these).
- (The keyless `fredgraph.csv` endpoint timed out from the dev sandbox; the keyed
  `api.stlouisfed.org` endpoint works, so the feature uses the API + key.)

## Components

### 1. FRED source — `data/sources/fred_source.py`
```python
class FredSource:
    def __init__(self, api_key=None, cache_dir="cache/macro", cache_ttl_seconds=6*3600): ...
    def series(self, series_id: str, limit: int | None = None) -> pd.Series   # date-indexed, ascending
    def latest(self, series_id: str) -> tuple[str, float]                     # (date, value)
```
- Hits `/fred/series/observations?series_id=..&api_key=..&file_type=json`.
- `api_key` defaults to `os.getenv("FRED_KEY")`; raises a typed `FredError` if
  missing. Bounded retry/backoff; long-TTL file cache (macro updates slowly).
- Pure parser `parse_fred_observations(payload) -> pd.Series` (drops "." missing
  values), unit-testable against a fixture.

### 2. multpl source — `data/sources/multpl_source.py`
```python
def fetch_cape() -> pd.Series          # Shiller CAPE, monthly
def fetch_price_to_sales() -> pd.Series # S&P 500 P/S, quarterly
```
- Scrapes the multpl HTML tables (`/shiller-pe/table/by-month`,
  `/s-p-500-price-to-sales/table/by-quarter`); pure `parse_multpl_table(html)`.
- Best-effort: on parse/network failure the caller marks the indicator
  **unavailable** (never crashes the card).

### 3. Indicator registry — `domain/macro/indicators.py`
A declarative list; each entry: `key`, `label`, `family` (VALUATION|CYCLE),
`source` (fred:<id> | multpl:cape | multpl:ps | derived:buffett), `signal_kind`
(`level_pct` = percentile of the level vs history, or `trend` = direction over a
lookback), and `polarity` (does a HIGH reading mean risk-ON or risk-OFF).

| key | family | source | signal_kind | high reading = |
|---|---|---|---|---|
| buffett | VALUATION | WILL5000INDFC ÷ GDP | level_pct | risk-off (expensive) |
| cape | VALUATION | multpl:cape | level_pct | risk-off |
| ps | VALUATION | multpl:ps | level_pct | risk-off |
| gdp_growth | CYCLE | GDP (YoY %) | trend | risk-on (growing) |
| unemployment | CYCLE | UNRATE | trend | risk-off (rising) |
| claims | CYCLE | ICSA | trend | risk-off (rising) |
| cc_delinq | CYCLE | DRCCLACBS | trend | risk-off (rising) |
| loan_delinq | CYCLE | DRBLACBS | trend | risk-off (rising) |
| hy_spread | CYCLE | BAMLH0A0HYM2 | level_pct + trend | risk-off (wide/widening) |

### 4. Regime scorer — `domain/macro/regime.py` (pure)
```python
def level_percentile(series: pd.Series) -> float               # current vs full history, [0,100]
def trend_signal(series: pd.Series, lookback: int) -> str      # 'RISING'|'FALLING'|'FLAT'
def indicator_signal(value, percentile_or_trend, polarity) -> str  # 'RISK_ON'|'NEUTRAL'|'RISK_OFF'
def family_score(signals: list[str]) -> float                  # 0..100 (100 = max risk-off)
def combine(valuation_score: float, cycle_score: float) -> dict # headline regime + posture + bias
```
- **Per indicator →** a signal via bands: `level_pct` ≥ 80 → extreme (risk-off if
  polarity says so), ≤ 20 → opposite, middle → neutral; `trend` RISING/FALLING →
  risk-on/off per polarity.
- **Valuation sub-score** ("stakes", 0–100, high = expensive).
- **Cycle sub-score** ("trigger", 0–100, high = risk-off / contracting).
- **`combine` →** a 3×3 (Cheap/Fair/Expensive × Expanding/Neutral/Contracting)
  headline regime, a **risk-posture** {Risk-On, Neutral, Cautious, Defensive},
  and a one-line suggested equity bias. Cycle drives the posture (timing);
  valuation modifies its severity (e.g. Expensive+Contracting = Defensive;
  Cheap+Expanding = Risk-On; Expensive+Expanding = "Risk-On but fragile").

### 5. Orchestrator — `scripts/macro_regime.py`
Fetch every registry indicator (FRED/multpl/derived), compute percentile/trend +
signal, aggregate the two families, `combine`, then render a **Market Regime
Card** to console + write `output/macro/latest.json`. Each indicator that fails
to load is shown as **UNAVAILABLE** and excluded from its family score (with a
count), so a multpl outage or a missing series degrades gracefully. CLI:
`--as-of` (optional), `--json-only`.

## Output (the card)

```
MARKET REGIME — 2026-08-23
  VALUATION (stakes):  EXPENSIVE  (score 82/100)
    Buffett  212%   (94th pct)   RISK-OFF
    CAPE     34.1   (88th pct)   RISK-OFF
    P/S      2.9    (85th pct)   RISK-OFF
  CYCLE (trigger):     EXPANDING  (score 31/100)
    GDP YoY  +2.4%   rising       RISK-ON
    Unemp    4.1%    flat         NEUTRAL
    Claims   ...     falling      RISK-ON
    CC delinq 2.92%  rising       RISK-OFF
    Loan delinq ...  flat         NEUTRAL
    HY spread 2.75%  (22nd pct)   RISK-ON
  ── HEADLINE: Expensive + Early/Mid expansion → RISK-ON BUT FRAGILE
     Suggested posture: constructive; high valuation = size discipline,
     watch delinquency trend + HY spreads for the turn.
  NOTE: months-to-years backdrop; NOT a 0DTE/EOD entry signal.
        Delinquencies are quarterly, lagged ~2mo — read the trend.
```
*(values illustrative)*

## Error Handling

- Missing `FRED_KEY` → `FredError` with a clear message (the macro backbone
  requires it).
- Any single indicator failing (network, parse, empty series) → marked
  UNAVAILABLE, excluded from its family score, counted in the card; never crashes.
- multpl scrape is the flakiest → CAPE/P/S abstaining just shrinks the valuation
  family to the Buffett Indicator.

## Testing

- **Pure regime scorer:** `level_percentile` (min/mid/max), `trend_signal`
  (rising/falling/flat), `indicator_signal` band + polarity logic (both
  polarities), `family_score` aggregation, `combine` 3×3 → correct
  headline/posture for the corner cases (Expensive+Contracting=Defensive,
  Cheap+Expanding=Risk-On, etc.), and abstention (unavailable indicators excluded).
- **Parsers:** `parse_fred_observations` (fixture incl. "." missing rows),
  `parse_multpl_table` (fixture HTML).
- **Orchestrator:** mocked sources → full card assembles; a forced source failure
  → indicator UNAVAILABLE, card still renders.
- One live smoke test (skipped unless `FRED_KEY` present + `MACRO_LIVE=1`).

## Verification of "done"

- `pytest` green for scorer + parsers + orchestrator, offline.
- `python -m scripts.macro_regime` prints the card with real FRED/multpl data and
  writes `output/macro/latest.json`, degrading gracefully if a source is down.

## Follow-up (not this spec)

- Backtest the regime vs SPX forward returns (does the posture actually lead?).
- Wire the posture into the scanners as a risk-sizing multiplier (defensive
  regime → smaller size), once validated.
