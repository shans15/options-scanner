# Flow → A+ (Weekly Swing) + 90-Day A/B Backtest (Design)

**Date:** 2026-08-16
**Status:** Approved design, pre-implementation
**Depends on:** the UnusualWhales client plumbing slice
(`docs/superpowers/specs/2026-08-16-unusualwhales-client-design.md`,
commits `c1bb892..302424f`).

## Problem

The A+ confluence scorer grades swing-trade candidates across 5 categories but
has **no smart-money / order-flow term** — it never checks whether institutional
option premium is flowing *with* or *against* the setup's direction. UnusualWhales
now exposes net-premium flow (via the shipped client), and — unlike historical
option chains — this flow data is available **historically** (~90 days on the
current trial tier), so a flow signal can actually be backtested, not just added
on faith.

This slice adds a direction-aware flow feature to A+ and validates it with an
A/B backtest over the flow-covered window.

## Non-Goals (YAGNI)

- No new 6th A+ category; no changes to composite weights, grade thresholds, or
  the expansion kill-switch.
- No intraday mean-reversion flow (separate future slice).
- No structure-selector (`structure.py`) changes.
- No live GEX / dark-pool integration.
- No paid-tier assumptions — designed for the ~90-day window; a paid tier later
  extends history with zero code change.

## Key Constraints (verified 2026-08-16)

- UW flow history on this key reaches back **~90 days** (`top-net-impact` 200 at
  2026-05-15, 403 at 2026-02-16; `net-prem-ticks` per-minute data present ~90
  days back, empty beyond). Trial tier: 30k req/day.
- `net-prem-ticks?date=YYYY-MM-DD` returns **per-minute** ticks (fields include
  `net_call_premium`, `net_put_premium`, both signed per-minute), covering the
  regular session (~13:30–20:14 UTC).
- The existing 90-day setup sample
  (`output/backtest/scanner_90d_20260614_0819.csv`, ~Mar–Jun 2026) predates the
  flow window and **cannot** be reused for the flow backtest — a fresh sample
  over the UW window is required.

## Architecture Decision

Flow enters A+ as **one new direction-aware feature inside the existing
Technical category** (5 → 6 features), not as a new category and not as a
standalone gate. Rationale:

- Technical is the highest-weight (35%) and highest-lift category in the prior
  backtest — flow is fundamentally a directional-confirmation signal, at home
  there.
- The A+ rule "composite ≥ 75 AND every category ≥ 6" means strongly-conflicting
  flow drags the Technical average under the 6.0 floor and **vetoes the A+**
  automatically — the desired confirmation behavior — with **zero** changes to
  weights, thresholds, or grading code.
- Adding a 6th category would force weight rebalancing and grading-floor changes
  (more invasive, more to re-tune on a thin sample). A pure gate would bypass the
  backtest's category tertile-lift machinery. The in-Technical feature reuses all
  existing scoring/grading/backtest plumbing.

## The Flow Metric (pure, parsimonious)

**Daily net premium** for a `(ticker, date)`:
```
daily_net_prem(ticker, date) = Σ net_call_premium(tick) − Σ net_put_premium(tick)
                               over all per-minute ticks for that date
```
Positive = net bullish dollar premium into calls; negative = net bearish.
(Confirmed sign convention against `top-net-impact` for a known name during
implementation.)

**Flow score** — given the trailing **6 sessions** of daily net premium
`series = [d₋₅ … d₀]` (oldest→setup day) and `setup_direction`:

1. **Normalize** by the ticker's own scale:
   `scale = mean(|series|)`; if `scale == 0` → return neutral 5.0.
   `norm = [x / scale for x in series]`.
2. **Slope** = ordinary-least-squares slope of `norm` vs index `0..5`.
3. **Acceleration tie-breaker**: `+1` if the last-3 slope is steeper (same sign,
   larger magnitude) than the first-3 slope, `−1` if decelerating against the
   setup, else `0`. Bounded to ±1 — not its own tunable curve.
4. **Direction-aware map** to `[0,10]`:
   - Define `aligned_slope = slope if setup_direction == 'bullish' else -slope`.
   - Base score: `5.0 + clamp(aligned_slope, -1, 1) * 5.0` → flat ≈ 5,
     strong aligned rise → 10, strong conflict → 0.
   - Add the acceleration tie-breaker, then `clamp(0, 10)`.
5. **Insufficient data** (< 3 non-null daily values) → neutral 5.0.

Only one real knob (`window = 6`); the acceleration term is bounded to avoid
over-parameterizing a ~90-day sample.

## Components

### 1. Pure flow scorer — `domain/aplus/flow.py` (new)
```python
def daily_net_prem(ticks: list[dict]) -> float:
    """Σ net_call_premium − Σ net_put_premium over a day's per-minute ticks. Pure."""

def score_flow_slope(series: list[float | None], setup_direction: str,
                     window: int = 6) -> float:
    """Direction-aware [0,10] flow score from trailing daily net premium. Pure."""
```
Both pure — no I/O. Kept in its own module (not buried in `features.py`) so the
metric is independently testable and reusable by the future intraday slice.

### 2. Client extension — `data/sources/unusual_whales.py` (modify)
```python
def net_premium_daily(self, ticker: str, date: str) -> float:
    """Fetch net-prem-ticks for date, return daily_net_prem(ticks)."""

def net_premium_series(self, ticker: str, dates: list[str]) -> list[float]:
    """Trailing daily net premium for each date (cached per day)."""
```
Historical days are immutable → cache with a long TTL (reuse the existing file
cache; pass a large `cache_ttl_seconds` or a dedicated constant). Reuses `_get`,
retry, and error mapping already built.

### 3. A+ feature wiring
- `domain/aplus/features.py` — import `score_flow_slope`; in `extract_features`,
  read `candidate.get('flow_net_prem_series')` and set
  `values['tech_flow_slope'] = score_flow_slope(series, setup_direction)`
  (missing series → the scorer's own neutral 5.0).
- `domain/aplus/scoring.py` — append `'tech_flow_slope'` to
  `_CATEGORY_FEATURES['technical']` (now 6 features; the existing `_avg` handles
  it, missing → 5.0).
- No change to `types.py`, `grading.py`, `structure.py`, or weights.

### 4. Live watchlist wiring — `scripts/aplus_watchlist.py` (modify)
For each candidate, before `extract_features`, fetch the trailing 6-session daily
net-premium series via a shared `UnusualWhalesClient` and attach it as
`candidate['flow_net_prem_series']`. Any client error → attach `None` / omit →
feature abstains to 5.0, logged. Gated behind a `--flow/--no-flow` CLI flag
(default on) so the watchlist still runs if UW is unavailable.

### 5. Backtest A/B — `scripts/aplus_backtest_90d.py` (modify) + regenerated sample
1. **Regenerate sample:** run `scripts/scanner_90d_backtest.py` over the UW window
   (~2026-05-15 → 2026-08-14) to produce a fresh
   `output/backtest/scanner_90d_<ts>.csv` whose `as_of` dates overlap flow
   history. (Confirm the generator accepts an end/anchor date; if not, that is a
   small addition captured in the plan.)
2. **Enrich:** for each row `(ticker, as_of)`, fetch the trailing 6-session flow
   series (client, cached) and attach it to the candidate dict in `grade_row`.
3. **A/B flag:** `--flow on|off`. `off` = current 5-feature Technical; `on` =
   6-feature. Compare A+/A `correct_1d`/`correct_5d` win rates across the two runs.
4. **Flow-specific readout:** using the existing tertile + Wilson-CI helpers,
   report win rate of **flow-aligned** setups (top tertile of `tech_flow_slope`)
   vs **flow-conflicting** (bottom tertile), for 1d and 5d horizons.
5. **Verdict line:** does flow lift A+ win rate, and do aligned setups beat
   conflicting ones? Report prints the honest caveat: ~90-day sample,
   underpowered — directional read, not proof.

## Data Flow

```
UW /api/stock/{t}/net-prem-ticks?date=D
  → daily_net_prem(ticks)                         [pure]
  → net_premium_series(t, trailing 6 dates)       [client, cached long-TTL]
  → candidate['flow_net_prem_series']             [watchlist / backtest]
  → score_flow_slope(series, setup_direction)     [pure]
  → values['tech_flow_slope']                     [features.extract_features]
  → Technical category avg (6 features)           [scoring.score_categories]
  → composite + grade (unchanged rules)           [grading.assign_grade]
Backtest replays this over the regenerated sample and measures lift.
```

## Error Handling

- Client error, ticker not covered, or date outside the UW window → the flow
  series is `None`/short → `score_flow_slope` returns neutral 5.0 → grading
  proceeds unaffected, and the abstention is logged. Flow can only *add or
  withhold* confirmation; it can never raise into the scorer.
- The `--flow off`/`--no-flow` paths must reproduce today's exact behavior
  (regression guard).

## Testing

- **Pure `score_flow_slope`:** rising-aligned → high (≈10); falling-aligned →
  low (≈0); flat → ~5; bullish setup + falling flow → low; bearish setup flips
  each case; `scale==0` → 5.0; < 3 points → 5.0; acceleration tie-breaker moves
  the score by exactly ±1 within bounds.
- **`daily_net_prem`:** aggregates a saved multi-tick fixture to the expected
  signed sum.
- **Client `net_premium_daily`/`series`:** parse + aggregate against a fixture
  via the injected fake session; cache hit skips the second call.
- **A+ wiring:** a candidate with aligned flow grades ≥ the same candidate with
  conflicting flow; conflicting flow can pull Technical < 6 and veto an otherwise
  A+ candidate; a candidate with no flow series grades identically to pre-slice
  (neutral 5.0).
- **Backtest A/B:** on a tiny fixture sample, `--flow on` vs `off` produce the
  documented columns and a flow-aligned-vs-conflicting readout; `off` matches
  the pre-slice grades exactly.

## Verification of "done"

- `pytest` green for the new pure + wiring + client tests, all offline.
- `python -m scripts.aplus_backtest_90d --flow on` and `--flow off` both run on
  the regenerated sample and print the A/B comparison + flow tertile readout.
- Live: `python -m main aplus_watchlist --flow` attaches flow and grades without
  error; `--no-flow` reproduces prior output.

## Follow-up slices (not this spec)

- Intraday MR flow: per-minute net-premium slope/acceleration as an intraday
  confirmation for the mean-reversion scanner.
- Paid-tier re-run of this exact backtest over 2 years for a powered result.
- Flow into the structure selector / dark-pool + max-pain into the EOD layer.
