# GEX Intraday — UnusualWhales-Native GEX into the MR Scanner (Design)

**Date:** 2026-08-16
**Status:** Approved design, pre-implementation
**Depends on:** the UnusualWhales client plumbing slice
(`docs/superpowers/specs/2026-08-16-unusualwhales-client-design.md`).
**Sub-project #1 of 3** in the UW-integration roadmap (2 = flow-as-gate for A+
swings; 3 = EOD/0DTE tactical). Each is designed, planned, and built on its own.

## Problem

The intraday mean-reversion (MR) scanner is live and weights **GEX at 0.40** of
its composite (0.30 VWAP + 0.30 RSI + 0.40 GEX regime → HIGH/MEDIUM/NO_MR). But:

- **Live GEX** is chain-derived (`domain/gex/compute.build_context`): it pulls the
  full option chain and computes Black-Scholes gamma per contract — slow and
  dependent on chain quality.
- **Backtest GEX** is *approximated* (`domain/mr/backtest.approximate_gex_regime`
  — a VIX + intraday-range proxy, documented "v1 approximation"). So the single
  highest-weighted MR factor is not actually measured in the backtest that
  validates the scanner.

UnusualWhales exposes native dealer-GEX endpoints, and unlike its flow data
(~90-day history), `/greek-exposure` carries ~1 year of daily history — enough to
label the MR backtest's regime for real, not by proxy.

## The two wins

1. **Live:** replace chain-derived GEX with UW **native per-strike GEX** — no
   full-chain pull, no per-contract BS gamma.
2. **Backtest (bigger win):** replace the approximated regime with **real
   historical daily GEX**, fixing the scanner's biggest validation gap. This does
   NOT have the flow experiment's dilution problem (GEX history ≈ 1yr vs flow's
   ~90d).

## Non-Goals (YAGNI)

- No intraday-evolving GEX (`/spot-exposures` per-minute) — a v2 refinement.
- No changes to the VWAP or RSI factors, the composite weights, or the grade
  thresholds.
- No changes to `gex_regime_factor`'s logic — it keeps consuming a `GexContext`.
- No EOD/leaderboard or A+ changes (those are sub-projects #2 and #3).

## Verified API contract (2026-08-16)

- `GET /api/stock/{ticker}/greek-exposure/strike` → `{"data": [ {"strike","call_gex","put_gex", ...}, ... ]}`; per-strike GEX for the latest (or `?date=`) session. `put_gex` is already signed negative.
- `GET /api/stock/{ticker}/greek-exposure` → `{"data": [ {"date","call_gamma","put_gamma", ...}, ... ]}`; **daily** aggregate, ~250 rows (~1yr). `put_gamma` already signed.
- Auth/caching reuse the shipped client (`_get_cached`, long TTL for historical
  immutable days).
- **Units caveat:** UW's GEX magnitudes differ from the chain-derived
  `*100*spot²` convention. This is harmless here: the MR regime factor uses only
  the **sign** of `total_gex` and the **relative** ranking of walls
  (`top_zones` sorts by `abs`). Sign convention is confirmed against the daily
  endpoint during implementation.

## Architecture Decision

Adapt UW GEX into the **existing `GexContext` dataclass** so it is a drop-in for
`fetch_gex_context` — the orchestrator, factors, grading, and serialization stay
untouched. Parsing lives in the client (data layer); the adapter lives beside the
existing GEX code (domain). Live GEX defaults to **UW-native with chain-derived
fallback**; the backtest gets a `real|approx` toggle so today's behavior is
always reproducible.

## Components

### 1. UW GEX client methods — `data/sources/unusual_whales.py` (modify)
```python
def gex_per_strike_native(self, ticker: str, date: str | None = None) -> dict[float, float]:
    """From /greek-exposure/strike: {strike: call_gex + put_gex}. Cached."""

def gex_regime_daily(self, ticker: str, date: str) -> float:
    """From /greek-exposure: net dealer gamma for `date` (sign → regime). Cached."""
```
Plus module-level pure parsers (data layer, no domain import):
`parse_gex_per_strike(payload) -> dict[float, float]` and
`parse_gex_regime(payload, date) -> float`.

### 2. UW-backed GexContext adapter — `domain/gex/uw_context.py` (new)
```python
def build_context_uw(ticker: str, spot: float, per_strike: dict[float, float],
                     n_zones: int = 5, zone_max_distance_pct: float = 0.05) -> GexContext:
    """Build the SAME GexContext from a UW per-strike GEX dict, reusing the
    existing pure total_gex() and top_zones(). gamma_flip_level = zero-crossing
    of the cumulative per-strike GEX profile (v1 approximation; the MR regime
    factor does not use flip)."""
```
Takes the per-strike dict (fetched by the caller via the client) so the domain
module stays free of I/O and does not import the data layer. Reuses
`total_gex`, `top_zones` verbatim; adds a small pure `flip_from_profile(per_strike)`.

### 3. Live wiring — `scripts/mr_scan.py` (modify)
`fetch_gex_context(ticker)` becomes: try UW (`gex_per_strike_native` →
`build_context_uw`); on **any** error fall back to the current chain-derived
`build_context`. Behind `--gex uw|chain` (default `uw`). A shared
`UnusualWhalesClient(cache_ttl_seconds=30*86400)` is built once.
`mr_check.py` gets the same flag for single-ticker parity.

### 4. Backtest wiring + A/B — `domain/mr/backtest.py` + `scripts/mr_backtest.py` (modify)
`walk_forward` gains a regime source: `--gex real|approx` (default `approx` for
reproducibility). `real` labels each day's regime from
`gex_regime_daily(ticker, as_of)` (POSITIVE if net gamma > 0 else NEGATIVE);
`approx` keeps `approximate_gex_regime`. On a per-day UW error, fall back to
`approx` for that day and count it. Then **A/B the 90-day MR backtest**
(`approx` vs `real`): compare MR signal win rate and HIGH_MR grade separation.
Window stays bar-limited (~90d of 5-min bars), but regime labels are now real.

### 5. Hybrid / MCP
Systematic path = §1–§4 (coded, backtestable). Discretionary path = the
installed UW MCP for ad-hoc "GEX walls + regime for X right now" before a manual
entry — no code.

## Data Flow

```
LIVE:
UW /greek-exposure/strike?date=... → parse_gex_per_strike → {strike: gex}
  → build_context_uw(spot, per_strike) → GexContext
  → gex_regime_factor(ctx, dir) → 0.40 term → composite → grade
  (UW error → chain-derived build_context fallback)

BACKTEST (--gex real):
UW /greek-exposure (daily, ~1yr) → gex_regime_daily(ticker, as_of) → POS/NEG
  → walk_forward regime label (replaces approximate_gex_regime)
  (per-day UW error → approx fallback, counted)
```

## Error Handling

- Live: UW GEX failure (network, uncovered ticker, empty payload) → log + fall
  back to chain-derived `build_context`. A scan never fails because UW is down.
- Backtest: per-day UW failure → fall back to `approximate_gex_regime` for that
  day, increment a counter, and print how many days abstained.
- `--gex chain` (live) and `--gex approx` (backtest) reproduce today's behavior
  byte-for-byte (regression guard).

## Testing

- **Pure parsers** (`parse_gex_per_strike`, `parse_gex_regime`): fixture → dict /
  signed float; empty payload handled.
- **`build_context_uw`**: a per-strike dict with known walls → correct
  `total_gex` sign, correct supply/demand `top_zones` ordering, `chain_size`
  set; `flip_from_profile` returns the cumulative zero-crossing.
- **Client methods**: fixture via the injected fake session; cache hit skips the
  second call.
- **Live path**: `fetch_gex_context` returns a UW-backed context when the client
  succeeds; on client error returns the chain-derived context (fallback proven).
- **Backtest**: `--gex real` uses the UW regime label (mock client); per-day
  error falls back to approx and is counted; `--gex approx` reproduces current
  results exactly on a fixture.

## Verification of "done"

- `pytest` green for parsers, adapter, client, live-fallback, and backtest
  toggle — all offline.
- Live: `python -m scripts.mr_scan --gex uw` runs and grades; `--gex chain`
  reproduces prior output.
- A/B: `python -m scripts.mr_backtest --days 90 --gex approx` and `--gex real`
  both run; report compares win rate / HIGH_MR separation, and prints the
  abstained-day count for `real`.

## Follow-up (not this spec)

- Sub-project #2: flow-as-GATE for A+ swings (net-premium extreme veto/confirm).
- Sub-project #3: EOD/0DTE tactical (max pain + dark pool + gamma flip).
- v2 of this slice: intraday-evolving GEX from `/spot-exposures`; extend the MR
  backtest window if a longer intraday-bar source becomes available.
