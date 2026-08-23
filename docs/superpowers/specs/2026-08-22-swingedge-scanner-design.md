# SwingEdge — Research-Backed Standalone Swing Scanner (Design)

**Date:** 2026-08-22
**Status:** Approved design, pre-implementation
**Research basis:** `docs/superpowers/` deep-research report on swing-trade edges
(Moskowitz-Ooi-Pedersen 2012; Chen-Stivers-Sun 2024; Da-Liu-Schaumburg 2014;
Barroso-Santa-Clara 2015; Sullivan-Timmermann-White 1999; Hsu-Kuan).

## Problem

The scanner surfaces Saty technical setups and grades them via A+ confluence, but
setup selection is not conditioned on the two robust, horizon-dependent return
edges (momentum vs mean-reversion), does not filter fades to nonfundamental
moves, does not enforce asymmetric reward:risk, and sizes by a flat grade table
rather than by volatility. The account review also showed the real leak is
**R:R / expectancy and discipline**, not hit-rate — exactly what the literature
says is the dominant edge. SwingEdge encodes the verified research into a
standalone scanner that ranks setups by regime-fit and expectancy, and assigns a
setup-appropriate hold period.

## Honest caveat (drives the backtest)

The strongest evidence (time-series momentum, short-term reversal, momentum
risk-management) is measured at **monthly / portfolio horizons**, not the 2–20
trading-day single-name window. SwingEdge is therefore research-*inspired* and
**must be validated on our own data before it is trusted** (§8). The only
single-name, one-month conditional result (Chen-Stivers-Sun regime rule) is the
closest fit and is a single paper.

## Non-Goals (YAGNI)

- Does not modify or replace the Saty technical filter, A+ confluence, or the MR
  scanner — SwingEdge is a separate scanner that reuses their building blocks.
- No automated order execution or live position management (read-only, like the
  rest of the repo).
- No new data providers beyond those already wired (Schwab/yahoo/UW).

## Architecture Decision

A **standalone scanner** (`scripts/swing_scan.py`) orchestrating a new pure
domain package (`domain/swing/`), reusing existing modules rather than
duplicating them: `pipeline/universe`, `data/sources/factory` +
`data/fallback`, `domain/technical_signals` (Saty detectors),
`domain/gex`, `data/sources/unusual_whales` (flow/news), and `engine` PoP/EV.
All scoring logic is pure and unit-tested; the orchestrator does I/O.

## Components

### 1. Regime classifier — `domain/swing/regime.py` (pure)
```python
def pth(close: float, high_252d: float) -> float          # price-to-52wk-high, [0,1]
def turnover_pct(dollar_vol_today: float, trailing_60d: list[float]) -> float  # percentile [0,100]
def classify_regime(pth: float, turnover_pct: float) -> str  # 'MOMENTUM'|'REVERSION'|'NEUTRAL'
```
- **MOMENTUM:** `pth >= 0.90` AND `turnover_pct >= 66`
- **REVERSION:** `pth <= 0.75` AND `turnover_pct <= 33`
- else **NEUTRAL** (skipped/down-ranked)
- `turnover_pct` is self-normalized against the ticker's own trailing 60-day
  dollar-volume distribution (no float data required).

### 2. Setup-fit veto — `domain/swing/fit.py` (pure)
```python
_SETUP_CLASS = {  # Saty setup_name -> regime class
  'compression_breakout': 'MOMENTUM', 'stage_2_breakout': 'MOMENTUM',
  'pullback_in_trend': 'MOMENTUM', 'failed_breakdown_reversal': 'REVERSION',
}
def setup_fits_regime(setup_name: str, regime: str) -> bool
```
- A setup whose class ≠ the ticker's regime is a **conflict → dropped**. This is
  the core edge (trade continuation only in momentum regimes; fade only in
  reversion regimes). NEUTRAL regime → no fit → dropped.

### 3. News gate (fades only) — in the orchestrator
- REVERSION/fade candidates are valid only if the move is **nonfundamental**: no
  earnings within the hold window (reuse the existing earnings-blackout check)
  and no live UW news catalyst (optional; abstain-open if unavailable). Momentum
  candidates skip this gate. A fade with a catalyst is dropped.

### 4. Expectancy / R:R — `domain/swing/expectancy.py` (pure)
```python
def stop_level(entry, atr14, setup_direction, k=1.2) -> float
def target_level(entry, setup_direction, regime, atr14, gex_ctx, mean_ref) -> float
def rr(entry, target, stop) -> float
def expectancy(pop_blended, entry, target, stop) -> float  # PoP*reward - (1-PoP)*risk
```
- **Stop:** `k·ATR(14)` from entry (or structure pivot).
- **Target:** MOMENTUM → measured move / next GEX call-wall (from `domain/gex`);
  REVERSION → mean reference (VWAP or 20-day MA) / GEX gamma-flip.
- **Filters:** `rr >= 1.5` required; `expectancy > 0` required; rank surviving
  candidates by expectancy descending. `pop_blended` comes from the existing
  engine PoP blend.

### 5. Vol-scaled sizing — `domain/swing/sizing.py` (pure)
```python
def risk_pct(realized_vol_20d: float, vol_ref: float, base=0.01, lo=0.0025, hi=0.02, vix_regime=None) -> float
def contracts(account: float, risk_pct: float, entry: float, stop: float, mult=100) -> int
```
- `risk% = clamp(base * vol_ref / realized_vol_20d, lo, hi)`, ×0.5 if
  `vix_regime == 'expansion'`. Position sized so `(entry−stop)` risk = `risk% ·
  account`. Replaces the flat A+ 12.5/7.5% table with a volatility target
  (Barroso-Santa-Clara).
- **Mega-cap adjustment:** for mega-cap/index tickers, down-weight the raw Saty
  technical strength contribution and up-weight regime/GEX/flow in the final
  rank (Sullivan-Timmermann-White / Hsu-Kuan: fixed technicals weakest there).

### 6. Hold period + DTE — `domain/swing/hold.py` (pure)
```python
def hold_plan(regime: str) -> dict  # {hold_days_min, hold_days_max, dte_min, dte_max, delta_lo, delta_hi, exit_rule}
```
- **REVERSION:** hold **2–5 trading days**, DTE **7–14**, delta **0.40–0.55**,
  exit at mean/VWAP target or 5-day time-stop.
- **MOMENTUM:** hold **5–20 trading days** (trailed), DTE **21–45**, delta
  **0.45–0.60**, exit on trend-break / trailing stop / target.

### 7. Orchestrator — `scripts/swing_scan.py`
Pipeline: universe (cached) → per ticker: fetch 252d OHLCV + spot + chain →
Saty detectors (`domain/technical_signals`) → regime classify → **fit veto** →
**news gate** (fades) → ATR/target/stop → PoP/EV (engine) → **R:R & expectancy
filter** → vol-size → hold plan → contract select (delta/DTE per hold) → rank by
expectancy → write `output/swing/latest.json` + console top-N. CLI:
`--top`, `--tickers`, `--account-size`, `--min-rr` (default 1.5), `--as-of`.

### 8. Backtest / validation — `scripts/swing_backtest.py`
Replay ~90 days of historical Saty setups (reuse the `scanner_90d_backtest`
sample generator). For each setup-day: compute regime/fit/expectancy, then
**simulate the hold** on forward OHLCV bars to target / stop / time-stop per the
setup's hold plan; record realized win/loss, R:R, and expectancy. **The key
A/B: regime-matched vs regime-conflicting setups** (does the fit veto add win-rate
/ expectancy?), plus expectancy-filtered vs unfiltered. Verdict prints with
Wilson CIs and the honest "underpowered ~90d" caveat. This validates the whole
algorithm before it is trusted.

## Data Flow

```
universe → OHLCV(252d)+spot+chain → Saty setup
  → regime(pth,turnover) → fit veto → news gate(fades)
  → ATR → stop/target → PoP/EV → RR>=1.5 & exp>0
  → vol-size → hold plan → contract(delta,DTE) → rank(exp) → output
Backtest replays this over 90d, simulating holds, A/B regime-fit.
```

## Error Handling

- Missing UW flow/GEX/news, or a data-fetch failure for a ticker → that factor
  abstains (regime/fit still computed from OHLCV; GEX target falls back to
  measured-move; news gate open) and the ticker is scanned, never crashing the run.
- NEUTRAL regime or setup-regime conflict → candidate dropped (by design), logged
  in a per-run summary count.
- Insufficient history (<252 bars) → PTH uses the available max with a flag; <60
  bars → ticker skipped.

## Testing

- **Pure units:** `regime` (momentum/reversion/neutral boundaries, turnover
  percentile), `fit` (each setup→regime, conflict drop), `expectancy` (stop/target
  math, RR, expectancy sign, RR<1.5 and exp≤0 filtered), `sizing` (vol scaling,
  clamps, expansion halving, contract count), `hold` (each regime's plan).
- **Orchestrator:** mocked fetchers → a momentum-fit ticker survives and is
  ranked; a regime-conflict ticker is dropped; a fade with earnings is dropped;
  factor-abstention paths don't crash.
- **Backtest:** tiny fixture sample → regime-matched vs conflicting A/B columns
  produced; hold simulation exits correctly at target/stop/time-stop.

## Verification of "done"

- `pytest` green for all pure + orchestrator + backtest tests, offline.
- `python -m scripts.swing_scan --top 20` produces a ranked swing watchlist with
  regime, setup-fit, R:R, expectancy, vol-size, and hold plan per candidate.
- `python -m scripts.swing_backtest --days 90` prints the regime-matched vs
  regime-conflicting A/B (win rate, expectancy, realized R:R) with CIs and the
  underpowered caveat — the honest validation of the algorithm.

## Follow-up (not this spec)

- If the backtest validates, optionally feed SwingEdge's regime-fit + expectancy
  back into A+ as a component, and wire hold plans into the paper-trade tracker
  for exit enforcement.
- Paid UW tier / longer bar history → powered re-run of the backtest.
