# Sector Rotation Engine (Design)

**Date:** 2026-08-24
**Status:** Approved design, pre-implementation

## Problem

The toolkit reads bottom-up structure (per-stock GEX, levels, A+ confluence) and,
as of 2026-08-23, a top-down macro backdrop (`macro_regime`). It has **no
middle layer**: which *sector* is picking up steam (leading/improving) or rolling
over (weakening/lagging), and which tradeable names inside those sectors to act
on. Today the only sector signal is a crude 1-week-return rank buried in the A+
scorer (`domain/aplus/market_context.py`) — a static snapshot with no momentum,
acceleration, or inflection.

The user wants a **standalone Sector Rotation feature** that (1) ranks the 11 GICS
sector SPDRs by relative strength *and its rate of change* (RRG-style), (2) shows a
rich multi-horizon metric panel per sector, and (3) drills into the strongest /
weakest tradeable stocks inside the leading / rolling-over sectors — each turned
into an actionable plan (GEX regime + entry/target/stop/hold), affordability- and
earnings-filtered for a small account.

## The top-down stack (why this feature exists)

```
Macro Regime (built)  → risk-on/off backdrop: which side to lean, cyclicals vs defensives
        ↓
Sector Rotation (this) → WHICH sector is picking up steam (long) / rolling over (short)
        ↓
GEX / Levels (built)   → is the name in +gamma (pin, fade) or −gamma (trend, buy premium)?
                         + exact entry / target / stop
```

The GEX layer is the filter that stops buying premium into a pin. Sector rotation
is the missing middle that says *where* to look.

## Scope & horizon

- **This is a SWING tool** (days-to-weeks). RRG relative strength has no edge for
  0DTE day trades — those stay served by the existing intraday `gex_levels` tool.
  The two features share the GEX engine but are separate entry points.
- **Both directions:** Leading/Improving quadrants → call (long) candidates;
  Lagging/Weakening → put (short) candidates. Every run returns both ends.

## Non-Goals (YAGNI, v1)

- No live ETF-holdings scraping — curated optionable-leaders map instead.
- No under-the-hood breadth (% of constituents > 50-DMA) — v2.
- No pairs/market-neutral construction — v1 lists longs and shorts separately.
- No intraday sector tide / no UnusualWhales dependency (auth-independent).
- No changes to the scanners / A+ / SwingEdge / MR / macro_regime — standalone.
- Not investment advice — mechanical summary with a printed disclaimer.

## Data reachability

- **OHLCV** (7-horizon % change + volume) — Schwab / Yahoo via the existing
  `fetch_price_history_ohlcv(ticker, lookback_days)` (needs ~370 calendar days for
  the 1Y horizon). No UW.
- **GEX** — the existing chain-based `domain/gex/compute.build_context` (Schwab
  chains). Applied only to standout candidates (cost control).
- **Earnings** — the existing `pipeline/earnings.has_earnings_within`.

## Components

### 1. Sector registry — `domain/sector/constituents.py`
A declarative registry: 11 sectors, each `{key, etf, label, tickers: [~15 curated
optionable leaders]}`, plus the benchmark `SPY`. Selection rule: the ~15 largest,
liquid, *optionable* constituents per SPDR (cap-weighted top holdings capture
~65–80% of the ETF). The list is a maintained constant, not scraped.

Initial curated leaders (refine at build time; all have liquid options):
- **XLK** Tech: AAPL MSFT NVDA AVGO AMD CRM ORCL CSCO ACN ADBE QCOM TXN AMAT MU INTC
- **XLC** Comm: META GOOGL NFLX DIS TMUS VZ T CMCSA CHTR EA WBD TTWO OMC LYV NWSA
- **XLY** Disc: AMZN TSLA HD MCD LOW NKE SBUX BKNG TJX CMG ORLY MAR GM F ABNB
- **XLP** Staples: PG COST WMT KO PEP PM MO MDLZ CL TGT KMB GIS KHC STZ KR
- **XLE** Energy: XOM CVX COP SLB EOG MPC PSX WMB OXY VLO HES DVN HAL KMI BKR
- **XLF** Financials: JPM V MA BAC WFC GS MS SPGI AXP C SCHW BLK CB PNC BRK.B
- **XLV** Health: LLY UNH JNJ ABBV MRK TMO ABT DHR PFE AMGN ISRG BMY GILD CVS MDT
- **XLI** Industrials: GE CAT RTX HON UNP BA DE LMT UPS ETN GD MMM EMR FDX NOC
- **XLB** Materials: LIN SHW FCX ECL APD NEM NUE DOW DD VMC MLM PPG CTVA ALB CF
- **XLU** Utilities: NEE SO DUK CEG VST AEP D EXC SRE XEL ED PEG PCG EIX WEC
- **XLRE** Real Estate: PLD AMT EQIX WELL SPG PSA O CCI DLR CBRE VICI EXR AVB IRM SBAC

### 2. Metrics — `domain/sector/metrics.py` (pure)
```python
HORIZONS = {"1D":1,"1W":5,"2W":10,"1M":21,"3M":63,"6M":126,"1Y":252}  # trading days
def pct_changes(closes: pd.Series) -> dict[str, float|None]   # per-horizon % change
def volume_change(volumes: pd.Series, window: int = 20) -> float|None  # latest / N-day avg − 1
def relative_strength(sec_closes, spy_closes, lookback) -> float  # sector ret − SPY ret
```
All pure, offline-testable, `None` when history too short.

### 3. RRG — `domain/sector/rrg.py` (pure)
```python
def rs_ratio(sec_closes, spy_closes, lookback=63) -> float      # normalized RS vs SPY, ~100 base
def rs_momentum(rs_ratio_series) -> float                       # rate-of-change of RS-ratio
def quadrant(ratio, momentum) -> str  # 'LEADING'|'WEAKENING'|'LAGGING'|'IMPROVING'
def rotation_score(ratio, momentum) -> float                   # composite for ranking
```
Quadrant rule (ratio pivot 100, momentum pivot 0):
- ratio ≥ 100, momentum ≥ 0 → **LEADING**
- ratio ≥ 100, momentum < 0 → **WEAKENING**
- ratio < 100, momentum < 0 → **LAGGING**
- ratio < 100, momentum ≥ 0 → **IMPROVING** ("picking up steam")

Direction: LEADING/IMPROVING → `call` side; LAGGING/WEAKENING → `put` side.

### 4. Ranking & candidate selection — `domain/sector/rank.py` (pure)
```python
def rank_sectors(sector_rows) -> list           # sorted by rotation_score
def pick_long_sectors(ranked, n=2) -> list       # top LEADING/IMPROVING
def pick_short_sectors(ranked, n=2) -> list      # top LAGGING/WEAKENING
def correlation_flag(long_candidates) -> str|None  # warn if longs cluster in one sector/theme
```

### 5. Candidate filters — `domain/sector/filters.py` (pure where possible)
For each drill-down stock:
1. **Affordability** — keep only if approx ATM option debit ≤ `max_risk_per_trade`
   (proxy: `spot * atm_iv * sqrt(dte/252) * 100` or the real chain mid when GEX is
   fetched). Pure given inputs.
2. **Earnings guard** — drop/flag if earnings within the swing window
   (orchestrator supplies via `has_earnings_within`).
3. **Cap** — at most `n_long` (2) + `n_short` (2) final candidates (anti-overtrading).

### 6. Orchestrator — `scripts/sector_rotation.py`
1. Fetch ETF + SPY histories → build sector metric panel (7-horizon %, vol change,
   RS) + RRG quadrant + rotation score; rank.
2. Pick top long + short sectors; fetch their ~15 leaders' %/vol; rank within.
3. For the standout ~2–3 per side: fetch **GEX** (chain) + tag regime
   (+gamma pin ⚠️ / −gamma trend ✅) + flip/walls; compute entry/target/stop/R:R/hold
   (reuse the gex_levels level logic); run affordability + earnings filters.
4. Render the **SECTOR ROTATION card** + write `output/sector/latest.json`.
5. Flags: `--swing-capital` (default 400), `--max-risk` (default 80),
   `--n-long`/`--n-short` (default 2), `--full` (GEX on all leaders),
   `--sector XLK` (drill one), `--json-only`.

Graceful degradation: any ticker/chain that fails → marked N/A, excluded, counted;
the card never crashes.

### 7. Validation backtest — `scripts/sector_rotation_backtest.py`
Answers: *do LEADING/IMPROVING sectors beat SPY over the next 1–4 weeks?* over ~2y
of ETF history. Walk forward: each week compute quadrants, then measure forward
1W/2W/4W return of long-side vs short-side vs SPY. Output hit-rate + mean forward
return per quadrant. This gates trust before the signal is traded (per the flow /
SwingEdge lesson: validate before believing).

## Output (the card)

```
SECTOR ROTATION — 2026-08-24
  RANK SECTOR                 QUADRANT    1D    1W    1M    3M    RS   VOLΔ
   1   XLK  Technology        LEADING   +0.4  +2.1  +5.8 +12  108   +18%
   2   XLE  Energy            IMPROVING +1.1  +3.0  +2.1  -4   96   +40%
   ...
  ── LONG candidates (leading/improving sectors) ──
   SLB (XLE)  CALL  55  −gamma✅ trend  entry>54 tgt 55 stop 52  R:R 1.3  hold 1-3wk  cost $138
   ...
  ── SHORT candidates (lagging/weakening sectors) ──
   XLU:name  PUT  ...  +gamma⚠️ pin  ...  cost $..
  [!] correlation: 2 of 2 longs are semis — that's one theme, not two trades
  NOTE: swing horizon (days-weeks); GEX +gamma = pin (fade), −gamma = trend (buy premium).
        Mechanical summary, not investment advice.
```
*(values illustrative)*

## Error handling

- Any ETF/stock/chain fetch failure → that row N/A, excluded from ranking/drill,
  counted; card still renders.
- Too-short history for a horizon → that horizon `None` (shown "—"), others compute.
- No affordable candidate in a sector → say so rather than surface an untradeable name.

## Testing

- **Pure logic** (`domain/sector/*`): `pct_changes`/`volume_change`/`relative_strength`
  (short-history → None), `rs_ratio`/`rs_momentum`/`quadrant` (all four corners),
  `rotation_score` ordering, `rank_sectors`/`pick_long`/`pick_short`,
  `correlation_flag`, affordability filter (in/out both sides).
- **Orchestrator:** mocked sources → full card assembles; a forced fetch failure →
  ticker N/A, card still renders; affordability filter removes an over-budget name.
- **Backtest:** on a synthetic price panel with a known leader → forward-return
  math is correct; abstains cleanly on missing data.
- Offline: no network in unit tests (inject fake sources/histories).

## Verification of "done"

- `pytest` green for pure logic + orchestrator + backtest, offline.
- `python3 -m scripts.sector_rotation` renders the card with real Schwab/Yahoo data,
  writes `output/sector/latest.json`, and degrades gracefully if a source is down.
- `python3 -m scripts.sector_rotation_backtest` prints quadrant forward-return stats.

## Follow-up (not this spec)

- Breadth under the hood (% of constituents > 50-DMA) as a confirmation layer.
- Wire sector rotation into A+ as a stronger `sector_rotation` feature (replace the
  1-week snapshot), once the backtest validates edge.
- Live ETF holdings instead of the curated map.
