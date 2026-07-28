# 0DTE Exit Plan (Position Management) — Design Spec

**Date:** 2026-07-28
**Status:** Approved (scope confirmed by user)

## Goal

An on-demand check over the user's **live open positions** that emits
**HOLD / TAKE / CUT** per position with reasons, engineered to counteract the
user's documented leak — cutting winners early and letting losers run. This is
surface 2 of the 0DTE co-pilot (surface 1 = entry gate). Next surface after
this: live leaderboards (separate spec).

## Motivation (from the user's data)

Every analysis window showed a 52% win rate with *negative* expectancy
(PF 0.55–0.92): small wins, big losses — structurally an exit-discipline
problem. Concrete: the 7400 call (direction right, sold early for a loss) and a
currently-open NFLX 8/21 74C down ~-$1,260 that is being let to run. The exit
plan is aggressive on losers (three cut triggers) and patient on winners
(a trailing stop), inverting the instinct.

## Non-goals (v1)

- No order placement — advises only; the user exits in their broker.
- No continuous/always-on loop — runs on demand (see the trailing-stop limitation).
- No multi-leg/spread P&L modeling — each position leg evaluated on its own.
- No tax-lot accounting — unrealized P&L is the broker's `longOpenProfitLoss`.

## Exit logic

For each open position, classify unrealized P&L and (for options) alignment vs
the live intraday trend, then apply:

**Losers (`unrealized_usd < 0`) → CUT if ANY of (the blend):**
1. **Hard stop:** `unrealized_pct <= -stop_pct` (default 0.50) → CUT.
2. **Trend-reversal:** the position is *against* the current tape. A position
   "wants up" if `right in ("CALL","EQUITY")` and "wants down" if `right == "PUT"`.
   Against tape = wants-up while `trend == "DOWN"`, or wants-down while
   `trend == "UP"` → CUT. (If `trend` is UNKNOWN/FLAT this trigger does not fire.)
3. **Theta-time (options only):** `right in ("CALL","PUT")` AND
   `now_et.hour >= theta_hour` (default 14) AND still red → CUT. Equity has no
   theta, so this trigger never fires for `right == "EQUITY"`.
   A loser tripping none of these → **HOLD** with a "watch" note naming the
   nearest trigger.

**Winners (`unrealized_usd > 0`) → trailing stop:**
- Given the position's `peak_pct` (max `unrealized_pct` seen so far, tracked by
  the caller) and the current `unrealized_pct`:
  - If `peak_pct > 0` AND `unrealized_pct <= peak_pct * (1 - trail_pct)`
    (default trail_pct 0.30) → **TAKE** (locked a give-back from peak).
  - Else → **HOLD** ("let it run — your winners go further"), showing current vs peak.

**Flat (`unrealized_usd == 0`) → HOLD.**

Every verdict lists the trigger(s) and the numbers (unrealized %, peak %, trend).

## Parameters

`stop_pct=0.50`, `theta_hour=14` (2:00 PM ET), `trail_pct=0.30` — all overridable
via CLI flags. `unrealized_pct = longOpenProfitLoss / cost_basis`, where
`cost_basis = averagePrice * longQuantity * multiplier` (multiplier 100 for
options, 1 for equity).

## Architecture

```
scripts/odte_exit.py          I/O shell: pull positions, trend, peak-state; print table
domain/copilot/exit_gate.py   PURE verdict logic (TDD)
domain/copilot/trail_state.py PURE peak-tracking helpers (TDD)
```

### `domain/copilot/exit_gate.py` (pure, no I/O)

Dataclasses:
- `OpenPosition`: `symbol: str, underlying: str, right: str ("CALL"/"PUT"/"EQUITY"),
  qty: float, unrealized_usd: float, unrealized_pct: float, peak_pct: float`.
- `ExitContext`: `now_et: datetime, trend: str ("UP"/"DOWN"/"FLAT"/"UNKNOWN")`.
- `ExitParams`: `stop_pct: float = 0.50, theta_hour: int = 14, trail_pct: float = 0.30`.
- `ExitVerdict`: `action: str ("CUT"/"TAKE"/"HOLD"), reasons: List[str]`.

Function:
- `evaluate_exit(pos: OpenPosition, ctx: ExitContext, params: ExitParams) -> ExitVerdict`.
  Applies the Exit logic above exactly. Trend-reversal uses `pos.right` vs
  `ctx.trend`. No I/O, no clock (uses `ctx.now_et`).

### `domain/copilot/trail_state.py` (pure)

- `update_peak(prev_peak: Optional[float], current_pct: float) -> float` — returns
  `max(prev_peak or current_pct, current_pct)`.
- `load_peaks(raw: dict) -> Dict[str, float]` / `dump_peaks(peaks: Dict[str, float]) -> dict`
  — trivial (de)serialization helpers so the CLI's file I/O stays a thin wrapper
  and the merge/update logic is tested. Keyed by position `symbol`.

### `scripts/odte_exit.py` (I/O shell)

- Args: `--stop-pct 0.50`, `--theta-hour 14`, `--trail-pct 0.30`,
  `--state PATH` (default `output/copilot/trail_state.json`).
- Flow:
  1. `positions = SchwabAccounts().positions()`; navigate to
     `securitiesAccount.positions` (or top-level `positions`).
  2. For each: parse the OCC `instrument.symbol` via
     `domain.trades.fills.parse_occ` → underlying/right (None → EQUITY, underlying =
     symbol). Compute `qty = longQuantity`, `unrealized_usd = longOpenProfitLoss`,
     `cost_basis = averagePrice * qty * (100 if option else 1)`,
     `unrealized_pct = unrealized_usd / cost_basis` (guard divide-by-zero → 0.0).
  3. Load peak-state file (or `{}`); `peak = update_peak(state.get(symbol), unrealized_pct)`;
     write the updated peaks back.
  4. Build `ExitContext`: `now_et` from `America/New_York`; `trend` via the same
     `_today_session_close` + `trend_at` approach as `odte_check` (map underlying
     with `_PRICE_TICKER`; UNKNOWN if no intraday). Cache trend per underlying.
  5. `verdict = evaluate_exit(...)` per position; print a colorized table:
     `symbol | right | qty | unreal$ | unreal% | peak% | trend | ACTION` + reasons.
  6. Summary line: how many CUT / TAKE / HOLD.

## Data flow

```
SchwabAccounts.positions() (live)
  -> per position: parse_occ + compute unrealized_usd/pct
  -> load+update peak-state file (trail_state)
  -> trend per underlying (intraday 5m + trend_at)
  -> exit_gate.evaluate_exit() -> ExitVerdict(action, reasons)
  -> print table + CUT/TAKE/HOLD summary
```

## Error handling

- No open positions → "no open positions" and exit 0.
- Market closed / no intraday → `trend` UNKNOWN; trend-reversal trigger simply
  doesn't fire; hard-stop + theta-time + trailing still work from the snapshot.
- Missing/corrupt state file → treat as `{}` (first-seen peak = current pct).
- `cost_basis == 0` (bad data) → `unrealized_pct = 0.0`, position still listed.
- ET via `zoneinfo.ZoneInfo` with `pytz` fallback (repo precedent).

## Testing (TDD)

Pure modules, synthetic inputs — no live API:
- `test_exit_gate.py`:
  - Hard stop: `unrealized_pct = -0.5` → CUT (boundary); `-0.49` loser before 2pm,
    aligned → HOLD (watch).
  - Trend-reversal: long PUT + trend UP → CUT; long CALL + trend UP → not this
    trigger; long CALL + trend DOWN → CUT; EQUITY + trend DOWN → CUT.
  - Theta-time: option red + `now_et.hour = 14` → CUT; option red + hour 13 →
    HOLD; EQUITY red + hour 15 → not this trigger (equity has no theta).
  - Winner trail: `peak_pct=1.0, unrealized_pct=0.69` (>30% giveback) → TAKE;
    `peak_pct=1.0, unrealized_pct=0.8` → HOLD; still-climbing winner → HOLD.
  - UNKNOWN trend does not trigger the reversal cut.
  - Reasons list is non-empty and cites the numbers.
- `test_trail_state.py`: `update_peak` monotonic max; load/dump round-trip.
- Run: `python3 -m pytest tests/domain/copilot -v`.

CLI shell (`odte_exit.py`) has no unit test; validated by parse+import check and
a controller live run (it reads real positions read-only).

## Follow-ups (out of v1 scope)

- Continuous loop / push alerts so the trailing stop is sharp without manual re-runs.
- Multi-leg spread P&L (evaluate spreads as a unit, not per leg).
- Entry-time-aware theta modeling (finer than the single 2pm cutoff).
- Wire CUT/TAKE suggestions into the daily_tracker as logged advice.
