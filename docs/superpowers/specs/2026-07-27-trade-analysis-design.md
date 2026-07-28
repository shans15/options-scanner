# Trade Analysis — Design Spec

**Date:** 2026-07-27
**Status:** Approved (scope confirmed by user)

## Goal

Analyze the user's real Schwab trades: pull transaction/order history, compute
per-trade realized P&L (winners vs losers), surface patterns in where money is
made and lost, check each trade against the user's own discipline rules, and
produce a "what would have been a better trade" counterfactual grounded in
actual price history. **Read-only** — no order placement, ever.

## Non-goals

- No order placement, modification, or cancellation. The account client exposes
  GET methods only; there is no POST/PUT/DELETE code path in the codebase.
- No exact historical **option-chain** replay (Schwab does not serve deep
  historical option quotes). Strike/expiry counterfactuals are delta-based
  **estimates**, explicitly labeled as such.
- No tax-lot / wash-sale accounting. Realized P&L is cash-based per round-trip.

## Architecture

```
scripts/trade_analysis.py         CLI orchestrator (pull -> match -> analyze -> report)
data/sources/schwab_accounts.py   read-only Schwab Accounts client (GET only)
domain/trades/
  __init__.py
  fills.py            normalize raw Schwab transactions -> Fill records
  roundtrip.py        FIFO lot matcher: Fills -> closed RoundTrip records
  attribution.py      aggregate stats (win rate, expectancy, slices)
  discipline.py       score each trade vs daily_tracker rules + tape alignment
  counterfactual.py   MFE/MAE better-exit + direction check (+ labeled estimate)
```

### `data/sources/schwab_accounts.py` — read-only client
- Reuses `SchwabAuth` constructed with the **account** app creds and the
  separate `SCHWAB_ACCOUNT_TOKEN_PATH` token (isolated from market-data auth).
- Base: `https://api.schwabapi.com/trader/v1`.
- Methods (all GET):
  - `account_hashes() -> List[dict]` — `/accounts/accountNumbers`
  - `transactions(start, end, types="TRADE") -> List[dict]` — paginated by date
  - `positions() -> dict` — `/accounts/{hash}?fields=positions` (confirms open lots)
- Future (not in this build, YAGNI): `orders(start, end)` for rejected/working
  order analysis.
- Error handling: token auto-refresh via `SchwabAuth.get_access_token()`;
  retry with backoff on HTTP 429; raise a typed error on 4xx/5xx with body.

### `domain/trades/fills.py` — normalization (pure)
- `Fill` dataclass: `symbol, underlying, asset_type, put_call, strike, expiry,
  side (OPEN/CLOSE), signed_qty, price, cash, fees, trade_date, trade_time`.
- `normalize(transactions) -> List[Fill]`: flattens `transferItems`, drops
  CURRENCY legs, parses OCC option symbols into (underlying, expiry, put/call,
  strike). No I/O.

### `domain/trades/roundtrip.py` — FIFO matcher (pure)
- `match(fills) -> Tuple[List[RoundTrip], List[OpenLot]]`.
- FIFO lot matching per instrument: each closing qty consumes the oldest open
  lots; a fully-consumed set of lots forms a `RoundTrip`.
- `RoundTrip`: `symbol, underlying, structure, qty, entry_price, exit_price,
  entry_time, exit_time, hold, realized_pnl (cash incl. fees), scaled_in (bool),
  added_to_loser (bool)`.
- **Boundary handling:** caller fetches a 30-day lookback buffer; matcher sees
  pre-window opens so a close inside the report window matches correctly.
  Round-trips are tagged with `exit_date` so the report filters to the last N days.

### `domain/trades/attribution.py` — stats (pure)
- `summarize(roundtrips) -> Summary`: count, win rate, gross/net P&L,
  avg win, avg loss, **expectancy** = win_rate*avg_win + loss_rate*avg_loss,
  profit factor.
- `slice_by(roundtrips, key) -> Dict`: group by ticker / structure / DTE bucket
  / hold-time bucket / day-of-week / entry-hour. Each group carries its own
  Summary. Reveals "where you make vs lose money."

### `domain/trades/discipline.py` — rule checks (pure)
- Mirrors the three `scripts/daily_tracker.py` rules per trading day:
  1. traded after a closed **loss** that day (stop-after-first-loss violation)
  2. **added to a losing** position (averaging-down anti-pattern)
  3. opened a **new** position after 14:00 ET
- Plus **tape alignment**: given the underlying's daily trend that session
  (reuses existing technical-signal helpers), was the trade with or against it.
- `evaluate(roundtrips) -> List[TradeFlags]` and a per-day rollup.

### `domain/trades/counterfactual.py` — better-trade (pure math, price fed in)
- Input: a `RoundTrip` + the underlying's price path over the trade's life
  (fetched by the CLI, passed in — keeps this module I/O-free).
- **Precise:**
  - `max_favorable_excursion` — best mark reachable between entry and expiry ->
    "profit left on the table" vs actual exit.
  - `better_exit` — would holding to a later checkpoint (EOD / expiry) have
    beaten the actual exit? Signed delta.
  - `direction_correct` — did the underlying move the way the position needed?
- **Estimate (labeled):** `structure_suggestion` — using a simple delta model,
  approximate whether a different strike/expiry would have improved risk/reward.
  Return value carries `is_estimate=True`.

### `scripts/trade_analysis.py` — CLI
- Args: `--days N` (default 7), `--account-index 0`, `--json` output path.
- Flow: client.transactions(now-30d, now) -> normalize -> match ->
  filter round-trips to last N days -> attribution + discipline; for
  counterfactual, fetch each underlying's price path (price-history data source)
  -> counterfactual -> render console table + write `output/trades/latest.json`.

## Data flow

```
Schwab /transactions (30d buffer)
   -> normalize -> Fills
   -> FIFO match -> RoundTrips (+ OpenLots)
   -> filter to last N days by exit_date
   -> attribution.summarize + slice_by
   -> discipline.evaluate (+ tape via price history)
   -> counterfactual (per trade, needs underlying price path)
   -> report: console + output/trades/latest.json
```

## Error handling

- Expired/invalid account token -> clear message pointing at the re-auth flow.
- HTTP 429 -> exponential backoff, capped retries.
- Missing price history for an underlying -> skip that trade's counterfactual
  with a logged note; attribution/discipline still computed.
- Empty window -> "no closed trades in last N days" and exit 0.
- Options that straddle the buffer edge (opened >30d ago) -> reported as
  `OpenLot` with a note that entry basis is outside the fetch window.

## Testing (TDD)

- All `domain/trades/*` modules are pure and unit-tested with **synthetic
  fills** — no live API:
  - `test_fills.py` — OCC symbol parsing, CURRENCY-leg drop, sign conventions.
  - `test_roundtrip.py` — FIFO matching incl. partial fills, scale-in/out,
    boundary spillover, added-to-loser detection.
  - `test_attribution.py` — win rate / expectancy / profit factor / slicing.
  - `test_discipline.py` — each rule fires on the right synthetic day.
  - `test_counterfactual.py` — MFE/MAE and better-exit on canned price paths.
- `data/sources/schwab_accounts.py` — thin test against recorded/mocked JSON
  (no network); asserts GET-only surface.
- Run: `python3 -m pytest tests/domain/trades tests/data/sources -v`.

## Read-only guarantee

The Schwab account client contains only GET requests. No function in the
codebase issues POST/PUT/DELETE to the trader API. This is enforced by a test
that greps the client module for forbidden verbs.
