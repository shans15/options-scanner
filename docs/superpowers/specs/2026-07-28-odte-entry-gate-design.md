# 0DTE Entry + Discipline Gate — Design Spec

**Date:** 2026-07-28
**Status:** Approved (scope confirmed by user)

## Goal

An on-demand pre-entry check for 0DTE trades that returns **RED / YELLOW /
GREEN** with explicit reasons, so the user stops the behavioral losers that
cost them the most (revenge trading, averaging down, fighting their own edge)
and leans into contexts they actually win in. This is v1 (surface 1 of a
planned 3-surface 0DTE co-pilot: entry gate → morning plan → position
management).

## Motivation (from the user's own data)

Trade analysis showed the losses are behavioral, not bad reads: TRADED-AFTER-
LOSS on 10 of 17 days, averaging into losers, and the edge-map found clear
edges (puts *with* the downtrend: 82% win / +$1,071; mornings +$677) and clear
leaks (puts *counter*-trend −$480; calls broadly negative; midday −$863). The
gate enforces the discipline rules the user already wrote (`daily_tracker`) and
scores the trade against their personal edge-map, at the moment of decision.

## Non-goals (v1)

- No GEX / gamma-wall structural layer (deferred to v1.1).
- No order placement — the gate advises; the user places trades in their broker.
- No continuous/always-on loop — it runs on demand when the user is deciding.
- No "suggest a better trade" — v1 judges the trade the user proposes.
- No multi-underlying edge modeling — SPX/SPXW is the default and only tuned path;
  other tickers still get Layer-1 rules + a generic Layer-2 lean.

## Verdict model

Three layers feed one verdict:

**Layer 1 — Hard discipline rules (from `daily_tracker` session state). Any hit
→ RED, and RED is a hard block.** The user must pass `--override` (which logs a
bypass record) to proceed. Rules:
1. A **losing** trade already closed today → RED "stop-after-loss / revenge".
2. The proposed entry **adds to an existing open position that is currently
   down** — same underlying + right + strike already open, and its current mark
   is below the open basis (averaging down) → RED "averaging down". If the
   current mark is unavailable, any same-contract open position trips this rule
   (conservative — over-warn rather than miss the anti-pattern).
3. Current time is **>= 14:00 America/New_York** → RED "no new positions late".

**Layer 2 — Edge-map lean (personalized, advisory).** Classify the proposed
trade's live context and look up the user's history:
- `structure` = CALL / PUT (from `--call`/`--put`).
- `trend` at now = UP / DOWN / FLAT / UNKNOWN via `domain.trades.edge_map.trend_at`
  on the current session's 5-min series.
- `alignment` = WITH / COUNTER / UNKNOWN via `domain.trades.edge_map.alignment`.
- `time_bucket` via `domain.trades.edge_map.time_bucket`.
- Look up the matching buckets in the loaded edge-map JSON
  (`structure_alignment`, `alignment`, `time_bucket`).

**Layer 3 — Live structure (GEX/VWAP).** DEFERRED to v1.1. Not implemented in v1.

**Combination logic (v1):**
- If any Layer-1 rule fires → `RED` (hard block). Include every Layer-1 reason.
- Else derive the lean from Layer 2:
  - `GREEN` if the trade matches a proven-edge bucket: the `structure_alignment`
    bucket (e.g. `P:WITH`) has `net_pnl > 0` AND `win_rate >= 0.55` AND `n >= 5`.
  - `RED` (soft — advisory, not a block; no override needed to proceed but loudly
    discouraged) if it matches a proven-leak bucket: `structure_alignment` bucket
    has `net_pnl < 0` AND `n >= 5` AND `win_rate < 0.5`. (E.g. `P:COUNTER`.)
  - `YELLOW` otherwise (mixed, thin sample, or UNKNOWN context) — proceed with
    caution; state why (e.g. "context UNKNOWN — entry before 10:40 ET or thin data").
- Distinguish the two REDs in output: **HARD BLOCK** (Layer 1) vs **STRONG
  DISCOURAGE** (Layer 2 leak). Only Layer-1 RED requires `--override`.

Every verdict prints its reasons and the supporting numbers (bucket n / win% /
net) so it is never a black box.

## Architecture

```
scripts/odte_check.py        I/O shell: parse trade, build context, print verdict, log override
domain/copilot/__init__.py
domain/copilot/entry_gate.py PURE verdict logic (TDD)
```

### `domain/copilot/entry_gate.py` (pure, no I/O)

Dataclasses:
- `ProposedTrade`: `underlying: str, right: str ("CALL"/"PUT"), strike: float`.
- `LiveContext`: `now_et: datetime, trend: str, alignment: str, time_bucket: str`.
  (Pre-computed by the caller; the module does no fetching.)
- `TrackerState`: `closed_loss_today: bool, adding_to_open_loser: bool`.
  (Booleans pre-derived by the caller from the daily_tracker session; see the
  CLI flow for how `adding_to_open_loser` is derived.)
- `Verdict`: `level: str ("RED"/"YELLOW"/"GREEN"), hard_block: bool, reasons: List[str]`.

Function:
- `evaluate(trade: ProposedTrade, ctx: LiveContext, tracker: TrackerState,
  edge_map: dict) -> Verdict`.
  - `edge_map` is the `edge_map` object from `trade_analysis --edge-map --json`
    (dict of dimension → bucket → stats).
  - Applies Layer 1 then Layer 2 exactly as in the Combination logic above.
  - Layer 1 uses `ctx.now_et` for the 14:00 rule and the two `tracker` booleans.

### `scripts/odte_check.py` (I/O shell)

- Args: `--put` / `--call` (required, mutually exclusive), `--strike FLOAT`
  (required), `--underlying` (default `SPX`), `--edge-map PATH`
  (default `output/trades/edgemap30.json`), `--override` (bypass a Layer-1 RED),
  `--session PATH` (daily_tracker session json; default = today's).
- Flow:
  1. Build `LiveContext`: fetch the current session 5-min series for the
     price-ticker (reuse `SchwabSource` + `intraday_bars.fetch_intraday_history_5m_with_fallback`,
     filter to today), compute `trend`/`alignment`/`time_bucket` via
     `domain.trades.edge_map`. `now_et` from the system clock in
     `America/New_York`.
  2. Build `TrackerState`: read the daily_tracker session JSON; set
     `closed_loss_today` if any closed trade today has pnl < 0; set
     `adding_to_open_loser` if an open position matches the proposed
     underlying/right/strike AND its current mark is below its open basis (fetch
     the mark from the option chain; if unavailable, trip on any same-contract
     open position).
  3. Load the edge-map JSON.
  4. `verdict = evaluate(...)`; print level + reasons + supporting numbers.
  5. If `verdict.hard_block` and not `--override`: exit non-zero, do not clear the
     block. If `--override`: append an override record (timestamp, trade, reasons)
     to the daily_tracker session and proceed with a printed warning.

## Data flow

```
CLI args (proposed trade)
  + live 5m session  -> trend/alignment/time_bucket  (domain.trades.edge_map)
  + daily_tracker session -> closed_loss_today, open_losing_match
  + edge-map JSON
   -> entry_gate.evaluate() -> Verdict(level, hard_block, reasons)
   -> print; on hard_block require --override (logged)
```

## Error handling

- Market closed / no intraday bars for today → `trend`/`alignment` = UNKNOWN;
  Layer 2 yields YELLOW; Layer 1 still fully enforced (discipline works any time).
- Missing edge-map JSON → Layer 2 skipped with a printed note ("no edge-map —
  run trade_analysis --edge-map"); Layer 1 still enforced.
- Missing/empty daily_tracker session → treat both tracker booleans as False
  with a printed note; Layer 2 still runs.
- `America/New_York` via `zoneinfo` (py3.9: `backports.zoneinfo` fallback if
  needed; the repo already localizes elsewhere — reuse that pattern).

## Testing (TDD)

`domain/copilot/entry_gate.py` is pure and unit-tested with synthetic inputs —
no live API:
- `test_entry_gate.py`:
  - Layer-1 each rule fires → RED + hard_block True (closed-loss-today;
    adding-to-open-loser; after-14:00 via a fixed `now_et`).
  - Layer-1 precedence: a hard block wins even when Layer 2 would be GREEN.
  - Layer-2 GREEN on a proven-edge bucket (P:WITH, n>=5, win>=.55, net>0).
  - Layer-2 STRONG-DISCOURAGE RED (soft, hard_block False) on a proven-leak
    bucket (P:COUNTER, n>=5, win<.5, net<0).
  - YELLOW on UNKNOWN alignment / thin bucket.
  - Reasons list is non-empty and cites the bucket numbers.
- Run: `python3 -m pytest tests/domain/copilot -v`.

The CLI shell has no unit test (I/O glue); validated by parse+import check and a
controller live run during market hours.

## Follow-ups (out of v1 scope)

- v1.1: Layer 3 GEX/VWAP structure (gamma-wall proximity vs proposed direction).
- Surface 2: morning game-plan (today's walls + edge summary at the open).
- Surface 3: position management / exit signal ("your losers run — cut here").
- "Suggest a better strike/structure" instead of only judging the proposed one.
- Auto-refresh the edge-map on a schedule so it stays current.
