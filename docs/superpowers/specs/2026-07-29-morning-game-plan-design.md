# Morning Game-Plan Tool (Co-pilot Surface 2) — Design Spec

**Date:** 2026-07-29
**Status:** Approved (design confirmed by user)

## Goal

A one-command morning readout that, across the watchlist (indices SPX/SPY/QQQ/IWM
+ Mag-7), reports each underlying's spot-vs-VWAP and 5-minute trend, classifies a
natural direction, and lists near-money option candidates with the **same gate
verdict** `odte_check` produces — puts-with-trend surfaced as the user's edge,
calls flagged as the leak. Surface 2 of the 0DTE co-pilot. Read-only.

## Coverage

- Indices: `$SPX`, `SPY`, `QQQ`, `IWM` (reuse the leaderboard `INDICES` list).
- Mag 7: `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `NVDA`, `META`, `TSLA` (leaderboard `MAG7`).

## Classification (the core rule)

For each underlying, `classify(trend, spot, vwap)`:
- **PUT** when `vwap is not None AND spot < vwap AND trend == "DOWN"`.
- **CALL** when `vwap is not None AND spot > vwap AND trend == "UP"`.
- **NEUTRAL** otherwise — trend and VWAP-side disagree, trend is FLAT/UNKNOWN, or
  VWAP is unavailable. Both signals must agree for a directional call.

PUT is the user's edge lane; CALL is flagged as the leak (still shown, per user
request); NEUTRAL = stand down.

## Output (one grouped readout)

```
MORNING GAME PLAN — HH:MM ET   |   posture: N below VWAP / M above
🟢 EDGE — PUTS WITH TREND (your lane)
  NVDA  $190.0  < VWAP 192.7 (-1.4%)  trend DOWN
     190P  GREEN   mark 3.20  vol 57000  oi 26000
     195P  GREEN   mark 1.52  vol 65000  oi 11000
⚠️ LEAK — CALLS (above VWAP — caution, this is your bleed)
  GOOGL $336.7  > VWAP 336.3 (+0.1%)  trend UP
     340C  YELLOW  mark 3.30  vol 14000  oi 11000
⬜ NEUTRAL / STAND DOWN (trend vs VWAP disagree, or trend forming)
  SPY, QQQ, IWM, ...
INDEX GAMMA FLIP:  $SPX 7450 (spot below → neg-gamma) · SPY 740 · QQQ ... · IWM ...
```

- Groups in this order: EDGE (PUT) → LEAK (CALL) → NEUTRAL (names listed only).
- Each candidate carries the `entry_gate.evaluate` verdict (GREEN/YELLOW/RED),
  so the morning plan and the live entry gate agree.
- Index gamma-flip line only (single names omit it).

## Architecture

```
scripts/morning_plan.py            I/O shell: fetch, classify, evaluate, render
domain/copilot/game_plan.py        PURE classify / strike-selection / notes (TDD)
```

### `domain/copilot/game_plan.py` (pure, no I/O)
- `classify(trend: str, spot: float, vwap: Optional[float]) -> str` — returns
  `"PUT"`/`"CALL"`/`"NEUTRAL"` per the rule above.
- `near_money_strikes(contracts: List[dict], spot: float, right: str, n: int = 3) -> List[dict]`
  — filter `contracts` to `option_type == ("put" if right=="PUT" else "call")`,
  sort by `abs(strike − spot)` ascending, return first `n`.
- `edge_note(right: str) -> str` — `"PUT" → "EDGE (puts-with-trend, your 82% lane)"`;
  `"CALL" → "LEAK (calls — your documented bleed, caution)"`.

### `scripts/morning_plan.py` (I/O shell)
- Args: `--group {all,indices,mag7}` (default all), `--strikes N` (default 3),
  `--edge-map PATH` (default `output/trades/edgemap30.json`).
- Per underlying:
  1. `chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)`; `spot = chain[0].spot_price`.
  2. Underlying VWAP: `fetch_intraday_history_5m_with_fallback(SchwabSource(), ticker, days=5)`
     → filter to today → `compute_vwap`. `trend = trend_at(now_utc_iso, today_close_series)` or UNKNOWN.
  3. `direction = classify(trend, spot, vwap)`.
  4. If PUT/CALL: `right = direction`; `cands = near_money_strikes(chain_contracts_as_dicts, spot, right, N)`;
     for each, `verdict = entry_gate.evaluate(ProposedTrade(ticker,right,strike), LiveContext(now_et,trend,alignment(right,trend),time_bucket(now_utc_iso)), TrackerState(False,False), edge_map)`.
     Contract row carries mark=(bid+ask)/2, volume, open_interest, verdict.level.
  5. Indices only: `build_context(...)` → `gamma_flip_level` for the flip line.
- Render grouped as above. Sort EDGE names by |spot−vwap|% (strongest trend first).
- Chain contracts are converted to dicts `{strike, option_type, bid, ask, volume, open_interest}`
  for `near_money_strikes`; expiry selection **imports** `coming_friday` and
  `_select_expiry` from `scripts.leaderboard` (DRY — same 0DTE-index / Friday-Mag7
  logic), rather than duplicating it.

## Data flow

```
per underlying:
  fetch_option_chain -> spot ; select expiry (0DTE index / Friday Mag7)
  fetch intraday 5m -> compute_vwap + trend_at
  classify(trend, spot, vwap) -> PUT/CALL/NEUTRAL
  if directional: near_money_strikes -> per strike entry_gate.evaluate -> verdict
  indices: build_context -> gamma_flip_level
render grouped: EDGE (puts) / LEAK (calls) / NEUTRAL ; index flip line
```

## Error handling

- Chain fetch fails → underlying listed under NEUTRAL with "data unavailable", continue.
- Intraday/VWAP unavailable or `< 7` bars → `trend` UNKNOWN → NEUTRAL "trend forming".
- Missing edge-map → gate verdict degrades to YELLOW (per entry_gate), plan still renders.
- `build_context` failure for an index → omit its flip entry, keep the row.
- ET via `zoneinfo` with pytz fallback (repo precedent).

## Testing (TDD)

Pure `domain/copilot/game_plan.py` — synthetic inputs, no API:
- `test_game_plan.py`:
  - classify: below+DOWN → PUT; above+UP → CALL; below+UP (disagree) → NEUTRAL;
    above+DOWN → NEUTRAL; FLAT → NEUTRAL; trend UNKNOWN → NEUTRAL; vwap None → NEUTRAL.
  - near_money_strikes: returns the n strikes nearest spot for the requested side,
    filters out the other side, n>len returns all.
  - edge_note: PUT and CALL strings contain "EDGE"/"LEAK" respectively.
- Run: `python3 -m pytest tests/domain/copilot/test_game_plan.py -v`.

CLI (`morning_plan.py`) is I/O glue; validated by parse+import check and a live
market-hours run.

## Follow-ups (out of v1 scope)

- Wire in the `daily_tracker` session so the plan also honors "already lost /
  after 2 PM" the way `odte_check` does (v1 uses a clean TrackerState).
- Near-money band filter shared with the leaderboard.
- Auto-run on a morning schedule (cron) and print/notify.
