# 0DTE / Weekly Options Leaderboard — Design Spec

**Date:** 2026-07-29
**Status:** Approved (design confirmed by user)

## Goal

A live options watchlist/leaderboard that, per underlying, shows the underlying's
VWAP context and the top-6 most-active contracts with mark, contract-VWAP,
volume, open interest, bid, and ask. Two groups: index 0DTE (SPX/SPY/QQQ/IWM)
and Mag-7 nearest-Friday weekly (AAPL/MSFT/GOOGL/AMZN/NVDA/META/TSLA). Read-only.

## Coverage

- **Indices — 0DTE:** `$SPX`, `SPY`, `QQQ`, `IWM` (expiry = today / `dte==0`).
- **Mag 7 — nearest-Friday weekly:** `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `NVDA`,
  `META`, `TSLA` (expiry = the coming Friday's expiration).

## What it shows (per underlying)

Header line: `SPOT` · `underlying VWAP` · `spot-vs-VWAP` (above/below, %).
Then top-6 contracts, one ranked table, columns:
`strike · P/C · mark · contract-VWAP · volume · open_interest · bid · ask`.

- **Top-6 rule:** the 6 highest-**volume** contracts for that underlying+expiry,
  **puts and calls mixed** in one ranked list.
- `mark = (bid + ask) / 2`.
- **contract-VWAP** is the polled session VWAP (see below); shown as `—` until a
  second poll produces a volume delta.

## The VWAP fields (the crux)

**Underlying VWAP** — exact. Computed from the underlying's intraday 5-minute
bars via `domain/mr/vwap.compute_vwap`.

**Contract VWAP** — approximate, built by polling (no per-contract intraday feed
exists). On each poll, for each contract: `Δvol = max(volume − last_seen_vol, 0)`;
accumulate `sum_pv += mark·Δvol`, `sum_v += Δvol`; `vwap = sum_pv/sum_v`.
- **First sight of a contract sets the baseline** (`last_seen_vol = volume`,
  `Δvol = 0`) — so VWAP tracks **from when polling started**, not 9:30. The board
  prints "contract VWAP tracking since HH:MM ET" so the user always knows.
- Approximation: assumes each poll's Δvol traded near the current mark — tighter
  the more frequently it polls.
- State persists to `output/leaderboard/vwap_state.json` (keyed per contract) so
  restarts during the day continue accumulating.

## Architecture

```
scripts/leaderboard.py                  --watch polling CLI (I/O)
domain/leaderboard/__init__.py
domain/leaderboard/vwap_accumulator.py  PURE per-contract VWAP accumulation (TDD)
domain/leaderboard/rank.py              PURE top-N-by-volume selection (TDD)
```

### `domain/leaderboard/vwap_accumulator.py` (pure)
- `update(state: Dict[str, dict], key: str, mark: float, cum_volume: int) -> float`
  — mutates/returns updated `state[key] = {"last_vol","sum_pv","sum_v"}`; returns
  the current contract VWAP (or the mark if `sum_v == 0`, i.e. first poll).
  Uses `Δvol = max(cum_volume − last_vol, 0)` (guards against feed resets).
- `vwap_of(entry: dict, mark: float) -> float` — `sum_pv/sum_v` if `sum_v>0` else `mark`.
- `load_state(raw: dict) -> dict` / `dump_state(state: dict) -> dict` — (de)serialize.

### `domain/leaderboard/rank.py` (pure)
- `top_n(contracts: List[dict], n: int = 6) -> List[dict]` — sort by `volume`
  descending (stable), return first `n`. Puts and calls mixed. Ties broken by
  open_interest then strike for determinism.

### `scripts/leaderboard.py` (I/O shell)
- Args: `--watch N` (seconds; default None = one-shot), `--state PATH`
  (default `output/leaderboard/vwap_state.json`), `--top N` (default 6),
  `--group {all,indices,mag7}` (default all).
- Config (module constants):
  `INDICES = ["$SPX","SPY","QQQ","IWM"]`, `MAG7 = ["AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA"]`.
- Per refresh, per underlying:
  1. `chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)`.
  2. Select expiry: indices → `dte==0` (fallback: min available `dte` if none);
     Mag 7 → contracts whose `expiration == coming_friday()` (fallback: the
     smallest `expiration >= coming_friday()`).
  3. For each selected contract: `mark=(bid+ask)/2`; build a stable `key`
     (`f"{ticker}|{expiration}|{strike}|{option_type}"`); `vwap = update(state,key,mark,volume)`.
  4. `rows = rank.top_n(selected, 6)`.
  5. Underlying VWAP: `df = fetch_intraday_history_5m_with_fallback(SchwabSource(), price_ticker, days=5)`
     filtered to today → `compute_vwap(df)`; `price_ticker` via the `$SPX`-style map.
  6. Render header + table (colorize spot-vs-VWAP: green above / red below).
  7. After all underlyings: write state file; if `--watch`, sleep N and repeat.
- `coming_friday()`: next date with weekday == Friday on/after today (today if Friday).

## Data flow

```
per underlying:
  fetch_option_chain (snapshot)
    -> select expiry (0DTE index / Friday weekly Mag7)
    -> per contract: mark, vwap_accumulator.update(Δvol×mark)
    -> rank.top_n(6 by volume)
  fetch intraday 5m -> compute_vwap -> underlying VWAP
  -> render header (spot/VWAP) + top-6 table
persist vwap_state.json ; (--watch) sleep, repeat
```

## Error handling

- Chain fetch fails for an underlying → print a one-line "unavailable" row, skip it,
  continue the rest (never abort the whole board).
- No 0DTE contracts for an index (non-trading day) → fallback to min-dte with a note.
- Mag 7 has no daily expirations → the Friday selector handles it; if the coming
  Friday has no chain, use the nearest expiration ≥ Friday with a note.
- Intraday bars unavailable → underlying VWAP shows `—`; contracts still listed.
- Missing/corrupt state file → start fresh (`{}`); baseline set on first poll.
- `bid/ask == 0` or `mark == 0` → still listed; contract VWAP falls back to mark.

## Testing (TDD)

Pure modules, synthetic inputs — no live API:
- `test_vwap_accumulator.py`: first poll → VWAP == mark, `sum_v==0` (baseline);
  second poll (first Δvol) → VWAP == that poll's mark; **third poll (second Δvol)
  → VWAP is the volume-weighted blend of the two deltas' marks** (e.g. Δ50@1.2
  then Δ50@1.4 → 1.30); a volume *decrease* (feed reset) contributes `Δvol==0`,
  never negative; load/dump round-trip; restart from persisted state continues
  accumulation.
- `test_rank.py`: top_n picks the 6 highest-volume regardless of put/call; tie-break
  by OI then strike; n larger than list returns all.
- Run: `python3 -m pytest tests/domain/leaderboard -v`.

CLI (`leaderboard.py`) is I/O glue; validated by parse+import check and a live
market-hours run.

## Follow-ups (out of v1 scope)

- Persist a true from-open contract VWAP by seeding from a data source that
  provides option intraday bars, if one becomes available.
- Add greeks (delta) columns once a greeks source is wired.
- Highlight contracts trading above/below their own VWAP (crowd underwater flag).
- Optional CSV/JSON export of each refresh.
