# EOD Shakeout / Max-Pain Leaderboard Overlay — Design Spec

**Date:** 2026-08-06
**Status:** Approved (design confirmed by user)

## Goal

An end-of-day (power hour, ~3:45 PM ET) readout for 0DTE index trading
(SPX/SPY/QQQ/IWM) that surfaces, per underlying: the crowded **ITM** contracts
most likely to be **shaken** before the close, the **max-pain** level those ITM
holders get pinned toward, and the **Eye of Sauron** (largest negative-gamma
node) — synthesized into a "what likely happens into the close" read the user
uses at 3:45 to decide what to play. Read-only.

## Corrected framework (from user)

- **Shakeout candidates = top ITM contracts by VOLUME** (volume is the filter;
  ITM only). Contract-VWAP shows the crowd's cost basis as **context, not a
  filter** — "usually in profit vs contract VWAP but NOT a requirement." Green/red
  is displayed, never used to include/exclude.
- The mechanic: these high-volume holders get **shaken (flushed) before the next
  move — continuation OR reversal.** The shake is a precursor event.
- **Max pain here = over the ITM-LB contracts** (the crowded ITM ones,
  volume-weighted) — the spot that hurts the most of *those* holders — NOT the
  classic whole-chain OI max pain (shown alongside as context only).
- **Eye of Sauron = largest negative-gamma node** — magnet then violent repellent.
- 1m/3m divergence/compression are a SEPARATE build; out of scope here.

## Coverage

Indices only: `$SPX`, `SPY`, `QQQ`, `IWM` — 0DTE expiry (`dte == 0`; fallback to
min available dte with a note).

## Per-underlying output

**1. ITM Shakeout Leaderboard** — top-N ITM contracts by VOLUME:
`strike · P/C · volume · mark · contract-VWAP · crowd(green/red/—) · ITM-depth`.
ITM filter: calls `strike < spot`, puts `strike > spot`. `mark=(bid+ask)/2`.
`crowd` = green if `mark > contract_vwap`, red if `<`, `—` if VWAP unavailable.

**2. Max Pain (ITM-LB)** — the spot `S*` that MINIMIZES total volume-weighted
intrinsic paid to the ITM-LB holders (= maximizes their pain / the pin they get
dragged toward). Classic whole-chain max pain printed alongside as context.

**3. Eye of Sauron** — strike with the most-negative `gex_per_strike` value, its
$ magnitude, and distance from spot. Plus gamma flip + top supply/demand walls
(from `build_context`) for S/R confluence.

**4. The 3:45 Synthesis** — a heuristic paragraph tying it together: spot vs
max-pain-LB (pin direction), which crowded ITM side gets shaken, the Eye as
magnet/repel, and the confluence level to watch. Explicitly labeled a READ, not
a prediction — confirm with price action.

## Architecture

```
scripts/eod_playbook.py          I/O CLI: fetch, compute, render the 3:45 readout
domain/leaderboard/maxpain.py    PURE max-pain over a contract set (TDD)
domain/leaderboard/shakeout.py   PURE ITM ranking / crowd status / Eye / synthesis (TDD)
```

### `domain/leaderboard/maxpain.py` (pure)
- `intrinsic_at(contracts: List[dict], spot: float, weight: str = "volume") -> float`
  — total weighted intrinsic at a candidate spot: for each contract,
  `max(spot-strike,0)` (call) or `max(strike-spot,0)` (put), times `contract[weight]`.
- `max_pain(contracts: List[dict], candidates: Optional[List[float]] = None, weight: str = "volume") -> float`
  — returns the candidate spot minimizing `intrinsic_at`. `candidates` defaults to
  the sorted set of the contracts' strikes. Ties → the strike nearest the current
  spot is out of scope; break ties by lowest strike for determinism.

### `domain/leaderboard/shakeout.py` (pure)
- `itm_contracts(contracts: List[dict], spot: float) -> List[dict]` — keep calls
  `strike < spot` and puts `strike > spot`.
- `rank_itm(contracts: List[dict], spot: float, n: int = 10) -> List[dict]` —
  `itm_contracts` then sort by `volume` desc (tie: open_interest desc, strike asc),
  first `n`.
- `crowd_status(mark: float, contract_vwap: Optional[float]) -> str` — "green" /
  "red" / "unknown".
- `eye_of_sauron(per_strike_gex: Dict[float, float]) -> Optional[Tuple[float, float]]`
  — `(strike, gex)` for the most-negative gex value; None if empty or no negative.
- `synthesize(spot, max_pain_lb, eye, flip, itm_rows) -> str` — heuristic
  paragraph: pin direction (spot vs max_pain_lb), which crowded ITM side (call-heavy
  above vs put-heavy below by summed volume) gets shaken toward the pin, the Eye as
  magnet/repel with its level, and the nearest confluence. Prefixed
  "READ (not a prediction): ".

### `scripts/eod_playbook.py` (I/O shell)
- Args: `--group indices` (default; the 4 index list), `--top 10`,
  `--state PATH` (leaderboard `vwap_state.json`, default under repo root).
- Per underlying:
  1. `chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)`; `spot = chain[0].spot_price`.
  2. Select 0DTE (`dte==0`; fallback min dte). Build dicts `{strike, option_type,
     volume, open_interest, bid, ask}`; `mark=(bid+ask)/2`.
  3. `per_strike = gex_per_strike(zero_dte_contracts, spot, rfr)`; `eye = eye_of_sauron(per_strike)`;
     `ctx = build_context(ticker, chain, spot, max_dte=2)` for flip + walls.
  4. `itm = rank_itm(dicts, spot, top)`. For each, look up contract-VWAP from the
     loaded state (`load_state`, key `f"{ticker}|{expiration}|{strike}|{option_type}"`,
     `vwap_of`); `crowd_status(mark, cvwap)`.
  5. `mp_lb = max_pain(itm, weight="volume")`; classic `mp_all = max_pain(all_dicts, weight="open_interest")`.
  6. `synth = synthesize(spot, mp_lb, eye, ctx.gamma_flip_level, itm)`.
  7. Render the four sections.

## Data flow

```
per underlying:
  fetch_option_chain -> spot ; select 0DTE
  gex_per_strike -> eye_of_sauron ; build_context -> flip + walls
  rank_itm (by volume) ; contract-VWAP from vwap_state.json (graceful if absent)
  max_pain(itm, volume-weighted) [+ classic max_pain(all, oi)]
  synthesize -> the 3:45 read
render: ITM shakeout board / max-pain / Eye+flip+walls / synthesis
```

## Error handling

- Chain fetch fails → underlying printed "unavailable", continue.
- No 0DTE (non-index day) → fallback to min dte with a note.
- `vwap_state.json` missing/corrupt → contract-VWAP `—`, crowd "unknown";
  max pain / Eye / ranking still render (they don't need history). Print a hint
  to run `leaderboard --watch` during the day for the crowd signal.
- Empty ITM set (deep OTM spot vs listed strikes) → "no ITM contracts", skip board.
- `gex_per_strike` empty / no negative node → Eye shows "none".
- ET via zoneinfo (pytz fallback). Read-only; market-hours (best ~3:45 ET).

## Testing (TDD)

Pure modules, synthetic inputs — no API:
- `test_maxpain.py`: `intrinsic_at` arithmetic (call/put intrinsic × weight);
  `max_pain` picks the min-intrinsic strike on a constructed set (e.g. calls below
  + puts above a center → pin near the volume centroid); tie-break determinism;
  weight="open_interest" path.
- `test_shakeout.py`: `itm_contracts` filter (calls<spot, puts>spot); `rank_itm`
  by volume with OI/strike tie-break and n-cap; `crowd_status` green/red/unknown;
  `eye_of_sauron` returns the most-negative strike and None on no-negative;
  `synthesize` returns a non-empty READ-prefixed string citing max_pain_lb and the eye.
- Run: `python3 -m pytest tests/domain/leaderboard -v`.

CLI is I/O glue; validated by parse+import check and a live ~3:45 ET run.

## Follow-ups (out of v1 scope)

- 1m/3m divergence + compression detectors (the separate build).
- Auto-run at 3:45 via schedule/cron.
- Historical backtest of shakeout/pin hit-rate.
- Single-name (Mag-7) coverage.
