# Morning Game-Plan Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A one-command morning readout that classifies each watchlist underlying (indices + Mag-7) by spot-vs-VWAP and 5-min trend, then lists near-money option candidates with the same gate verdict `odte_check` gives — puts-with-trend surfaced as the edge, calls flagged as the leak, plus the index gamma flip.

**Architecture:** A pure TDD'd `domain/copilot/game_plan.py` (classify / strike-selection / notes) driven by a `scripts/morning_plan.py` CLI that fetches chains, computes VWAP + trend, evaluates candidates through the existing `entry_gate`, and renders a grouped readout.

**Tech Stack:** Python 3.9; reuses `scripts.leaderboard` (INDICES/MAG7/coming_friday/_select_expiry), `domain.copilot.entry_gate`, `domain.trades.edge_map`, `domain.mr.vwap.compute_vwap`, `domain.gex.compute.build_context`, `data.fallback.fetch_with_fallback`, `data.sources.intraday_bars.fetch_intraday_history_5m_with_fallback`, `zoneinfo`.

## Global Constraints

- Python 3.9: `from __future__ import annotations`; `Dict`/`List`/`Optional` from typing, never `X | None` at runtime.
- `game_plan.py` is PURE — no I/O, no clock, no network.
- classify rule: **PUT** if `vwap is not None and spot < vwap and trend == "DOWN"`; **CALL** if `vwap is not None and spot > vwap and trend == "UP"`; else **NEUTRAL**.
- `near_money_strikes(contracts, spot, right, n=3)`: filter to `option_type == ("put" if right=="PUT" else "call")`, sort by `abs(strike − spot)`, first `n`.
- Output groups in order: EDGE (PUT) → LEAK (CALL) → NEUTRAL (names only). Each candidate shows the `entry_gate.evaluate` verdict level. Index gamma-flip line only (single names omit it).
- Reuse (import, do not duplicate): `from scripts.leaderboard import INDICES, MAG7, coming_friday, _select_expiry`.
- Candidate verdict via `entry_gate.evaluate(ProposedTrade(ticker, right, strike), LiveContext(now_et, trend, alignment(right, trend), time_bucket(now_utc_iso)), TrackerState(False, False), edge_map)`.
- edge-map JSON default `output/trades/edgemap30.json` (key `edge_map`); missing → `{}` (gate degrades to YELLOW).
- Index flip via `build_context(ticker, chain, spot, max_dte=2).gamma_flip_level` (wrap in try/except).
- ET via `from zoneinfo import ZoneInfo` (fallback pytz).
- Run tests from repo root as `python3 -m pytest`. Use `python3` (no `python`). Ignore harmless NotOpenSSLWarning.

---

### Task 1: Pure game-plan logic

**Files:**
- Create: `domain/copilot/game_plan.py`
- Test: `tests/domain/copilot/test_game_plan.py`

**Interfaces:**
- Produces: `classify(trend: str, spot: float, vwap: Optional[float]) -> str` ("PUT"/"CALL"/"NEUTRAL").
- Produces: `near_money_strikes(contracts: List[dict], spot: float, right: str, n: int = 3) -> List[dict]`.
- Produces: `edge_note(right: str) -> str`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/copilot/test_game_plan.py
from domain.copilot.game_plan import classify, near_money_strikes, edge_note

def test_classify_put_below_vwap_downtrend():
    assert classify("DOWN", 99.0, 100.0) == "PUT"

def test_classify_call_above_vwap_uptrend():
    assert classify("UP", 101.0, 100.0) == "CALL"

def test_classify_disagree_below_but_uptrend_is_neutral():
    assert classify("UP", 99.0, 100.0) == "NEUTRAL"

def test_classify_disagree_above_but_downtrend_is_neutral():
    assert classify("DOWN", 101.0, 100.0) == "NEUTRAL"

def test_classify_flat_is_neutral():
    assert classify("FLAT", 99.0, 100.0) == "NEUTRAL"

def test_classify_unknown_trend_is_neutral():
    assert classify("UNKNOWN", 99.0, 100.0) == "NEUTRAL"

def test_classify_no_vwap_is_neutral():
    assert classify("DOWN", 99.0, None) == "NEUTRAL"

def test_near_money_strikes_picks_nearest_on_side():
    cs = [{"strike": 90, "option_type": "put"}, {"strike": 99, "option_type": "put"},
          {"strike": 101, "option_type": "put"}, {"strike": 120, "option_type": "put"},
          {"strike": 100, "option_type": "call"}]  # call filtered out for PUT
    got = near_money_strikes(cs, spot=100.0, right="PUT", n=3)
    assert [c["strike"] for c in got] == [99, 101, 90]
    assert all(c["option_type"] == "put" for c in got)

def test_near_money_strikes_call_side_and_n_over_len():
    cs = [{"strike": 100, "option_type": "call"}, {"strike": 105, "option_type": "call"}]
    got = near_money_strikes(cs, spot=100.0, right="CALL", n=6)
    assert [c["strike"] for c in got] == [100, 105]

def test_edge_note_strings():
    assert "EDGE" in edge_note("PUT")
    assert "LEAK" in edge_note("CALL")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/copilot/test_game_plan.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.copilot.game_plan'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/copilot/game_plan.py
from __future__ import annotations
from typing import List, Optional

def classify(trend: str, spot: float, vwap: Optional[float]) -> str:
    if vwap is None:
        return "NEUTRAL"
    if spot < vwap and trend == "DOWN":
        return "PUT"
    if spot > vwap and trend == "UP":
        return "CALL"
    return "NEUTRAL"

def near_money_strikes(contracts: List[dict], spot: float, right: str, n: int = 3) -> List[dict]:
    want = "put" if right == "PUT" else "call"
    side = [c for c in contracts if c.get("option_type") == want]
    return sorted(side, key=lambda c: abs(float(c.get("strike", 0.0)) - spot))[:n]

def edge_note(right: str) -> str:
    if right == "PUT":
        return "EDGE (puts-with-trend, your 82% lane)"
    if right == "CALL":
        return "LEAK (calls — your documented bleed, caution)"
    return ""
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/copilot/test_game_plan.py -v`
Expected: PASS (10 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/copilot/game_plan.py tests/domain/copilot/test_game_plan.py
git commit -m "feat(copilot): pure game-plan logic (classify/near-money/notes)"
```

---

### Task 2: Morning game-plan CLI

**Files:**
- Create: `scripts/morning_plan.py`
- Test: none (I/O glue; validated by parse+import check and a live market-hours run).

**Interfaces:**
- Consumes: `domain.copilot.game_plan.{classify,near_money_strikes,edge_note}`; `domain.copilot.entry_gate.{ProposedTrade,LiveContext,TrackerState,evaluate}`; `domain.trades.edge_map.{trend_at,alignment,time_bucket}`; `domain.mr.vwap.compute_vwap`; `scripts.leaderboard.{INDICES,MAG7,coming_friday,_select_expiry}`; `data.fallback.fetch_with_fallback`; `data.sources.factory.default_sources`; `data.sources.schwab_source.SchwabSource`; `data.sources.intraday_bars.fetch_intraday_history_5m_with_fallback`; `domain.gex.compute.build_context`.
- Behavior: `python3 -m scripts.morning_plan [--group all|indices|mag7] [--strikes 3] [--edge-map PATH]`.

- [ ] **Step 1: Write the CLI**

```python
# scripts/morning_plan.py
"""Morning game-plan — co-pilot surface 2.

Across the watchlist (indices + Mag-7), classify each underlying by spot-vs-VWAP
and 5-min trend, then list near-money option candidates with the entry-gate
verdict: puts-with-trend as your edge, calls flagged as your leak, plus the
index gamma flip. Read-only; no orders.

Usage:
    python3 -m scripts.morning_plan
    python3 -m scripts.morning_plan --group mag7 --strikes 3
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

try:
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo("America/New_York")
except ImportError:
    import pytz
    _ET = pytz.timezone("America/New_York")

import pandas as pd

from data.fallback import fetch_with_fallback
from data.sources.factory import default_sources
from domain.mr.vwap import compute_vwap
from domain.trades.edge_map import trend_at, alignment, time_bucket
from domain.copilot.game_plan import classify, near_money_strikes, edge_note
from domain.copilot.entry_gate import ProposedTrade, LiveContext, TrackerState, evaluate
from scripts.leaderboard import INDICES, MAG7, coming_friday, _select_expiry

_REPO_ROOT = Path(__file__).resolve().parents[1]
_G = "\033[92m"; _Y = "\033[93m"; _R = "\033[91m"; _RESET = "\033[0m"
_LEVEL_COLOR = {"GREEN": _G, "YELLOW": _Y, "RED": _R}


def _vwap_and_trend(ticker, now_utc_iso):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    try:
        df = fetch_intraday_history_5m_with_fallback(SchwabSource(), ticker, days=5)
    except Exception:
        return None, "UNKNOWN"
    if df is None or len(df) == 0:
        return None, "UNKNOWN"
    idx = df.index
    dates = idx.tz_convert(None).normalize() if getattr(idx, "tz", None) is not None else idx.normalize()
    today = pd.Timestamp(datetime.now(_ET).date())
    day = df[dates == today]
    if len(day) == 0:
        return None, "UNKNOWN"
    vwap = compute_vwap(day)
    close = day["close"] if "close" in day.columns else day.iloc[:, -1]
    trend = trend_at(now_utc_iso, close)
    return vwap, trend


def _index_flip(ticker, chain, spot):
    try:
        from domain.gex.compute import build_context
        return build_context(ticker, chain, spot, max_dte=2).gamma_flip_level
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["all", "indices", "mag7"], default="all")
    ap.add_argument("--strikes", type=int, default=3)
    ap.add_argument("--edge-map", default=str(_REPO_ROOT / "output/trades/edgemap30.json"))
    args = ap.parse_args()

    tickers = []
    if args.group in ("all", "indices"):
        tickers += [(t, True) for t in INDICES]
    if args.group in ("all", "mag7"):
        tickers += [(t, False) for t in MAG7]

    edge_map = {}
    emp = Path(args.edge_map)
    if emp.exists():
        edge_map = json.loads(emp.read_text()).get("edge_map", {})

    sources = default_sources()
    now_et = datetime.now(_ET)
    now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")
    tb = time_bucket(now_utc_iso)
    fri = coming_friday(now_et.date())

    edge_rows, leak_rows, neutral, flips = [], [], [], []
    below = above = 0

    for ticker, is_index in tickers:
        try:
            chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)
        except Exception:
            neutral.append(f"{ticker} (data unavailable)")
            continue
        if not chain:
            neutral.append(f"{ticker} (empty chain)")
            continue
        spot = chain[0].spot_price
        vwap, trend = _vwap_and_trend(ticker, now_utc_iso)
        if vwap is not None:
            below += int(spot < vwap); above += int(spot > vwap)
        direction = classify(trend, spot, vwap)

        if is_index:
            fl = _index_flip(ticker, chain, spot)
            if fl is not None:
                side = "below" if spot < fl else "above"
                flips.append(f"{ticker} {fl:,.0f} (spot {side})")

        if direction == "NEUTRAL":
            vtxt = f"{((spot-vwap)/vwap*100):+.2f}%" if vwap else "VWAP —"
            neutral.append(f"{ticker} (spot ${spot:.2f} {vtxt} trend {trend})")
            continue

        selected = _select_expiry(chain, is_index, fri)
        cdicts = [{"strike": c.strike, "option_type": c.option_type, "bid": c.bid,
                   "ask": c.ask, "volume": c.volume, "open_interest": c.open_interest}
                  for c in selected]
        cands = near_money_strikes(cdicts, spot, direction, args.strikes)
        rel = (spot - vwap) / vwap * 100 if vwap else 0.0
        rows = []
        for c in cands:
            v = evaluate(ProposedTrade(ticker, direction, c["strike"]),
                         LiveContext(now_et, trend, alignment(direction, trend), tb),
                         TrackerState(False, False), edge_map)
            mark = (c["bid"] + c["ask"]) / 2.0
            rows.append({"strike": c["strike"], "mark": mark, "vol": c["volume"],
                         "oi": c["open_interest"], "level": v.level})
        entry = {"ticker": ticker, "spot": spot, "vwap": vwap, "rel": rel,
                 "trend": trend, "right": direction, "rows": rows}
        (edge_rows if direction == "PUT" else leak_rows).append(entry)

    edge_rows.sort(key=lambda e: e["rel"])            # most-below-VWAP first
    leak_rows.sort(key=lambda e: -e["rel"])           # most-above first

    print(f"\n===== MORNING GAME PLAN — {now_et:%H:%M} ET  |  posture: {below} below VWAP / {above} above =====")

    def _emit(title, group):
        print(f"\n{title}")
        if not group:
            print("  (none)")
            return
        for e in group:
            pc = "P" if e["right"] == "PUT" else "C"
            vtxt = f"{e['vwap']:.2f}" if e["vwap"] is not None else "—"
            rel = "below" if e["right"] == "PUT" else "above"
            print(f"  {e['ticker']}  ${e['spot']:.2f}  {rel} VWAP {vtxt} ({e['rel']:+.2f}%)  trend {e['trend']}   [{edge_note(e['right'])}]")
            for r in e["rows"]:
                col = _LEVEL_COLOR.get(r["level"], "")
                print(f"     {r['strike']:>8.1f}{pc}  {col}{r['level']:<6}{_RESET} mark {r['mark']:>6.2f}  vol {r['vol']:>7}  oi {r['oi']:>7}")

    _emit(f"{_G}EDGE — PUTS WITH TREND (your lane){_RESET}", edge_rows)
    _emit(f"{_Y}LEAK — CALLS (above VWAP — caution, your bleed){_RESET}", leak_rows)
    print(f"\n{_RESET}NEUTRAL / STAND DOWN (trend vs VWAP disagree, or trend forming)")
    print("  " + (", ".join(neutral) if neutral else "(none)"))
    if flips:
        print(f"\nINDEX GAMMA FLIP:  " + " · ".join(flips))
    if tb == "UNKNOWN" or any(e["trend"] == "UNKNOWN" for e in edge_rows + leak_rows):
        print("\n(note: trend needs ~35 min of bars — early-open reads may be UNKNOWN/forming)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify it imports/parses**

Run: `python3 -c "import ast; ast.parse(open('scripts/morning_plan.py').read()); print('parse ok')"`
Then: `python3 -c "import scripts.morning_plan; print('import ok')"`
Expected: `parse ok` then `import ok`.

- [ ] **Step 3: Commit**

```bash
git add scripts/morning_plan.py
git commit -m "feat(copilot): morning game-plan CLI (surface 2)"
```

---

## Post-implementation validation (run once, not a code task)

- [ ] `python3 -m pytest tests/domain/copilot/test_game_plan.py -v` — 10 pass.
- [ ] Regression: `python3 -m pytest tests/domain/copilot -q` — green (entry_gate + game_plan).
- [ ] Parse+import checks in Task 2 Step 2 pass.
- [ ] Live market-hours run (ideally ~10:00-10:30 ET): `python3 -m scripts.morning_plan --group all` — confirm below-VWAP downtrend names appear under EDGE with put candidates + gate verdicts, above-VWAP uptrend names under LEAK with call candidates, the rest under NEUTRAL, and an INDEX GAMMA FLIP line for the indices.

## Follow-ups (out of v1 scope)

- Load the `daily_tracker` session so the plan honors already-lost / after-2PM like `odte_check` (v1 uses a clean TrackerState).
- Shared near-money band filter with the leaderboard.
- Cron/notify auto-run at the open.
