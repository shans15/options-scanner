# 0DTE Entry + Discipline Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An on-demand pre-entry check for 0DTE trades that returns RED / YELLOW / GREEN with reasons — hard-blocking the user's discipline-rule violations (revenge trading, averaging down, late entries) and leaning on their personal edge-map.

**Architecture:** A pure, TDD'd verdict engine `domain/copilot/entry_gate.py` (Layer 1 hard discipline blocks + Layer 2 edge-map lean) fed by an I/O shell `scripts/odte_check.py` that gathers live intraday context, daily_tracker state, and the cached edge-map JSON.

**Tech Stack:** Python 3.9, pandas; reuses `domain.trades.edge_map` (`trend_at`/`alignment`/`time_bucket`), `scripts.daily_tracker` (`load_session`, `Session`), `data.sources.schwab_source.SchwabSource` + `data.sources.intraday_bars.fetch_intraday_history_5m_with_fallback`, `zoneinfo`.

## Global Constraints

- Python 3.9: `from __future__ import annotations`; `Dict`/`List`/`Optional` from typing, never `X | None` at runtime.
- The verdict engine (`entry_gate.py`) is PURE — no I/O, no clock, no network. `now_et` is passed in as an already-ET-localized `datetime`.
- Discipline (Layer 1) must work even with no edge-map and no market data — it depends only on `TrackerState` + `now_et`.
- Verdict thresholds (fixed, from the approved spec): GREEN if the `structure_alignment` bucket has `net_pnl > 0 AND win_rate >= 0.55 AND n >= 5`; soft-RED if `net_pnl < 0 AND win_rate < 0.5 AND n >= 5`; else YELLOW. Any Layer-1 hit → hard-block RED regardless of Layer 2.
- Only Layer-1 RED sets `hard_block=True` (requires `--override`). Layer-2 leak RED is `hard_block=False`.
- ET timezone via `from zoneinfo import ZoneInfo` (fallback `import pytz`), matching `data/sources/market_session.py`.
- edge-map JSON shape (verbatim): `edge_map["structure_alignment"]["P:WITH"] == {"n":int,"wins":int,"losses":int,"win_rate":float,"net_pnl":float,"avg_pnl":float}`.
- daily_tracker `Trade` fields: `action` ("open"/"close"), `option_type` ("call"/"put"), `strike` float, `ticker`, `pnl` (Optional, set on closes), `price`. `Session.open_positions` returns open `Trade`s with remaining contracts; `load_session(date)->Optional[Session]`.
- Run tests from repo root as `python3 -m pytest`. Use `python3` (no `python`). Ignore harmless NotOpenSSLWarning.

---

### Task 1: Pure verdict engine

**Files:**
- Create: `domain/copilot/__init__.py` (empty), `domain/copilot/entry_gate.py`
- Test: `tests/domain/copilot/__init__.py` (empty), `tests/domain/copilot/test_entry_gate.py`

**Interfaces:**
- Produces dataclasses `ProposedTrade(underlying: str, right: str, strike: float)` (`right` is "CALL"/"PUT"), `LiveContext(now_et: datetime, trend: str, alignment: str, time_bucket: str)`, `TrackerState(closed_loss_today: bool, adding_to_open_loser: bool)`, `Verdict(level: str, hard_block: bool, reasons: List[str])`.
- Produces `evaluate(trade: ProposedTrade, ctx: LiveContext, tracker: TrackerState, edge_map: Dict) -> Verdict`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/copilot/test_entry_gate.py
from datetime import datetime
from domain.copilot.entry_gate import (
    ProposedTrade, LiveContext, TrackerState, evaluate,
)

EDGE = {"structure_alignment": {
    "P:WITH":    {"n": 11, "wins": 9, "losses": 2, "win_rate": 0.8182, "net_pnl": 1071.0, "avg_pnl": 97.36},
    "P:COUNTER": {"n": 6,  "wins": 4, "losses": 2, "win_rate": 0.4,    "net_pnl": -480.0, "avg_pnl": -80.0},
    "C:WITH":    {"n": 11, "wins": 7, "losses": 4, "win_rate": 0.636,  "net_pnl": -245.0, "avg_pnl": -22.27},
}}

def _put(): return ProposedTrade("SPX", "PUT", 7375.0)
def _ctx(alignment="WITH", hour=10):
    return LiveContext(now_et=datetime(2026,7,28,hour,0), trend="DOWN",
                       alignment=alignment, time_bucket="MORNING")
def _clean(): return TrackerState(closed_loss_today=False, adding_to_open_loser=False)

def test_layer1_closed_loss_is_hard_block():
    v = evaluate(_put(), _ctx(), TrackerState(True, False), EDGE)
    assert v.level == "RED" and v.hard_block is True
    assert any("stop-after-loss" in r for r in v.reasons)

def test_layer1_averaging_down_is_hard_block():
    v = evaluate(_put(), _ctx(), TrackerState(False, True), EDGE)
    assert v.level == "RED" and v.hard_block is True
    assert any("averaging down" in r for r in v.reasons)

def test_layer1_after_2pm_is_hard_block():
    v = evaluate(_put(), _ctx(hour=14), _clean(), EDGE)
    assert v.level == "RED" and v.hard_block is True
    assert any("2:00 PM" in r for r in v.reasons)

def test_layer1_precedence_over_green_context():
    # P:WITH would be GREEN, but a hard block wins
    v = evaluate(_put(), _ctx(alignment="WITH"), TrackerState(True, False), EDGE)
    assert v.level == "RED" and v.hard_block is True

def test_layer2_green_on_proven_edge():
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), EDGE)
    assert v.level == "GREEN" and v.hard_block is False
    assert any("proven edge" in r for r in v.reasons)

def test_layer2_soft_red_on_proven_leak():
    v = evaluate(_put(), _ctx(alignment="COUNTER"), _clean(), EDGE)
    assert v.level == "RED" and v.hard_block is False   # soft — no override needed
    assert any("proven leak" in r.lower() for r in v.reasons)

def test_layer2_yellow_on_unknown_alignment():
    v = evaluate(_put(), _ctx(alignment="UNKNOWN"), _clean(), EDGE)
    assert v.level == "YELLOW" and v.hard_block is False

def test_layer2_yellow_on_thin_bucket():
    thin = {"structure_alignment": {"P:WITH": {"n": 2, "wins": 2, "losses": 0, "win_rate": 1.0, "net_pnl": 50.0, "avg_pnl": 25.0}}}
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), thin)
    assert v.level == "YELLOW"

def test_reasons_cite_numbers():
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), EDGE)
    assert any("11" in r for r in v.reasons)   # n cited
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/copilot/test_entry_gate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.copilot.entry_gate'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/copilot/entry_gate.py
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List

@dataclass
class ProposedTrade:
    underlying: str
    right: str          # "CALL" or "PUT"
    strike: float

@dataclass
class LiveContext:
    now_et: datetime    # already localized to America/New_York
    trend: str          # UP / DOWN / FLAT / UNKNOWN
    alignment: str      # WITH / COUNTER / UNKNOWN
    time_bucket: str    # MORNING / MIDDAY / AFTERNOON / UNKNOWN

@dataclass
class TrackerState:
    closed_loss_today: bool
    adding_to_open_loser: bool

@dataclass
class Verdict:
    level: str          # RED / YELLOW / GREEN
    hard_block: bool
    reasons: List[str] = field(default_factory=list)

def _sa_key(right: str, alignment: str) -> str:
    p = "C" if right == "CALL" else "P" if right == "PUT" else "EQ"
    return f"{p}:{alignment}"

def evaluate(trade: ProposedTrade, ctx: LiveContext, tracker: TrackerState,
             edge_map: Dict) -> Verdict:
    # ---- Layer 1: hard discipline blocks (any hit -> hard RED) ----
    hard: List[str] = []
    if tracker.closed_loss_today:
        hard.append("HARD BLOCK: you already closed a loss today — stop-after-loss (revenge-trade guard).")
    if tracker.adding_to_open_loser:
        hard.append("HARD BLOCK: this adds to an open position that's down — averaging down (the #1 killer).")
    if ctx.now_et.hour >= 14:
        hard.append(f"HARD BLOCK: it's {ctx.now_et.strftime('%H:%M')} ET — no new positions after 2:00 PM.")
    if hard:
        return Verdict("RED", True, hard)

    # ---- Layer 2: edge-map lean (advisory) ----
    key = _sa_key(trade.right, ctx.alignment)
    if ctx.alignment == "UNKNOWN":
        return Verdict("YELLOW", False,
                       [f"Context UNKNOWN ({key}) — too early for a trend read or thin data. Proceed with caution."])
    bucket = (edge_map or {}).get("structure_alignment", {}).get(key)
    n = bucket.get("n", 0) if bucket else 0
    if not bucket or n < 5:
        return Verdict("YELLOW", False,
                       [f"Thin history for {key} (n={n}) — not enough to call. Proceed with caution."])
    wr = bucket["win_rate"]; net = bucket["net_pnl"]; wins = bucket["wins"]
    if net > 0 and wr >= 0.55:
        return Verdict("GREEN", False,
                       [f"{key} is a proven edge for you: {wins}/{n} win ({wr:.0%}), net ${net:+.0f}."])
    if net < 0 and wr < 0.5:
        return Verdict("RED", False,
                       [f"STRONG DISCOURAGE: {key} is a proven leak: {wins}/{n} win ({wr:.0%}), "
                        f"net ${net:+.0f}. Not a hard block, but this is where you bleed."])
    return Verdict("YELLOW", False,
                   [f"{key} is mixed: {wins}/{n} win ({wr:.0%}), net ${net:+.0f}. No clear edge either way."])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/copilot/test_entry_gate.py -v`
Expected: PASS (9 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/copilot/__init__.py domain/copilot/entry_gate.py tests/domain/copilot/__init__.py tests/domain/copilot/test_entry_gate.py
git commit -m "feat(copilot): pure 0DTE entry-gate verdict engine (discipline + edge-map)"
```

---

### Task 2: CLI shell `odte_check.py`

**Files:**
- Create: `scripts/odte_check.py`
- Test: none (I/O glue; validated by parse+import check and a controller live run during market hours).

**Interfaces:**
- Consumes: `domain.copilot.entry_gate.{ProposedTrade,LiveContext,TrackerState,evaluate}`; `domain.trades.edge_map.{trend_at,alignment,time_bucket}`; `scripts.daily_tracker.load_session`; `data.sources.schwab_source.SchwabSource`; `data.sources.intraday_bars.fetch_intraday_history_5m_with_fallback`.
- Behavior: `python3 -m scripts.odte_check (--put|--call) --strike FLOAT [--underlying SPX] [--edge-map PATH] [--session PATH] [--override]`.

**Derivations (spec'd):**
- `now_et` = `datetime.now(ZoneInfo("America/New_York"))`.
- Live series: map underlying via the same `_PRICE_TICKER` idea (`SPX`/`SPXW` → `$SPX`); `df = fetch_intraday_history_5m_with_fallback(SchwabSource(), price_ticker, days=5)`; filter to today's rows (tz-aware UTC index → `tz_convert(None).normalize()` == today's date); `close` series. If empty → series None.
- `now_utc_iso` = `datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")` (feeds `trend_at`/`time_bucket`).
- `trend` = `trend_at(now_utc_iso, series)` if series is not None else "UNKNOWN"; `align` = `alignment(right, trend)`; `tbucket` = `time_bucket(now_utc_iso)`.
- `closed_loss_today` = session is not None and `any(t.pnl is not None and t.pnl < 0 for t in session.trades if t.action == "close")`.
- `adding_to_open_loser` (v1 conservative, matching the spec fallback): session is not None and any open position matches the proposed contract: `o.ticker.upper()==underlying.upper() and o.option_type.upper()==right and abs(o.strike-strike) < 1e-6` for `o in session.open_positions`. (Live-mark refinement is a follow-up.)

- [ ] **Step 1: Write the CLI**

```python
# scripts/odte_check.py
"""On-demand 0DTE entry + discipline gate.

Usage:
    python3 -m scripts.odte_check --put --strike 7375
    python3 -m scripts.odte_check --call --strike 7450 --underlying SPX
    python3 -m scripts.odte_check --put --strike 7375 --override   # bypass a hard block (logged)
"""
from __future__ import annotations
import argparse
import json
import sys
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
except ImportError:  # py<3.9 safety / missing tzdata
    import pytz
    _ET = pytz.timezone("America/New_York")

import pandas as pd

from domain.copilot.entry_gate import ProposedTrade, LiveContext, TrackerState, evaluate
from domain.trades.edge_map import trend_at, alignment, time_bucket
from scripts.daily_tracker import load_session

_PRICE_TICKER = {"SPX": "$SPX", "SPXW": "$SPX", "NDX": "$NDX", "NDXP": "$NDX",
                 "RUT": "$RUT", "VIX": "$VIX"}

_COLOR = {"RED": "\033[91m", "YELLOW": "\033[93m", "GREEN": "\033[92m"}
_RESET = "\033[0m"


def _today_session_close(underlying: str):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    ticker = _PRICE_TICKER.get(underlying.upper(), underlying)
    try:
        df = fetch_intraday_history_5m_with_fallback(SchwabSource(), ticker, days=5)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    idx = df.index
    dates = idx.tz_convert(None).normalize() if getattr(idx, "tz", None) is not None else idx.normalize()
    today = pd.Timestamp(datetime.now(_ET).date())
    col = "close" if "close" in df.columns else df.columns[-1]
    sub = df[dates == today][col]
    return sub if len(sub) >= 2 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    side = ap.add_mutually_exclusive_group(required=True)
    side.add_argument("--put", action="store_true")
    side.add_argument("--call", action="store_true")
    ap.add_argument("--strike", type=float, required=True)
    ap.add_argument("--underlying", default="SPX")
    ap.add_argument("--edge-map", default="output/trades/edgemap30.json")
    ap.add_argument("--session", default=None)
    ap.add_argument("--override", action="store_true")
    args = ap.parse_args()

    right = "PUT" if args.put else "CALL"
    trade = ProposedTrade(args.underlying.upper(), right, args.strike)

    # --- live context ---
    now_et = datetime.now(_ET)
    series = _today_session_close(args.underlying)
    now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")
    trend = trend_at(now_utc_iso, series) if series is not None else "UNKNOWN"
    ctx = LiveContext(now_et=now_et, trend=trend,
                      alignment=alignment(right, trend), time_bucket=time_bucket(now_utc_iso))

    # --- tracker state ---
    session = None
    if args.session:
        try:
            session = _load_session_file(args.session)
        except Exception:
            session = None
    else:
        session = load_session()
    closed_loss = bool(session and any(
        t.pnl is not None and t.pnl < 0 for t in session.trades if t.action == "close"))
    adding = bool(session and any(
        o.ticker.upper() == trade.underlying and o.option_type.upper() == right
        and abs(o.strike - args.strike) < 1e-6 for o in session.open_positions))
    tracker = TrackerState(closed_loss_today=closed_loss, adding_to_open_loser=adding)

    # --- edge map ---
    edge_map = {}
    emp = Path(args.edge_map)
    if emp.exists():
        edge_map = json.loads(emp.read_text()).get("edge_map", {})
    else:
        print(f"(no edge-map at {emp} — Layer-2 skipped; run trade_analysis --edge-map)")

    verdict = evaluate(trade, ctx, tracker, edge_map)

    color = _COLOR.get(verdict.level, "")
    print(f"\n{color}=== {verdict.level}{' (HARD BLOCK)' if verdict.hard_block else ''} ==={_RESET}")
    print(f"trade: {right} {args.underlying.upper()} {args.strike:g}  |  "
          f"trend={ctx.trend} alignment={ctx.alignment} time={ctx.time_bucket} now={now_et:%H:%M} ET")
    for r in verdict.reasons:
        print(f"  • {r}")

    if verdict.hard_block and not args.override:
        print(f"\n{_COLOR['RED']}BLOCKED. Re-run with --override to consciously bypass (it will be logged).{_RESET}")
        return 2
    if verdict.hard_block and args.override:
        _log_override(session, trade, verdict, now_et)
        print(f"\n{_COLOR['YELLOW']}OVERRIDE logged. You are bypassing a hard rule — own it.{_RESET}")
    return 0


def _load_session_file(path: str):
    from scripts.daily_tracker import Session
    return Session.from_dict(json.loads(Path(path).read_text()))


def _log_override(session, trade, verdict, now_et) -> None:
    rec = {"ts": now_et.isoformat(), "trade": f"{trade.right} {trade.underlying} {trade.strike:g}",
           "reasons": verdict.reasons}
    outp = Path("output/daily_tracker/overrides.jsonl")
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify it imports/parses**

Run: `python3 -c "import ast; ast.parse(open('scripts/odte_check.py').read()); print('parse ok')"`
Then: `python3 -c "import scripts.odte_check; print('import ok')"`
Expected: `parse ok` then `import ok`.

- [ ] **Step 3: Offline smoke test (no market data needed — Layer 1 must still work)**

Run (a hard block via a stubbed session is validated live by the controller; here just confirm the discipline path is reachable without market data):
`python3 -m scripts.odte_check --put --strike 7375 --edge-map /nonexistent.json` — expect it to print a verdict (YELLOW/…); it must NOT crash when the edge-map and market data are absent.
Expected: prints a verdict block and the "no edge-map" note; exit 0.

- [ ] **Step 4: Commit**

```bash
git add scripts/odte_check.py
git commit -m "feat(copilot): odte_check CLI — live context + discipline gate + override logging"
```

---

## Post-implementation validation (run once, not a code task)

- [ ] Full copilot suite: `python3 -m pytest tests/domain/copilot -v` — all pass.
- [ ] Regression: `python3 -m pytest tests/domain/trades tests/domain/copilot -q` — green.
- [ ] Live run during market hours: `python3 -m scripts.odte_check --put --strike <near-money>` and `--call --strike <near-money>` — confirm the verdict reflects the live trend/alignment and the edge-map buckets, and that a hard block (simulate by having a closed-loss session for today) returns RED + requires `--override`.

## Follow-ups (out of v1 scope)

- Layer 3: GEX/VWAP gamma-wall structure as a verdict modifier.
- Refine `adding_to_open_loser` with the live option mark (only flag when the open contract is actually down) instead of the conservative any-match.
- Surface 2 (morning game-plan) and Surface 3 (position management/exit).
- Auto-refresh the edge-map on a schedule so the gate always reads current stats.
