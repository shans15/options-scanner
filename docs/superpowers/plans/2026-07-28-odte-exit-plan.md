# 0DTE Exit Plan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An on-demand check over the user's live open positions that emits CUT / TAKE / HOLD per position — aggressive on losers (hard stop, trend-reversal, theta-time), patient on winners (trailing stop) — to fix the cut-winners-early / let-losers-run leak.

**Architecture:** Two pure TDD'd modules — `domain/copilot/exit_gate.py` (verdict logic) and `domain/copilot/trail_state.py` (peak tracking) — fed by an I/O shell `scripts/odte_exit.py` that reads live positions read-only via `SchwabAccounts.positions()`, computes unrealized P&L, resolves live trend, and persists per-position peaks.

**Tech Stack:** Python 3.9; reuses `domain.trades.fills.parse_occ`, `domain.trades.edge_map.trend_at`, the `_PRICE_TICKER`/`_today_session_close` pattern from `scripts/odte_check.py`, `data.sources.schwab_accounts.SchwabAccounts`, `zoneinfo`.

## Global Constraints

- Python 3.9: `from __future__ import annotations`; `Dict`/`List`/`Optional` from typing, never `X | None` at runtime.
- Pure modules (`exit_gate.py`, `trail_state.py`) do NO I/O, NO clock, NO network — `now_et` and `trend` are passed in.
- Params (defaults, overridable via CLI): `stop_pct=0.50`, `theta_hour=14`, `trail_pct=0.30`.
- Exit rules (verbatim from spec):
  - Loser (`unrealized_usd < 0`) → CUT if ANY: `unrealized_pct <= -stop_pct`; OR against-tape (a "wants-up" position [right in CALL/EQUITY] while `trend=="DOWN"`, or a "wants-down" position [right=="PUT"] while `trend=="UP"`); OR (right in CALL/PUT AND `now_et.hour >= theta_hour`). UNKNOWN/FLAT trend never trips trend-reversal. Equity never trips theta-time. Else HOLD (watch).
  - Winner (`unrealized_usd > 0`) → TAKE if `peak_pct > 0 AND unrealized_pct <= peak_pct*(1-trail_pct)`; else HOLD.
  - `unrealized_usd == 0` → HOLD.
- `unrealized_pct = longOpenProfitLoss / cost_basis`, `cost_basis = averagePrice * longQuantity * (100 if option else 1)`; guard `cost_basis == 0 → unrealized_pct = 0.0`.
- Read-only: the CLI only calls `SchwabAccounts().positions()` (GET). No mutation.
- ET via `from zoneinfo import ZoneInfo` (fallback `import pytz`), matching `scripts/odte_check.py`.
- Run tests from repo root as `python3 -m pytest`. Use `python3` (no `python`). Ignore harmless NotOpenSSLWarning.

---

### Task 1: Peak-tracking helpers

**Files:**
- Create: `domain/copilot/trail_state.py`
- Test: `tests/domain/copilot/test_trail_state.py`

**Interfaces:**
- Produces: `update_peak(prev_peak: Optional[float], current_pct: float) -> float`; `load_peaks(raw: dict) -> Dict[str, float]`; `dump_peaks(peaks: Dict[str, float]) -> dict`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/copilot/test_trail_state.py
from domain.copilot.trail_state import update_peak, load_peaks, dump_peaks

def test_update_peak_first_seen_is_current():
    assert update_peak(None, 0.5) == 0.5

def test_update_peak_keeps_higher():
    assert update_peak(1.0, 0.6) == 1.0

def test_update_peak_rises_to_new_high():
    assert update_peak(0.3, 0.7) == 0.7

def test_load_dump_round_trip():
    raw = {"SPXW  260728P07400000": 0.8, "NFLX  260821C00074000": -0.1}
    peaks = load_peaks(raw)
    assert peaks["NFLX  260821C00074000"] == -0.1
    assert dump_peaks(peaks) == {"SPXW  260728P07400000": 0.8, "NFLX  260821C00074000": -0.1}

def test_load_peaks_handles_empty():
    assert load_peaks({}) == {}
    assert load_peaks(None) == {}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/copilot/test_trail_state.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.copilot.trail_state'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/copilot/trail_state.py
from __future__ import annotations
from typing import Dict, Optional

def update_peak(prev_peak: Optional[float], current_pct: float) -> float:
    if prev_peak is None:
        return current_pct
    return max(prev_peak, current_pct)

def load_peaks(raw: dict) -> Dict[str, float]:
    return {str(k): float(v) for k, v in (raw or {}).items()}

def dump_peaks(peaks: Dict[str, float]) -> dict:
    return {str(k): float(v) for k, v in peaks.items()}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/copilot/test_trail_state.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/copilot/trail_state.py tests/domain/copilot/test_trail_state.py
git commit -m "feat(copilot): pure peak-tracking helpers for trailing stop"
```

---

### Task 2: Exit verdict engine

**Files:**
- Create: `domain/copilot/exit_gate.py`
- Test: `tests/domain/copilot/test_exit_gate.py`

**Interfaces:**
- Produces dataclasses `OpenPosition(symbol: str, underlying: str, right: str, qty: float, unrealized_usd: float, unrealized_pct: float, peak_pct: float)` (`right` is "CALL"/"PUT"/"EQUITY"), `ExitContext(now_et: datetime, trend: str)`, `ExitParams(stop_pct=0.50, theta_hour=14, trail_pct=0.30)`, `ExitVerdict(action: str, reasons: List[str])` (`action` is "CUT"/"TAKE"/"HOLD").
- Produces: `evaluate_exit(pos: OpenPosition, ctx: ExitContext, params: ExitParams) -> ExitVerdict`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/copilot/test_exit_gate.py
from datetime import datetime
from domain.copilot.exit_gate import (
    OpenPosition, ExitContext, ExitParams, evaluate_exit,
)

P = ExitParams()

def _pos(right="PUT", usd=-100.0, pct=-0.30, peak=0.0):
    return OpenPosition("SPXW  260728P07400000", "SPXW", right, 1.0, usd, pct, peak)

def _ctx(trend="FLAT", hour=11):
    return ExitContext(now_et=datetime(2026,7,28,hour,0), trend=trend)

def test_loser_hard_stop_cut():
    v = evaluate_exit(_pos(usd=-100, pct=-0.50), _ctx(), P)
    assert v.action == "CUT" and any("hard stop" in r for r in v.reasons)

def test_loser_above_stop_before_trigger_holds():
    v = evaluate_exit(_pos(usd=-100, pct=-0.49), _ctx(trend="FLAT", hour=11), P)
    assert v.action == "HOLD" and any("Watch" in r for r in v.reasons)

def test_loser_put_against_up_tape_cut():
    v = evaluate_exit(_pos(right="PUT", usd=-50, pct=-0.20), _ctx(trend="UP"), P)
    assert v.action == "CUT" and any("trend-reversal" in r for r in v.reasons)

def test_loser_call_against_down_tape_cut():
    v = evaluate_exit(_pos(right="CALL", usd=-50, pct=-0.20), _ctx(trend="DOWN"), P)
    assert v.action == "CUT"

def test_loser_call_with_up_tape_not_reversal():
    v = evaluate_exit(_pos(right="CALL", usd=-50, pct=-0.20), _ctx(trend="UP", hour=11), P)
    assert v.action == "HOLD"

def test_loser_theta_time_cut_options_only():
    v = evaluate_exit(_pos(right="PUT", usd=-50, pct=-0.20), _ctx(trend="FLAT", hour=14), P)
    assert v.action == "CUT" and any("theta-time" in r for r in v.reasons)

def test_equity_loser_no_theta_cut():
    v = evaluate_exit(_pos(right="EQUITY", usd=-50, pct=-0.20), _ctx(trend="FLAT", hour=15), P)
    assert v.action == "HOLD"

def test_equity_loser_against_down_tape_cut():
    v = evaluate_exit(_pos(right="EQUITY", usd=-50, pct=-0.20), _ctx(trend="DOWN", hour=11), P)
    assert v.action == "CUT"

def test_unknown_trend_no_reversal():
    v = evaluate_exit(_pos(right="PUT", usd=-50, pct=-0.20), _ctx(trend="UNKNOWN", hour=11), P)
    assert v.action == "HOLD"

def test_winner_trailing_take():
    v = evaluate_exit(_pos(right="PUT", usd=100, pct=0.69, peak=1.0), _ctx(), P)
    assert v.action == "TAKE" and any("trailing stop" in r for r in v.reasons)

def test_winner_still_running_holds():
    v = evaluate_exit(_pos(right="PUT", usd=100, pct=0.80, peak=1.0), _ctx(), P)
    assert v.action == "HOLD" and any("run" in r for r in v.reasons)

def test_flat_holds():
    v = evaluate_exit(_pos(usd=0.0, pct=0.0), _ctx(), P)
    assert v.action == "HOLD"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/copilot/test_exit_gate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.copilot.exit_gate'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/copilot/exit_gate.py
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import List

@dataclass
class OpenPosition:
    symbol: str
    underlying: str
    right: str          # CALL / PUT / EQUITY
    qty: float
    unrealized_usd: float
    unrealized_pct: float
    peak_pct: float

@dataclass
class ExitContext:
    now_et: datetime
    trend: str          # UP / DOWN / FLAT / UNKNOWN

@dataclass
class ExitParams:
    stop_pct: float = 0.50
    theta_hour: int = 14
    trail_pct: float = 0.30

@dataclass
class ExitVerdict:
    action: str         # CUT / TAKE / HOLD
    reasons: List[str] = field(default_factory=list)

def _wants_up(right: str) -> bool:
    return right in ("CALL", "EQUITY")

def evaluate_exit(pos: OpenPosition, ctx: ExitContext, params: ExitParams) -> ExitVerdict:
    if pos.unrealized_usd == 0:
        return ExitVerdict("HOLD", ["Flat — no action."])

    if pos.unrealized_usd < 0:
        reasons: List[str] = []
        if pos.unrealized_pct <= -params.stop_pct:
            reasons.append(f"CUT: down {pos.unrealized_pct:.0%} — past the -{params.stop_pct:.0%} hard stop.")
        against = (_wants_up(pos.right) and ctx.trend == "DOWN") or (pos.right == "PUT" and ctx.trend == "UP")
        if against:
            reasons.append(f"CUT: position is against the tape (trend {ctx.trend}) — trend-reversal.")
        if pos.right in ("CALL", "PUT") and ctx.now_et.hour >= params.theta_hour:
            reasons.append(f"CUT: it's {ctx.now_et:%H:%M} ET and still red — theta-time cut.")
        if reasons:
            return ExitVerdict("CUT", reasons)
        return ExitVerdict("HOLD", [
            f"Watch: down {pos.unrealized_pct:.0%} (stop -{params.stop_pct:.0%}), "
            f"trend {ctx.trend}, {ctx.now_et:%H:%M} ET — no trigger yet."])

    # winner
    if pos.peak_pct > 0 and pos.unrealized_pct <= pos.peak_pct * (1 - params.trail_pct):
        return ExitVerdict("TAKE", [
            f"TAKE: up {pos.unrealized_pct:.0%}, gave back >{params.trail_pct:.0%} from peak "
            f"{pos.peak_pct:.0%} — trailing stop."])
    return ExitVerdict("HOLD", [
        f"Let it run: up {pos.unrealized_pct:.0%} (peak {pos.peak_pct:.0%}) — your winners go further."])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/copilot/test_exit_gate.py -v`
Expected: PASS (12 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/copilot/exit_gate.py tests/domain/copilot/test_exit_gate.py
git commit -m "feat(copilot): pure exit verdict engine (blend-cut losers, trail winners)"
```

---

### Task 3: CLI shell `odte_exit.py`

**Files:**
- Create: `scripts/odte_exit.py`
- Test: none (I/O glue; validated by parse+import check and a controller live run — read-only positions).

**Interfaces:**
- Consumes: `domain.copilot.exit_gate.{OpenPosition,ExitContext,ExitParams,evaluate_exit}`; `domain.copilot.trail_state.{update_peak,load_peaks,dump_peaks}`; `domain.trades.fills.parse_occ`; `domain.trades.edge_map.trend_at`; `data.sources.schwab_accounts.SchwabAccounts`; `data.sources.schwab_source.SchwabSource`; `data.sources.intraday_bars.fetch_intraday_history_5m_with_fallback`.
- Behavior: `python3 -m scripts.odte_exit [--stop-pct 0.50] [--theta-hour 14] [--trail-pct 0.30] [--state PATH]`.

**Derivations (spec'd):**
- Positions: `SchwabAccounts().positions()`; list at `d.get("securitiesAccount", d).get("positions", [])`.
- Per position: `inst = p["instrument"]`; `occ = parse_occ(inst.get("symbol",""))`; `right = occ.put_call if occ else "EQUITY"`; `underlying = occ.underlying if occ else inst.get("symbol","")`; `qty = p.get("longQuantity", 0.0)`; `avg = p.get("averagePrice", 0.0)`; `mult = 100 if occ else 1`; `cost = avg*qty*mult`; `upnl = p.get("longOpenProfitLoss", 0.0)`; `upct = upnl/cost if cost else 0.0`.
- `now_et = datetime.now(_ET)`; `now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")`.
- trend per underlying (cached): `_today_session_close(underlying)` (same as odte_check) → `trend_at(now_utc_iso, series)` or "UNKNOWN".
- peaks: load state file JSON → `load_peaks`; `peak = update_peak(peaks.get(symbol), upct)`; store back; `dump_peaks` → write file.

- [ ] **Step 1: Write the CLI**

```python
# scripts/odte_exit.py
"""On-demand 0DTE exit / position-management check over LIVE open positions.

Reads positions read-only via the Schwab accounts API and prints CUT / TAKE /
HOLD per position: aggressive on losers (hard stop, trend-reversal, theta-time),
patient on winners (trailing stop). No orders are placed.

Usage:
    python3 -m scripts.odte_exit
    python3 -m scripts.odte_exit --stop-pct 0.5 --theta-hour 14 --trail-pct 0.3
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

from domain.copilot.exit_gate import OpenPosition, ExitContext, ExitParams, evaluate_exit
from domain.copilot.trail_state import update_peak, load_peaks, dump_peaks
from domain.trades.fills import parse_occ
from domain.trades.edge_map import trend_at

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PRICE_TICKER = {"SPX": "$SPX", "SPXW": "$SPX", "NDX": "$NDX", "NDXP": "$NDX",
                 "RUT": "$RUT", "VIX": "$VIX"}
_COLOR = {"CUT": "\033[91m", "TAKE": "\033[93m", "HOLD": "\033[92m"}
_RESET = "\033[0m"


def _today_session_close(underlying: str):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    import pandas as pd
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
    ap.add_argument("--stop-pct", type=float, default=0.50)
    ap.add_argument("--theta-hour", type=int, default=14)
    ap.add_argument("--trail-pct", type=float, default=0.30)
    ap.add_argument("--state", default=str(_REPO_ROOT / "output/copilot/trail_state.json"))
    args = ap.parse_args()
    params = ExitParams(stop_pct=args.stop_pct, theta_hour=args.theta_hour, trail_pct=args.trail_pct)

    from data.sources.schwab_accounts import SchwabAccounts
    raw = SchwabAccounts().positions()
    plist = raw.get("securitiesAccount", raw).get("positions", [])
    if not plist:
        print("No open positions.")
        return 0

    statep = Path(args.state)
    peaks = {}
    if statep.exists():
        try:
            peaks = load_peaks(json.loads(statep.read_text()))
        except Exception:
            peaks = {}

    now_et = datetime.now(_ET)
    now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")
    trend_cache = {}

    rows = []
    for p in plist:
        inst = p.get("instrument", {})
        sym = inst.get("symbol", "")
        occ = parse_occ(sym)
        right = occ.put_call if occ else "EQUITY"
        underlying = occ.underlying if occ else sym
        qty = float(p.get("longQuantity", 0.0) or 0.0)
        avg = float(p.get("averagePrice", 0.0) or 0.0)
        mult = 100 if occ else 1
        cost = avg * qty * mult
        upnl = float(p.get("longOpenProfitLoss", 0.0) or 0.0)
        upct = upnl / cost if cost else 0.0

        peak = update_peak(peaks.get(sym), upct)
        peaks[sym] = peak

        if underlying not in trend_cache:
            series = _today_session_close(underlying)
            trend_cache[underlying] = trend_at(now_utc_iso, series) if series is not None else "UNKNOWN"
        trend = trend_cache[underlying]

        pos = OpenPosition(sym, underlying, right, qty, upnl, upct, peak)
        verdict = evaluate_exit(pos, ExitContext(now_et=now_et, trend=trend), params)
        rows.append((pos, trend, verdict))

    statep.parent.mkdir(parents=True, exist_ok=True)
    statep.write_text(json.dumps(dump_peaks(peaks), indent=2))

    print(f"\n=== EXIT PLAN — {len(rows)} open position(s) — {now_et:%H:%M} ET ===")
    counts = {"CUT": 0, "TAKE": 0, "HOLD": 0}
    for pos, trend, v in sorted(rows, key=lambda r: r[0].unrealized_usd):
        counts[v.action] = counts.get(v.action, 0) + 1
        c = _COLOR.get(v.action, "")
        print(f"\n{c}{v.action:<4}{_RESET} {pos.symbol}  {pos.right}  qty={pos.qty:g}  "
              f"uP&L=${pos.unrealized_usd:+.0f} ({pos.unrealized_pct:+.0%})  "
              f"peak={pos.peak_pct:+.0%}  trend={trend}")
        for r in v.reasons:
            print(f"     • {r}")
    print(f"\nsummary: {counts.get('CUT',0)} CUT / {counts.get('TAKE',0)} TAKE / {counts.get('HOLD',0)} HOLD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify it imports/parses**

Run: `python3 -c "import ast; ast.parse(open('scripts/odte_exit.py').read()); print('parse ok')"`
Then: `python3 -c "import scripts.odte_exit; print('import ok')"`
Expected: `parse ok` then `import ok`.

- [ ] **Step 3: Commit**

```bash
git add scripts/odte_exit.py
git commit -m "feat(copilot): odte_exit CLI — live positions CUT/TAKE/HOLD with trailing peaks"
```

---

## Post-implementation validation (run once, not a code task)

- [ ] Full copilot suite: `python3 -m pytest tests/domain/copilot -v` — all pass (entry-gate + trail-state + exit-gate).
- [ ] Regression: `python3 -m pytest tests/domain/copilot tests/domain/trades -q` — green.
- [ ] Live read-only run: `python3 -m scripts.odte_exit` — confirm it lists the real open positions with unrealized P&L, a per-position CUT/TAKE/HOLD verdict, and that the peak-state file is written to `output/copilot/trail_state.json`. Sanity-check a known losing position (e.g. the open NFLX call) surfaces CUT or a watch reason consistent with its P&L and the live trend.

## Follow-ups (out of v1 scope)

- Continuous loop / push alerts so the trailing stop is sharp without manual re-runs.
- Multi-leg spread P&L (evaluate spreads as a unit, not per leg).
- Wire CUT/TAKE suggestions into the daily_tracker as logged advice.
