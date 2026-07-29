# 0DTE / Weekly Options Leaderboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A live options leaderboard that, per underlying, shows the underlying's VWAP context and the top-6 most-active contracts (mark, contract-VWAP, volume, OI, bid, ask) — index 0DTE (SPX/SPY/QQQ/IWM) plus Mag-7 nearest-Friday weeklies.

**Architecture:** Two pure TDD'd modules — `domain/leaderboard/vwap_accumulator.py` (per-contract polled-VWAP from snapshot deltas) and `domain/leaderboard/rank.py` (top-N by volume) — driven by a `--watch` polling CLI `scripts/leaderboard.py` that fetches chains, selects expiries, computes the underlying VWAP, and renders.

**Tech Stack:** Python 3.9; reuses `data.fallback.fetch_with_fallback` + `fetch_option_chain`, `domain.mr.vwap.compute_vwap`, `data.sources.intraday_bars.fetch_intraday_history_5m_with_fallback`, `data.sources.schwab_source.SchwabSource`, `zoneinfo`.

## Global Constraints

- Python 3.9: `from __future__ import annotations`; `Dict`/`List`/`Optional` from typing, never `X | None` at runtime.
- Pure modules (`vwap_accumulator.py`, `rank.py`) do NO I/O, NO clock, NO network.
- Coverage: `INDICES = ["$SPX","SPY","QQQ","IWM"]` (expiry `dte==0`); `MAG7 = ["AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA"]` (expiry = coming Friday).
- Contract VWAP is **from-poll-start**: first sight of a contract sets baseline (`last_vol=volume`, `Δvol=0`); each later poll `Δvol = max(volume − last_vol, 0)`, accumulate `sum_pv += mark·Δvol`, `sum_v += Δvol`; `vwap = sum_pv/sum_v` else `mark`.
- `mark = (bid + ask) / 2`. Contract key = `f"{ticker}|{expiration}|{strike}|{option_type}"`.
- Top-6 rule: 6 highest `volume`, puts+calls mixed, ties broken by `open_interest` desc then `strike` asc.
- `RawContract` fields available: `ticker, expiration (date), strike (float), option_type ('put'/'call'), bid, ask, volume (int), open_interest (int), implied_volatility, dte (int), spot_price`. (No `mid`/`delta`/`vwap`.)
- Underlying VWAP via `domain.mr.vwap.compute_vwap(bars)` — needs a DataFrame with `high/low/close/volume` columns (the 5m fetch provides these), filtered to today.
- State persists to `output/leaderboard/vwap_state.json`.
- Run tests from repo root as `python3 -m pytest`. Use `python3` (no `python`). Ignore harmless NotOpenSSLWarning.

---

### Task 1: Per-contract VWAP accumulator

**Files:**
- Create: `domain/leaderboard/__init__.py` (empty), `domain/leaderboard/vwap_accumulator.py`
- Test: `tests/domain/leaderboard/__init__.py` (empty), `tests/domain/leaderboard/test_vwap_accumulator.py`

**Interfaces:**
- Produces: `update(state: Dict[str, dict], key: str, mark: float, cum_volume: int) -> float` — mutates `state[key]`, returns current contract VWAP.
- Produces: `vwap_of(entry: dict, mark: float) -> float`.
- Produces: `load_state(raw: dict) -> Dict[str, dict]`, `dump_state(state: Dict[str, dict]) -> dict`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/leaderboard/test_vwap_accumulator.py
from domain.leaderboard.vwap_accumulator import update, vwap_of, load_state, dump_state

def test_first_poll_is_baseline_returns_mark():
    st = {}
    v = update(st, "K", mark=1.00, cum_volume=100)
    assert v == 1.00
    assert st["K"]["sum_v"] == 0.0 and st["K"]["last_vol"] == 100

def test_second_poll_delta_returns_that_mark():
    st = {}
    update(st, "K", 1.00, 100)          # baseline
    v = update(st, "K", 1.20, 150)      # Δ50 @1.20
    assert round(v, 4) == 1.20
    assert st["K"]["sum_v"] == 50

def test_third_poll_blends_two_deltas():
    st = {}
    update(st, "K", 1.00, 100)          # baseline
    update(st, "K", 1.20, 150)          # Δ50 @1.20
    v = update(st, "K", 1.40, 200)      # Δ50 @1.40
    assert round(v, 4) == 1.30          # (50*1.2 + 50*1.4)/100

def test_volume_decrease_contributes_zero():
    st = {}
    update(st, "K", 1.00, 100)
    update(st, "K", 1.20, 150)          # sum_v=50
    v = update(st, "K", 1.50, 120)      # volume dropped -> Δ=0
    assert st["K"]["sum_v"] == 50       # unchanged
    assert round(v, 4) == 1.20          # still the prior vwap

def test_load_dump_round_trip_and_restart_continues():
    st = {}
    update(st, "K", 1.00, 100)
    update(st, "K", 1.20, 150)          # sum_v=50, sum_pv=60
    dumped = dump_state(st)
    st2 = load_state(dumped)
    v = update(st2, "K", 1.40, 200)     # continue: Δ50 @1.40
    assert round(v, 4) == 1.30
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/leaderboard/test_vwap_accumulator.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.leaderboard.vwap_accumulator'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/leaderboard/vwap_accumulator.py
from __future__ import annotations
from typing import Dict

def vwap_of(entry: dict, mark: float) -> float:
    sv = entry.get("sum_v", 0.0)
    return entry["sum_pv"] / sv if sv > 0 else mark

def update(state: Dict[str, dict], key: str, mark: float, cum_volume: int) -> float:
    entry = state.get(key)
    if entry is None:
        # first sight: baseline only, no delta (VWAP tracks from poll-start)
        state[key] = {"last_vol": int(cum_volume), "sum_pv": 0.0, "sum_v": 0.0}
        return mark
    dvol = max(int(cum_volume) - entry["last_vol"], 0)
    entry["last_vol"] = int(cum_volume)
    if dvol > 0:
        entry["sum_pv"] += mark * dvol
        entry["sum_v"] += dvol
    return vwap_of(entry, mark)

def load_state(raw: dict) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for k, v in (raw or {}).items():
        out[str(k)] = {
            "last_vol": int(v.get("last_vol", 0)),
            "sum_pv": float(v.get("sum_pv", 0.0)),
            "sum_v": float(v.get("sum_v", 0.0)),
        }
    return out

def dump_state(state: Dict[str, dict]) -> dict:
    return {
        k: {"last_vol": int(v["last_vol"]), "sum_pv": float(v["sum_pv"]), "sum_v": float(v["sum_v"])}
        for k, v in state.items()
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/leaderboard/test_vwap_accumulator.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/leaderboard/__init__.py domain/leaderboard/vwap_accumulator.py tests/domain/leaderboard/__init__.py tests/domain/leaderboard/test_vwap_accumulator.py
git commit -m "feat(leaderboard): per-contract polled-VWAP accumulator (pure)"
```

---

### Task 2: Top-N ranking

**Files:**
- Create: `domain/leaderboard/rank.py`
- Test: `tests/domain/leaderboard/test_rank.py`

**Interfaces:**
- Produces: `top_n(contracts: List[dict], n: int = 6) -> List[dict]` — sort by `volume` desc, tie-break `open_interest` desc then `strike` asc; return first `n`. Puts and calls mixed.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/leaderboard/test_rank.py
from domain.leaderboard.rank import top_n

def _c(strike, typ, vol, oi=0):
    return {"strike": strike, "option_type": typ, "volume": vol, "open_interest": oi}

def test_top_n_picks_highest_volume_mixed_pc():
    cs = [_c(100,"put",10), _c(101,"call",90), _c(102,"put",50),
          _c(103,"call",30), _c(104,"put",70), _c(105,"call",20), _c(106,"put",5)]
    top = top_n(cs, 6)
    assert [c["volume"] for c in top] == [90,70,50,30,20,10]
    assert len(top) == 6
    # mixed puts and calls present
    assert {c["option_type"] for c in top} == {"put","call"}

def test_tie_break_oi_then_strike():
    cs = [_c(100,"put",50,oi=10), _c(101,"call",50,oi=99), _c(102,"put",50,oi=10)]
    top = top_n(cs, 3)
    # same volume -> higher OI first (101), then OI tie -> lower strike (100 before 102)
    assert [c["strike"] for c in top] == [101,100,102]

def test_n_larger_than_list_returns_all():
    cs = [_c(100,"put",10), _c(101,"call",20)]
    assert len(top_n(cs, 6)) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/leaderboard/test_rank.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.leaderboard.rank'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/leaderboard/rank.py
from __future__ import annotations
from typing import Dict, List

def top_n(contracts: List[dict], n: int = 6) -> List[dict]:
    return sorted(
        contracts,
        key=lambda c: (-int(c.get("volume", 0)), -int(c.get("open_interest", 0)), float(c.get("strike", 0.0))),
    )[:n]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/leaderboard/test_rank.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/leaderboard/rank.py tests/domain/leaderboard/test_rank.py
git commit -m "feat(leaderboard): top-N-by-volume ranking (pure)"
```

---

### Task 3: Leaderboard CLI

**Files:**
- Create: `scripts/leaderboard.py`
- Test: none (I/O glue; validated by parse+import check and a live market-hours run).

**Interfaces:**
- Consumes: `domain.leaderboard.vwap_accumulator.{update,load_state,dump_state}`; `domain.leaderboard.rank.top_n`; `data.fallback.fetch_with_fallback`; `data.sources.factory.default_sources`; `domain.mr.vwap.compute_vwap`; `data.sources.schwab_source.SchwabSource`; `data.sources.intraday_bars.fetch_intraday_history_5m_with_fallback`.
- Behavior: `python3 -m scripts.leaderboard [--watch N] [--top 6] [--group all|indices|mag7] [--state PATH]`.

**Key derivations (spec'd):**
- `coming_friday(today)`: `today + timedelta(days=(4 - today.weekday()) % 7)` (weekday Fri==4; today if already Friday).
- Expiry select: indices → `[c for c in chain if c.dte == 0]`; if empty → all `c` with `c.dte == min(dte)`. Mag7 → `[c for c in chain if c.expiration == fri]`; if empty → contracts whose `expiration` is the smallest `>= fri`.
- Per contract row dict: `{"strike","option_type","volume","open_interest","bid","ask","mark","vwap"}`.
- Underlying VWAP: fetch 5m df, keep today's rows (tz-aware index → compare date), `compute_vwap(today_df)`; None → shown as `—`.

- [ ] **Step 1: Write the CLI**

```python
# scripts/leaderboard.py
"""Live 0DTE / weekly options leaderboard.

Per underlying: spot + underlying VWAP, then the top-6 most-active contracts
(mark, contract-VWAP, volume, OI, bid, ask). Indices are 0DTE; Mag-7 uses the
coming-Friday weekly. Contract VWAP is built by polling (accurate from when you
start --watch). Read-only; no orders.

Usage:
    python3 -m scripts.leaderboard                 # one-shot snapshot
    python3 -m scripts.leaderboard --watch 45      # refresh every 45s
    python3 -m scripts.leaderboard --group indices
"""
from __future__ import annotations
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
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
from domain.leaderboard.vwap_accumulator import update, load_state, dump_state
from domain.leaderboard.rank import top_n

_REPO_ROOT = Path(__file__).resolve().parents[1]
INDICES = ["$SPX", "SPY", "QQQ", "IWM"]
MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]
_G = "\033[92m"; _R = "\033[91m"; _RESET = "\033[0m"


def coming_friday(today):
    return today + timedelta(days=(4 - today.weekday()) % 7)


def _select_expiry(chain, is_index, fri):
    if is_index:
        zero = [c for c in chain if c.dte == 0]
        if zero:
            return zero
        if not chain:
            return []
        m = min(c.dte for c in chain)
        return [c for c in chain if c.dte == m]
    exact = [c for c in chain if c.expiration == fri]
    if exact:
        return exact
    future = sorted({c.expiration for c in chain if c.expiration >= fri})
    if not future:
        return []
    return [c for c in chain if c.expiration == future[0]]


def _underlying_vwap(sources, ticker):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    try:
        df = fetch_intraday_history_5m_with_fallback(SchwabSource(), ticker, days=5)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    idx = df.index
    dates = idx.tz_convert(None).normalize() if getattr(idx, "tz", None) is not None else idx.normalize()
    today = pd.Timestamp(datetime.now(_ET).date())
    day = df[dates == today]
    if len(day) == 0:
        return None
    return compute_vwap(day)


def _render(ticker, spot, uvwap, rows):
    if uvwap is not None and spot:
        rel = (spot - uvwap) / uvwap * 100
        col = _G if spot >= uvwap else _R
        head = f"spot ${spot:.2f} | VWAP ${uvwap:.2f} | {col}{rel:+.2f}%{_RESET}"
    else:
        head = f"spot ${spot:.2f} | VWAP —" if spot else "spot — | VWAP —"
    print(f"\n=== {ticker}  {head} ===")
    print(f"  {'strike':>9} {'PC':>3} {'mark':>7} {'cVWAP':>7} {'vol':>8} {'oi':>7} {'bid':>7} {'ask':>7}")
    for r in rows:
        pc = "P" if r["option_type"] == "put" else "C"
        print(f"  {r['strike']:>9.1f} {pc:>3} {r['mark']:>7.2f} {r['vwap']:>7.2f} "
              f"{r['volume']:>8} {r['open_interest']:>7} {r['bid']:>7.2f} {r['ask']:>7.2f}")


def _run_once(sources, tickers_is_index, state, fri, top):
    for ticker, is_index in tickers_is_index:
        try:
            chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)
        except Exception as e:
            print(f"\n=== {ticker}  unavailable ({str(e)[:60]}) ===")
            continue
        if not chain:
            print(f"\n=== {ticker}  empty chain ===")
            continue
        spot = chain[0].spot_price
        selected = _select_expiry(chain, is_index, fri)
        rows = []
        for c in selected:
            mark = (c.bid + c.ask) / 2.0
            key = f"{ticker}|{c.expiration}|{c.strike}|{c.option_type}"
            vwap = update(state, key, mark, c.volume)
            rows.append({"strike": c.strike, "option_type": c.option_type,
                         "volume": c.volume, "open_interest": c.open_interest,
                         "bid": c.bid, "ask": c.ask, "mark": mark, "vwap": vwap})
        rows = top_n(rows, top)
        _render(ticker, spot, _underlying_vwap(sources, ticker), rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=None)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--group", choices=["all", "indices", "mag7"], default="all")
    ap.add_argument("--state", default=str(_REPO_ROOT / "output/leaderboard/vwap_state.json"))
    args = ap.parse_args()

    tickers = []
    if args.group in ("all", "indices"):
        tickers += [(t, True) for t in INDICES]
    if args.group in ("all", "mag7"):
        tickers += [(t, False) for t in MAG7]

    statep = Path(args.state)
    state = {}
    if statep.exists():
        try:
            state = load_state(json.loads(statep.read_text()))
        except Exception:
            state = {}

    sources = default_sources()
    started = datetime.now(_ET).strftime("%H:%M")
    while True:
        fri = coming_friday(datetime.now(_ET).date())
        now = datetime.now(_ET).strftime("%H:%M:%S")
        print(f"\n########## LEADERBOARD {now} ET  (contract VWAP tracking since {started}) ##########")
        _run_once(sources, tickers, state, fri, args.top)
        statep.parent.mkdir(parents=True, exist_ok=True)
        statep.write_text(json.dumps(dump_state(state), indent=2))
        if not args.watch:
            break
        time.sleep(args.watch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify it imports/parses**

Run: `python3 -c "import ast; ast.parse(open('scripts/leaderboard.py').read()); print('parse ok')"`
Then: `python3 -c "import scripts.leaderboard as L; import datetime; print('import ok'); print('friday', L.coming_friday(datetime.date(2026,7,29)))"`
Expected: `parse ok` then `import ok` and `friday 2026-07-31`.

- [ ] **Step 3: Commit**

```bash
git add scripts/leaderboard.py
git commit -m "feat(leaderboard): --watch CLI (index 0DTE + Mag7 weekly, VWAP + top-6)"
```

---

## Post-implementation validation (run once, not a code task)

- [ ] `python3 -m pytest tests/domain/leaderboard -v` — all pass (8 tests).
- [ ] Parse+import checks in Task 3 Step 2 pass, and `coming_friday(2026-07-29)` == `2026-07-31`.
- [ ] Live market-hours one-shot: `python3 -m scripts.leaderboard --group indices` — confirm SPX/SPY/QQQ/IWM each show spot + VWAP + 6 rows with mark/vol/OI/bid/ask (contract VWAP shows the mark on the first poll). Then `--group mag7` shows the coming-Friday weekly for the 7 names.
- [ ] `--watch 45` for two cycles: confirm contract VWAP diverges from mark as Δvolume accumulates, and `output/leaderboard/vwap_state.json` is written.

## Follow-ups (out of v1 scope)

- Near-the-money filter option (`--max-dist`) if the volume ranking surfaces too many far-OTM lottery strikes.
- Delta column once a greeks source is wired.
- "Above/below own VWAP" flag per contract.
- CSV/JSON export per refresh.
