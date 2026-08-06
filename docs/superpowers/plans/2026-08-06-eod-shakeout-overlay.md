# EOD Shakeout / Max-Pain Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A 3:45 PM power-hour readout for index 0DTE that surfaces the crowded ITM contracts likely to be shaken, the max-pain level they get pinned toward, and the Eye of Sauron (largest negative-gamma node), synthesized into a "what happens into the close" read.

**Architecture:** Two pure TDD'd modules — `domain/leaderboard/maxpain.py` (max pain over a contract set) and `domain/leaderboard/shakeout.py` (ITM ranking / crowd status / Eye / synthesis) — driven by `scripts/eod_playbook.py` which pulls chains + GEX and renders the four sections.

**Tech Stack:** Python 3.9; reuses `domain.leaderboard.vwap_accumulator` (load_state/vwap_of), `domain.gex.compute` (gex_per_strike/build_context), `data.fallback.fetch_with_fallback`, `zoneinfo`.

## Global Constraints

- Python 3.9: `from __future__ import annotations`; `Dict`/`List`/`Optional`/`Tuple` from typing, never `X | None` at runtime.
- Pure modules (`maxpain.py`, `shakeout.py`) do NO I/O, NO clock, NO network.
- ITM filter: calls `strike < spot`, puts `strike > spot`.
- Contract dict shape everywhere: `{"strike": float, "option_type": "put"|"call", "volume": int, "open_interest": int, "bid": float, "ask": float}` (mark computed as `(bid+ask)/2` where needed).
- `intrinsic_at(contracts, spot, weight)` = Σ over contracts of `max(spot-strike,0)` (call) or `max(strike-spot,0)` (put), × `contract[weight]`.
- `max_pain` = the candidate spot minimizing weighted intrinsic; candidates default to the sorted unique strikes; tie-break = lowest strike.
- `eye_of_sauron` = strike of the most-negative `gex_per_strike` value; `None` if empty or no value < 0.
- `crowd_status`: "unknown" if contract_vwap is None; else "green" if `mark > contract_vwap`, else "red".
- Coverage: `INDICES = ["$SPX","SPY","QQQ","IWM"]`, 0DTE (`dte==0`; fallback min dte).
- Reuse (import, don't reimplement): `from domain.leaderboard.vwap_accumulator import load_state, vwap_of`; `from domain.gex.compute import gex_per_strike, build_context` (note `gex_per_strike(chain, spot, ...)` takes RawContract objects, not dicts).
- Read-only, market-hours (best ~3:45 ET). ET via zoneinfo + pytz fallback.
- Run tests from repo root as `python3 -m pytest`. Use `python3` (no `python`). Ignore harmless NotOpenSSLWarning.

---

### Task 1: Max-pain module

**Files:**
- Create: `domain/leaderboard/maxpain.py`
- Test: `tests/domain/leaderboard/test_maxpain.py`

**Interfaces:**
- Produces: `intrinsic_at(contracts: List[dict], spot: float, weight: str = "volume") -> float`.
- Produces: `max_pain(contracts: List[dict], candidates: Optional[List[float]] = None, weight: str = "volume") -> Optional[float]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/leaderboard/test_maxpain.py
from domain.leaderboard.maxpain import intrinsic_at, max_pain

def _c(strike, typ, vol=1, oi=1):
    return {"strike": strike, "option_type": typ, "volume": vol, "open_interest": oi}

def test_intrinsic_at_call_and_put():
    cs = [_c(100, "call", vol=2), _c(110, "put", vol=3)]
    # at spot 105: call intrinsic max(105-100,0)*2=10 ; put max(110-105,0)*3=15 => 25
    assert intrinsic_at(cs, 105.0) == 25.0

def test_intrinsic_zero_when_otm():
    cs = [_c(100, "call", vol=5)]
    assert intrinsic_at(cs, 90.0) == 0.0   # call OTM at 90

def test_max_pain_pins_where_intrinsic_min():
    # calls below + puts above a center; pin should land where total weighted intrinsic is least
    cs = [_c(95,"call",vol=10), _c(100,"call",vol=5), _c(105,"put",vol=5), _c(110,"put",vol=10)]
    mp = max_pain(cs)
    assert mp in (100.0, 105.0)  # near the volume-balanced center

def test_max_pain_weight_open_interest():
    cs = [_c(100,"call",vol=1,oi=50), _c(120,"put",vol=1,oi=1)]
    # OI-weighted: heavy call OI at 100 -> pin pulled toward 100 to kill it
    assert max_pain(cs, weight="open_interest") == 100.0

def test_max_pain_empty_returns_none():
    assert max_pain([]) is None

def test_max_pain_tie_breaks_lowest_strike():
    cs = [_c(100,"call",vol=0), _c(110,"call",vol=0)]  # all zero weight -> intrinsic 0 everywhere
    assert max_pain(cs) == 100.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/leaderboard/test_maxpain.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.leaderboard.maxpain'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/leaderboard/maxpain.py
from __future__ import annotations
from typing import Dict, List, Optional

def intrinsic_at(contracts: List[dict], spot: float, weight: str = "volume") -> float:
    total = 0.0
    for c in contracts:
        k = float(c["strike"]); w = float(c.get(weight, 0) or 0)
        if c["option_type"] == "call":
            total += max(spot - k, 0.0) * w
        else:
            total += max(k - spot, 0.0) * w
    return total

def max_pain(contracts: List[dict], candidates: Optional[List[float]] = None,
             weight: str = "volume") -> Optional[float]:
    if not contracts:
        return None
    if candidates is None:
        candidates = sorted({float(c["strike"]) for c in contracts})
    if not candidates:
        return None
    best_s = None; best_v = None
    for s in candidates:
        v = intrinsic_at(contracts, s, weight)
        if best_v is None or v < best_v - 1e-9 or (abs(v - best_v) <= 1e-9 and s < best_s):
            best_v = v; best_s = s
    return best_s
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/leaderboard/test_maxpain.py -v`
Expected: PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/leaderboard/maxpain.py tests/domain/leaderboard/test_maxpain.py
git commit -m "feat(leaderboard): max-pain over a contract set (pure)"
```

---

### Task 2: Shakeout module

**Files:**
- Create: `domain/leaderboard/shakeout.py`
- Test: `tests/domain/leaderboard/test_shakeout.py`

**Interfaces:**
- Produces: `itm_contracts(contracts: List[dict], spot: float) -> List[dict]`.
- Produces: `rank_itm(contracts: List[dict], spot: float, n: int = 10) -> List[dict]`.
- Produces: `crowd_status(mark: float, contract_vwap: Optional[float]) -> str`.
- Produces: `eye_of_sauron(per_strike_gex: Dict[float, float]) -> Optional[Tuple[float, float]]`.
- Produces: `synthesize(spot: float, max_pain_lb: Optional[float], eye: Optional[Tuple[float, float]], flip: Optional[float], itm_rows: List[dict]) -> str`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/leaderboard/test_shakeout.py
from domain.leaderboard.shakeout import (
    itm_contracts, rank_itm, crowd_status, eye_of_sauron, synthesize,
)

def _c(strike, typ, vol=1, oi=1):
    return {"strike": strike, "option_type": typ, "volume": vol, "open_interest": oi}

def test_itm_filter():
    cs = [_c(95,"call"), _c(105,"call"), _c(105,"put"), _c(95,"put")]
    itm = itm_contracts(cs, spot=100.0)
    # ITM calls: strike<100 -> 95call ; ITM puts: strike>100 -> 105put
    assert {(c["strike"], c["option_type"]) for c in itm} == {(95,"call"), (105,"put")}

def test_rank_itm_by_volume_then_oi_then_strike():
    cs = [_c(95,"call",vol=50,oi=1), _c(96,"call",vol=50,oi=9), _c(97,"call",vol=10)]
    top = rank_itm(cs, spot=100.0, n=3)
    assert [c["strike"] for c in top] == [96, 95, 97]   # vol tie 50 -> higher OI (96) first

def test_rank_itm_caps_n():
    cs = [_c(90+i,"call",vol=i) for i in range(20)]
    assert len(rank_itm(cs, spot=200.0, n=10)) == 10

def test_crowd_status():
    assert crowd_status(2.0, None) == "unknown"
    assert crowd_status(2.5, 2.0) == "green"
    assert crowd_status(1.5, 2.0) == "red"

def test_eye_of_sauron_most_negative():
    per = {100.0: -5e9, 105.0: -20e9, 110.0: 3e9}
    assert eye_of_sauron(per) == (105.0, -20e9)

def test_eye_of_sauron_none_when_no_negative():
    assert eye_of_sauron({100.0: 1e9, 105.0: 2e9}) is None
    assert eye_of_sauron({}) is None

def test_synthesize_is_read_prefixed_and_cites_levels():
    rows = [_c(95,"call",vol=100), _c(105,"put",vol=10)]
    s = synthesize(100.0, max_pain_lb=98.0, eye=(97.0, -2e10), flip=99.0, itm_rows=rows)
    assert s.startswith("READ (not a prediction):")
    assert "98" in s and "97" in s
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/leaderboard/test_shakeout.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.leaderboard.shakeout'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/leaderboard/shakeout.py
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

def itm_contracts(contracts: List[dict], spot: float) -> List[dict]:
    out = []
    for c in contracts:
        k = float(c["strike"])
        if c["option_type"] == "call" and k < spot:
            out.append(c)
        elif c["option_type"] == "put" and k > spot:
            out.append(c)
    return out

def rank_itm(contracts: List[dict], spot: float, n: int = 10) -> List[dict]:
    itm = itm_contracts(contracts, spot)
    return sorted(itm, key=lambda c: (-int(c.get("volume", 0)),
                                      -int(c.get("open_interest", 0)),
                                      float(c["strike"])))[:n]

def crowd_status(mark: float, contract_vwap: Optional[float]) -> str:
    if contract_vwap is None:
        return "unknown"
    return "green" if mark > contract_vwap else "red"

def eye_of_sauron(per_strike_gex: Dict[float, float]) -> Optional[Tuple[float, float]]:
    if not per_strike_gex:
        return None
    strike = min(per_strike_gex, key=lambda k: per_strike_gex[k])
    val = per_strike_gex[strike]
    return (strike, val) if val < 0 else None

def synthesize(spot: float, max_pain_lb: Optional[float],
               eye: Optional[Tuple[float, float]], flip: Optional[float],
               itm_rows: List[dict]) -> str:
    call_vol = sum(int(c.get("volume", 0)) for c in itm_rows if c["option_type"] == "call")
    put_vol = sum(int(c.get("volume", 0)) for c in itm_rows if c["option_type"] == "put")
    heavy = "ITM CALLS (below spot)" if call_vol >= put_vol else "ITM PUTS (above spot)"
    parts = ["READ (not a prediction):"]
    if max_pain_lb is not None:
        dirn = "down" if max_pain_lb < spot else "up"
        parts.append(f"spot {spot:.1f}, max-pain-LB {max_pain_lb:.1f} — price likely pulled "
                     f"{dirn} toward {max_pain_lb:.1f} to shake the crowded {heavy}.")
    else:
        parts.append(f"spot {spot:.1f}; no ITM crowd to pin.")
    if eye is not None:
        parts.append(f"Eye of Sauron {eye[0]:.1f} (neg-gamma node) = magnet then violent repel.")
    if flip is not None:
        parts.append(f"Gamma flip {flip:.1f} is the regime line.")
    return " ".join(parts)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/leaderboard/test_shakeout.py -v`
Expected: PASS (7 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/leaderboard/shakeout.py tests/domain/leaderboard/test_shakeout.py
git commit -m "feat(leaderboard): ITM shakeout ranking, Eye of Sauron, synthesis (pure)"
```

---

### Task 3: EOD playbook CLI

**Files:**
- Create: `scripts/eod_playbook.py`
- Test: none (I/O glue; validated by parse+import check and a live ~3:45 ET run).

**Interfaces:**
- Consumes: `domain.leaderboard.maxpain.max_pain`; `domain.leaderboard.shakeout.{rank_itm,crowd_status,eye_of_sauron,synthesize}`; `domain.leaderboard.vwap_accumulator.{load_state,vwap_of}`; `domain.gex.compute.{gex_per_strike,build_context}`; `data.fallback.fetch_with_fallback`; `data.sources.factory.default_sources`.
- Behavior: `python3 -m scripts.eod_playbook [--group indices] [--top 10] [--state PATH]`.

**Derivations (spec'd):**
- `INDICES = ["$SPX","SPY","QQQ","IWM"]`.
- Per underlying: `chain = fetch_with_fallback(sources,"fetch_option_chain",tk)`; `spot=chain[0].spot_price`.
- 0DTE RawContracts: `zero=[c for c in chain if c.dte==0]`; fallback `min(dte)` if empty.
- Dicts for maxpain/shakeout: `{"strike","option_type","volume","open_interest","bid","ask"}`; `mark=(bid+ask)/2`.
- GEX: `per_strike = gex_per_strike(zero, spot)` (pass the RawContract list); `eye = eye_of_sauron(per_strike)`; `ctx = build_context(tk, chain, spot, max_dte=2)`.
- ITM board: `rows = rank_itm(dicts, spot, top)`; contract-VWAP via `load_state(json)` → `entry = state.get(f"{tk}|{exp}|{strike}|{option_type}")` → `vwap_of(entry, mark)` if entry else None → `crowd_status`.
- `mp_lb = max_pain(rank_itm(dicts, spot, 9999), weight="volume")` (all ITM, volume-weighted); `mp_all = max_pain(dicts, weight="open_interest")` (classic).
- `synth = synthesize(spot, mp_lb, eye, ctx.gamma_flip_level, rows)`.

- [ ] **Step 1: Write the CLI**

```python
# scripts/eod_playbook.py
"""EOD shakeout / max-pain overlay — power-hour (~3:45 ET) 0DTE read.

Per index: the crowded ITM contracts likely to be shaken, the max-pain level
they get pinned toward, the Eye of Sauron (largest negative-gamma node), and a
synthesis of the likely shake/pin into the close. Read-only; no orders.

Usage:
    python3 -m scripts.eod_playbook
    python3 -m scripts.eod_playbook --top 10
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime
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

from data.fallback import fetch_with_fallback
from data.sources.factory import default_sources
from domain.gex.compute import gex_per_strike, build_context
from domain.leaderboard.vwap_accumulator import load_state, vwap_of
from domain.leaderboard.maxpain import max_pain
from domain.leaderboard.shakeout import rank_itm, crowd_status, eye_of_sauron, synthesize

_REPO_ROOT = Path(__file__).resolve().parents[1]
INDICES = ["$SPX", "SPY", "QQQ", "IWM"]
_G = "\033[92m"; _R = "\033[91m"; _RESET = "\033[0m"


def _select_zero(chain):
    zero = [c for c in chain if c.dte == 0]
    if zero:
        return zero, 0
    if not chain:
        return [], None
    m = min(c.dte for c in chain)
    return [c for c in chain if c.dte == m], m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="indices")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--state", default=str(_REPO_ROOT / "output/leaderboard/vwap_state.json"))
    args = ap.parse_args()

    state = {}
    sp = Path(args.state)
    have_vwap = False
    if sp.exists():
        try:
            state = load_state(json.loads(sp.read_text())); have_vwap = True
        except Exception:
            state = {}

    sources = default_sources()
    now = datetime.now(_ET)
    print(f"\n########## EOD PLAYBOOK {now:%H:%M} ET ##########")
    if not have_vwap:
        print("(no vwap_state.json — crowd green/red unavailable; run `leaderboard --watch` during the day. Max-pain/Eye/ranking still valid.)")

    for tk in INDICES:
        try:
            chain = fetch_with_fallback(sources, "fetch_option_chain", tk)
        except Exception as e:
            print(f"\n=== {tk}: unavailable ({str(e)[:50]}) ==="); continue
        if not chain:
            print(f"\n=== {tk}: empty chain ==="); continue
        spot = chain[0].spot_price
        zero, dte = _select_zero(chain)
        note = "" if dte == 0 else f" (no 0DTE — using dte={dte})"
        dicts = [{"strike": c.strike, "option_type": c.option_type, "volume": c.volume,
                  "open_interest": c.open_interest, "bid": c.bid, "ask": c.ask,
                  "expiration": c.expiration} for c in zero]
        per = gex_per_strike(zero, spot)
        eye = eye_of_sauron(per)
        try:
            ctx = build_context(tk, chain, spot, max_dte=2)
            flip = ctx.gamma_flip_level
        except Exception:
            flip = None
        rows = rank_itm(dicts, spot, args.top)
        mp_lb = max_pain(rank_itm(dicts, spot, 9999), weight="volume")
        mp_all = max_pain(dicts, weight="open_interest")

        print(f"\n=== {tk}  spot ${spot:.2f}{note} ===")
        print("  ITM SHAKEOUT LEADERBOARD (top by volume):")
        print(f"    {'strike':>9} {'PC':>3} {'vol':>8} {'mark':>7} {'cVWAP':>7} {'crowd':>7} {'ITM$':>6}")
        for r in rows:
            mark = (r["bid"] + r["ask"]) / 2.0
            key = f"{tk}|{r['expiration']}|{r['strike']}|{r['option_type']}"
            entry = state.get(key)
            cvwap = vwap_of(entry, mark) if entry else None
            crowd = crowd_status(mark, cvwap)
            col = _G if crowd == "green" else (_R if crowd == "red" else "")
            pc = "P" if r["option_type"] == "put" else "C"
            itmv = (spot - r["strike"]) if pc == "C" else (r["strike"] - spot)
            cvs = f"{cvwap:.2f}" if cvwap is not None else "—"
            print(f"    {r['strike']:>9.1f} {pc:>3} {r['volume']:>8} {mark:>7.2f} {cvs:>7} "
                  f"{col}{crowd:>7}{_RESET} {itmv:>6.1f}")
        print(f"  MAX PAIN (ITM-LB, vol-wtd): {mp_lb if mp_lb is not None else '—'}  "
              f"| classic (all, OI): {mp_all if mp_all is not None else '—'}")
        if eye is not None:
            print(f"  EYE OF SAURON: {eye[0]:.1f}  (${eye[1]/1e9:+.1f}B neg-gamma node, {eye[0]-spot:+.1f} from spot)")
        else:
            print("  EYE OF SAURON: none (no negative node)")
        print(f"  GAMMA FLIP: {flip:.1f}" if flip is not None else "  GAMMA FLIP: n/a")
        print(f"  {synthesize(spot, mp_lb, eye, flip, rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify it imports/parses**

Run: `python3 -c "import ast; ast.parse(open('scripts/eod_playbook.py').read()); print('parse ok')"`
Then: `python3 -c "import scripts.eod_playbook; print('import ok')"`
Expected: `parse ok` then `import ok`.

- [ ] **Step 3: Commit**

```bash
git add scripts/eod_playbook.py
git commit -m "feat(leaderboard): EOD shakeout/max-pain playbook CLI (3:45 read)"
```

---

## Post-implementation validation (run once, not a code task)

- [ ] `python3 -m pytest tests/domain/leaderboard -v` — all pass (maxpain + shakeout + existing).
- [ ] Parse+import checks in Task 3 Step 2 pass.
- [ ] Live ~3:45 ET run: `python3 -m scripts.eod_playbook` — confirm each index shows the ITM shakeout board (top by volume, ITM only), max-pain-LB + classic, Eye of Sauron node, gamma flip, and a READ-prefixed synthesis. If `leaderboard --watch` was running, crowd shows green/red; else "—" with the hint.

## Follow-ups (out of v1 scope)

- 1m/3m divergence + compression detectors (separate build).
- Auto-run at 3:45 via schedule.
- Historical hit-rate backtest of the shake/pin read.
- Mag-7 single-name coverage.
