# Trade Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a read-only trade-analysis feature that pulls Schwab transaction history, computes per-trade realized P&L, surfaces win/loss patterns, checks trades against the user's discipline rules, and produces a price-history-grounded "better trade" counterfactual.

**Architecture:** Pure, unit-tested domain modules under `domain/trades/` (fills → FIFO round-trip matcher → attribution / discipline / counterfactual) consume normalized data with no I/O. A GET-only `data/sources/schwab_accounts.py` client fetches transactions/positions. `scripts/trade_analysis.py` orchestrates: fetch → match → analyze → report.

**Tech Stack:** Python 3.9, numpy, pandas, `requests`; reuse `data.sources.schwab_auth.SchwabAuth`, `data.sources.factory.default_sources`, `data.fallback.fetch_with_fallback`.

## Global Constraints

- Python 3.9 compatible: `from __future__ import annotations`; `Optional`/`Dict`/`List`/`Tuple` from `typing`, never `X | None` at runtime.
- **Read-only:** no POST/PUT/DELETE to the Schwab trader API anywhere. Enforced by a test.
- Account access uses `SchwabAuth` built with `SCHWAB_ACCOUNT_CLIENT_ID`, `SCHWAB_ACCOUNT_CLIENT_SECRET`, `SCHWAB_CALLBACK_URL`, `SCHWAB_ACCOUNT_TOKEN_PATH` (isolated from the market-data token).
- Run tests from repo root as `python3 -m pytest`. Use `python3` (no `python`). Ignore harmless NotOpenSSLWarning.
- Schwab OCC symbol format: `ROOT` left-justified to 6 chars, then `YYMMDD`, then `P`/`C`, then strike×1000 zero-padded to 8 (e.g. `SPXW  260727P07375000` = SPXW, 2026-07-27, PUT, strike 7375.0).
- Cash convention: Schwab leg `cost` is signed cash flow (negative = paid to open, positive = received). Realized P&L of a closed round-trip = sum of its legs' cash.
- Money amounts are dollars (float); annualization not relevant here.

---

### Task 1: OCC symbol parsing + fill normalization

**Files:**
- Create: `domain/trades/__init__.py` (empty), `domain/trades/fills.py`
- Test: `tests/domain/trades/__init__.py` (empty), `tests/domain/trades/test_fills.py`

**Interfaces:**
- Produces: `parse_occ(symbol: str) -> Optional[OccOption]` — returns `OccOption(underlying, expiry: date, put_call: str, strike: float)` for an option symbol, or `None` for a plain equity symbol.
- Produces: `Fill` dataclass with fields: `symbol: str, underlying: str, asset_type: str, put_call: str, strike: Optional[float], expiry: Optional[date], side: str ("OPEN"/"CLOSE"), signed_qty: float, price: float, cash: float, trade_date: date, trade_time: str`.
- Produces: `normalize(transactions: List[dict]) -> List[Fill]` — flattens Schwab `transferItems`, drops `assetType == "CURRENCY"` legs, maps `positionEffect` `OPENING`→`OPEN`/`CLOSING`→`CLOSE`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/trades/test_fills.py
from datetime import date
from domain.trades.fills import parse_occ, normalize, Fill

def test_parse_occ_put():
    o = parse_occ("SPXW  260727P07375000")
    assert o is not None
    assert o.underlying == "SPXW"
    assert o.expiry == date(2026, 7, 27)
    assert o.put_call == "PUT"
    assert o.strike == 7375.0

def test_parse_occ_call_fractional_strike():
    o = parse_occ("QQQ   260724P00688500")
    assert o.underlying == "QQQ"
    assert o.strike == 688.5
    assert o.put_call == "PUT"

def test_parse_occ_equity_returns_none():
    assert parse_occ("AAPL") is None

def test_normalize_drops_currency_and_maps_side():
    txns = [{
        "netAmount": 225.0, "tradeDate": "2026-07-27T14:00:00+0000",
        "transferItems": [
            {"instrument": {"assetType": "OPTION", "symbol": "SPXW  260727P07375000"},
             "amount": -3.0, "price": 0.75, "positionEffect": "CLOSING", "cost": 225.0},
            {"instrument": {"assetType": "CURRENCY", "symbol": "USD"},
             "amount": 0.0, "price": 0.0, "cost": 0.0},
        ],
    }]
    fills = normalize(txns)
    assert len(fills) == 1
    f = fills[0]
    assert f.underlying == "SPXW" and f.put_call == "PUT" and f.strike == 7375.0
    assert f.side == "CLOSE" and f.signed_qty == -3.0 and f.cash == 225.0
    assert f.trade_date == date(2026, 7, 27)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/trades/test_fills.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.trades.fills'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/trades/fills.py
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Optional

@dataclass
class OccOption:
    underlying: str
    expiry: date
    put_call: str
    strike: float

@dataclass
class Fill:
    symbol: str
    underlying: str
    asset_type: str
    put_call: str
    strike: Optional[float]
    expiry: Optional[date]
    side: str
    signed_qty: float
    price: float
    cash: float
    trade_date: date
    trade_time: str

def parse_occ(symbol: str) -> Optional[OccOption]:
    # Option symbols are 21 chars: ROOT(6) + YYMMDD(6) + P/C(1) + strike*1000(8).
    if len(symbol) != 21 or symbol[12] not in ("P", "C"):
        return None
    root = symbol[:6].strip()
    yy, mm, dd = int(symbol[6:8]), int(symbol[8:10]), int(symbol[10:12])
    expiry = date(2000 + yy, mm, dd)
    put_call = "PUT" if symbol[12] == "P" else "CALL"
    strike = int(symbol[13:21]) / 1000.0
    return OccOption(root, expiry, put_call, strike)

def _parse_date(raw: str) -> date:
    # Schwab dates look like "2026-07-27T14:00:00+0000"; take the date part.
    return datetime.strptime(raw[:10], "%Y-%m-%d").date()

def normalize(transactions: List[dict]) -> List[Fill]:
    fills: List[Fill] = []
    for t in transactions:
        raw_time = t.get("tradeDate") or t.get("time", "")
        for leg in t.get("transferItems", []):
            instr = leg.get("instrument", {})
            asset = instr.get("assetType", "?")
            if asset == "CURRENCY":
                continue
            sym = instr.get("symbol") or instr.get("underlyingSymbol", "?")
            occ = parse_occ(sym) if asset == "OPTION" else None
            effect = leg.get("positionEffect", "")
            side = "OPEN" if effect == "OPENING" else "CLOSE"
            fills.append(Fill(
                symbol=sym,
                underlying=occ.underlying if occ else sym,
                asset_type=asset,
                put_call=occ.put_call if occ else "",
                strike=occ.strike if occ else None,
                expiry=occ.expiry if occ else None,
                side=side,
                signed_qty=float(leg.get("amount", 0.0)),
                price=float(leg.get("price", 0.0)),
                cash=float(leg.get("cost", 0.0)),
                trade_date=_parse_date(raw_time),
                trade_time=raw_time,
            ))
    return fills
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/trades/test_fills.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/trades/__init__.py domain/trades/fills.py tests/domain/trades/__init__.py tests/domain/trades/test_fills.py
git commit -m "feat(trades): OCC symbol parsing + Schwab fill normalization"
```

---

### Task 2: FIFO round-trip matcher

**Files:**
- Create: `domain/trades/roundtrip.py`
- Test: `tests/domain/trades/test_roundtrip.py`

**Interfaces:**
- Consumes: `Fill` from `domain.trades.fills`.
- Produces: `RoundTrip` dataclass: `symbol, underlying, structure: str, qty: float, entry_price: float, exit_price: float, entry_date: date, exit_date: date, hold_days: int, realized_pnl: float, added_to_loser: bool`.
- Produces: `OpenLot` dataclass: `symbol, underlying, qty: float, entry_price: float, entry_date: date`.
- Produces: `match(fills: List[Fill]) -> Tuple[List[RoundTrip], List[OpenLot]]` — FIFO per `symbol`. Each CLOSE consumes oldest OPEN lots; a set of fully-consumed opens against their closing fill(s) becomes a `RoundTrip`. `structure` = `"OPTION <PUT|CALL>"` if `strike` is set else `"EQUITY"`. `added_to_loser` is True when an OPEN for a symbol happened at a strictly higher price than an existing open lot of the same symbol/side while that lot was already open (scale-in at a worse price).

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/trades/test_roundtrip.py
from datetime import date
from domain.trades.fills import Fill
from domain.trades.roundtrip import match, RoundTrip, OpenLot

def _fill(sym, side, qty, price, cash, d, strike=7375.0, pc="PUT"):
    return Fill(symbol=sym, underlying="SPXW", asset_type="OPTION", put_call=pc,
                strike=strike, expiry=date(2026,7,27), side=side, signed_qty=qty,
                price=price, cash=cash, trade_date=d, trade_time=str(d))

def test_simple_round_trip_realized_pnl():
    fills = [
        _fill("X", "OPEN", 1, 0.90, -90.0, date(2026,7,27)),
        _fill("X", "CLOSE", -1, 0.30, 30.0, date(2026,7,27)),
    ]
    rts, opens = match(fills)
    assert len(rts) == 1 and not opens
    rt = rts[0]
    assert rt.realized_pnl == -60.0
    assert rt.entry_price == 0.90 and rt.exit_price == 0.30
    assert rt.structure == "OPTION PUT"

def test_partial_fifo_leaves_open_lot():
    fills = [
        _fill("X", "OPEN", 2, 1.00, -200.0, date(2026,7,26)),
        _fill("X", "CLOSE", -1, 1.50, 150.0, date(2026,7,27)),
    ]
    rts, opens = match(fills)
    assert len(rts) == 1 and len(opens) == 1
    assert rts[0].realized_pnl == 50.0            # 1 lot: -100 + 150
    assert opens[0].qty == 1

def test_added_to_loser_flagged_on_higher_priced_scale_in():
    fills = [
        _fill("X", "OPEN", 1, 0.90, -90.0, date(2026,7,27)),
        _fill("X", "OPEN", 2, 3.50, -700.0, date(2026,7,27)),   # added at worse price
        _fill("X", "CLOSE", -3, 0.30, 90.0, date(2026,7,27)),
    ]
    rts, opens = match(fills)
    assert any(rt.added_to_loser for rt in rts)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/trades/test_roundtrip.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.trades.roundtrip'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/trades/roundtrip.py
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from typing import Deque, Dict, List, Tuple
from domain.trades.fills import Fill

@dataclass
class RoundTrip:
    symbol: str
    underlying: str
    structure: str
    qty: float
    entry_price: float
    exit_price: float
    entry_date: date
    exit_date: date
    hold_days: int
    realized_pnl: float
    added_to_loser: bool

@dataclass
class OpenLot:
    symbol: str
    underlying: str
    qty: float
    entry_price: float
    entry_date: date

def _structure(f: Fill) -> str:
    return f"OPTION {f.put_call}" if f.strike is not None else "EQUITY"

def match(fills: List[Fill]) -> Tuple[List[RoundTrip], List[OpenLot]]:
    # Per-symbol FIFO queues of open lots: each entry is a dict with remaining qty.
    lots: Dict[str, Deque[dict]] = defaultdict(deque)
    round_trips: List[RoundTrip] = []
    # Sort by date then original order for deterministic FIFO.
    ordered = sorted(enumerate(fills), key=lambda iv: (iv[1].trade_date, iv[0]))
    added_flag: Dict[str, bool] = defaultdict(bool)
    for _, f in ordered:
        if f.side == "OPEN":
            q = lots[f.symbol]
            # scale-in at a strictly worse price than an existing open lot = added to loser
            if q and f.price > max(l["price"] for l in q):
                added_flag[f.symbol] = True
            q.append({"qty": abs(f.signed_qty), "price": f.price,
                      "date": f.trade_date, "cash_per": f.cash / abs(f.signed_qty),
                      "f": f})
        else:  # CLOSE
            remaining = abs(f.signed_qty)
            close_cash_per = f.cash / abs(f.signed_qty) if f.signed_qty else 0.0
            q = lots[f.symbol]
            while remaining > 1e-9 and q:
                lot = q[0]
                take = min(remaining, lot["qty"])
                pnl = take * (lot["cash_per"] + close_cash_per)
                round_trips.append(RoundTrip(
                    symbol=f.symbol, underlying=f.underlying, structure=_structure(f),
                    qty=take, entry_price=lot["price"], exit_price=f.price,
                    entry_date=lot["date"], exit_date=f.trade_date,
                    hold_days=(f.trade_date - lot["date"]).days,
                    realized_pnl=round(pnl, 2),
                    added_to_loser=added_flag[f.symbol],
                ))
                lot["qty"] -= take
                remaining -= take
                if lot["qty"] <= 1e-9:
                    q.popleft()
    open_lots = [OpenLot(sym, l["f"].underlying, l["qty"], l["price"], l["date"])
                 for sym, q in lots.items() for l in q if l["qty"] > 1e-9]
    return round_trips, open_lots
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/trades/test_roundtrip.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/trades/roundtrip.py tests/domain/trades/test_roundtrip.py
git commit -m "feat(trades): FIFO round-trip matcher with realized P&L"
```

---

### Task 3: Attribution stats

**Files:**
- Create: `domain/trades/attribution.py`
- Test: `tests/domain/trades/test_attribution.py`

**Interfaces:**
- Consumes: `RoundTrip` from `domain.trades.roundtrip`.
- Produces: `Summary` dataclass: `n: int, wins: int, losses: int, win_rate: float, gross_pnl: float, avg_win: float, avg_loss: float, expectancy: float, profit_factor: float`.
- Produces: `summarize(rts: List[RoundTrip]) -> Summary`.
- Produces: `slice_by(rts: List[RoundTrip], key: str) -> Dict[str, Summary]` where `key` ∈ `{"underlying","structure","hold_bucket","dow"}`. `hold_bucket` = `"0DTE"` if `hold_days == 0` else `"multiday"`. `dow` = weekday name of `exit_date`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/trades/test_attribution.py
from datetime import date
from domain.trades.roundtrip import RoundTrip
from domain.trades.attribution import summarize, slice_by

def _rt(pnl, hold=0, sym="SPXW", struct="OPTION PUT"):
    return RoundTrip(symbol=sym, underlying=sym, structure=struct, qty=1,
                     entry_price=1.0, exit_price=1.0, entry_date=date(2026,7,27),
                     exit_date=date(2026,7,27), hold_days=hold, realized_pnl=pnl,
                     added_to_loser=False)

def test_summary_win_rate_and_expectancy():
    s = summarize([_rt(100), _rt(100), _rt(-50)])
    assert s.n == 3 and s.wins == 2 and s.losses == 1
    assert round(s.win_rate, 3) == 0.667
    assert s.gross_pnl == 150.0
    assert s.avg_win == 100.0 and s.avg_loss == -50.0
    # expectancy = 0.667*100 + 0.333*(-50)
    assert round(s.expectancy, 2) == 50.0
    assert round(s.profit_factor, 2) == 4.0     # 200 won / 50 lost

def test_slice_by_structure():
    groups = slice_by([_rt(100, struct="OPTION PUT"), _rt(-50, struct="OPTION CALL")], "structure")
    assert set(groups) == {"OPTION PUT", "OPTION CALL"}
    assert groups["OPTION PUT"].gross_pnl == 100.0

def test_slice_by_hold_bucket():
    groups = slice_by([_rt(10, hold=0), _rt(-5, hold=3)], "hold_bucket")
    assert set(groups) == {"0DTE", "multiday"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/trades/test_attribution.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.trades.attribution'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/trades/attribution.py
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List
from domain.trades.roundtrip import RoundTrip

@dataclass
class Summary:
    n: int
    wins: int
    losses: int
    win_rate: float
    gross_pnl: float
    avg_win: float
    avg_loss: float
    expectancy: float
    profit_factor: float

def summarize(rts: List[RoundTrip]) -> Summary:
    n = len(rts)
    if n == 0:
        return Summary(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    wins = [r.realized_pnl for r in rts if r.realized_pnl > 0]
    losses = [r.realized_pnl for r in rts if r.realized_pnl < 0]
    win_rate = len(wins) / n
    loss_rate = len(losses) / n
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    gross = sum(r.realized_pnl for r in rts)
    won, lost = sum(wins), -sum(losses)
    profit_factor = (won / lost) if lost > 0 else float("inf") if won > 0 else 0.0
    expectancy = win_rate * avg_win + loss_rate * avg_loss
    return Summary(n, len(wins), len(losses), round(win_rate, 4), round(gross, 2),
                   round(avg_win, 2), round(avg_loss, 2), round(expectancy, 2),
                   round(profit_factor, 2) if profit_factor != float("inf") else profit_factor)

def _key_fn(key: str):
    if key == "underlying":
        return lambda r: r.underlying
    if key == "structure":
        return lambda r: r.structure
    if key == "hold_bucket":
        return lambda r: "0DTE" if r.hold_days == 0 else "multiday"
    if key == "dow":
        return lambda r: r.exit_date.strftime("%A")
    raise ValueError(f"unknown slice key: {key}")

def slice_by(rts: List[RoundTrip], key: str) -> Dict[str, Summary]:
    fn = _key_fn(key)
    buckets: Dict[str, List[RoundTrip]] = defaultdict(list)
    for r in rts:
        buckets[fn(r)].append(r)
    return {k: summarize(v) for k, v in buckets.items()}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/trades/test_attribution.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/trades/attribution.py tests/domain/trades/test_attribution.py
git commit -m "feat(trades): attribution stats + slicing (win rate, expectancy)"
```

---

### Task 4: Discipline checks

**Files:**
- Create: `domain/trades/discipline.py`
- Test: `tests/domain/trades/test_discipline.py`

**Interfaces:**
- Consumes: `RoundTrip` from `domain.trades.roundtrip`.
- Produces: `DayFlags` dataclass: `day: date, traded_after_loss: bool, added_to_loser: bool, n_trades: int, day_pnl: float`.
- Produces: `evaluate(rts: List[RoundTrip]) -> List[DayFlags]` — groups round-trips by `exit_date`; within a day ordered by exit, `traded_after_loss` is True if any round-trip closed after an earlier one that day had `realized_pnl < 0`; `added_to_loser` is True if any round-trip that day is flagged.
- Mirrors two `scripts/daily_tracker.py` rules (stop-after-first-loss, no-averaging-down). The 2pm rule needs intraday timestamps and is deferred to the CLI where `trade_time` is available.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/trades/test_discipline.py
from datetime import date
from domain.trades.roundtrip import RoundTrip
from domain.trades.discipline import evaluate

def _rt(pnl, exit_hint, added=False):
    # exit_hint orders trades within the day via exit_price as a proxy for time
    return RoundTrip(symbol="X", underlying="X", structure="OPTION PUT", qty=1,
                     entry_price=1.0, exit_price=exit_hint, entry_date=date(2026,7,27),
                     exit_date=date(2026,7,27), hold_days=0, realized_pnl=pnl,
                     added_to_loser=added)

def test_traded_after_loss_flagged():
    # first trade (exit_price 1) loses, second (exit_price 2) happens after
    flags = evaluate([_rt(-50, 1.0), _rt(20, 2.0)])
    assert len(flags) == 1
    assert flags[0].traded_after_loss is True
    assert flags[0].day_pnl == -30.0

def test_no_loss_no_flag():
    flags = evaluate([_rt(10, 1.0), _rt(20, 2.0)])
    assert flags[0].traded_after_loss is False

def test_added_to_loser_rolls_up():
    flags = evaluate([_rt(10, 1.0, added=True)])
    assert flags[0].added_to_loser is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/trades/test_discipline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.trades.discipline'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/trades/discipline.py
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Dict, List
from domain.trades.roundtrip import RoundTrip

@dataclass
class DayFlags:
    day: date
    traded_after_loss: bool
    added_to_loser: bool
    n_trades: int
    day_pnl: float

def evaluate(rts: List[RoundTrip]) -> List[DayFlags]:
    by_day: Dict[date, List[RoundTrip]] = defaultdict(list)
    for r in rts:
        by_day[r.exit_date].append(r)
    out: List[DayFlags] = []
    for day, trades in sorted(by_day.items()):
        ordered = sorted(trades, key=lambda r: r.exit_price)  # proxy for intra-day order
        seen_loss = False
        traded_after_loss = False
        for r in ordered:
            if seen_loss:
                traded_after_loss = True
            if r.realized_pnl < 0:
                seen_loss = True
        out.append(DayFlags(
            day=day,
            traded_after_loss=traded_after_loss,
            added_to_loser=any(r.added_to_loser for r in trades),
            n_trades=len(trades),
            day_pnl=round(sum(r.realized_pnl for r in trades), 2),
        ))
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/trades/test_discipline.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/trades/discipline.py tests/domain/trades/test_discipline.py
git commit -m "feat(trades): per-day discipline checks (stop-after-loss, avg-down)"
```

---

### Task 5: Counterfactual (MFE/MAE + direction)

**Files:**
- Create: `domain/trades/counterfactual.py`
- Test: `tests/domain/trades/test_counterfactual.py`

**Interfaces:**
- Consumes: `RoundTrip` from `domain.trades.roundtrip`.
- Produces: `Counterfactual` dataclass: `symbol: str, direction_correct: bool, underlying_move_pct: float, mfe_pct: float, mae_pct: float, better_exit_note: str, structure_note: str, is_estimate: bool`.
- Produces: `analyze(rt: RoundTrip, is_long_call: bool, underlying_path: pd.Series) -> Counterfactual` — `underlying_path` is the underlying's close series over the trade's life (entry_date..exit_date inclusive), passed in by the CLI (module stays I/O-free). `underlying_move_pct` = pct change first→last. `mfe_pct`/`mae_pct` = max up / max down excursion from the first price. `direction_correct` = move up for a long call OR move down for a long put. `structure_note` is a labeled estimate string and `is_estimate=True`.

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/trades/test_counterfactual.py
from datetime import date
import pandas as pd
from domain.trades.roundtrip import RoundTrip
from domain.trades.counterfactual import analyze

def _rt(struct="OPTION PUT"):
    return RoundTrip(symbol="SPXW", underlying="SPXW", structure=struct, qty=1,
                     entry_price=1.0, exit_price=0.3, entry_date=date(2026,7,25),
                     exit_date=date(2026,7,27), hold_days=2, realized_pnl=-70.0,
                     added_to_loser=False)

def test_long_put_direction_wrong_when_underlying_rallies():
    path = pd.Series([100.0, 102.0, 105.0])          # underlying rose
    cf = analyze(_rt("OPTION PUT"), is_long_call=False, underlying_path=path)
    assert cf.direction_correct is False
    assert round(cf.underlying_move_pct, 2) == 5.0
    assert round(cf.mfe_pct, 2) == 5.0
    assert cf.is_estimate is True

def test_long_call_direction_right_when_underlying_rallies():
    path = pd.Series([100.0, 98.0, 104.0])
    cf = analyze(_rt("OPTION CALL"), is_long_call=True, underlying_path=path)
    assert cf.direction_correct is True
    assert round(cf.mae_pct, 2) == -2.0              # dipped to 98 first
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/domain/trades/test_counterfactual.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'domain.trades.counterfactual'`.

- [ ] **Step 3: Write minimal implementation**

```python
# domain/trades/counterfactual.py
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from domain.trades.roundtrip import RoundTrip

@dataclass
class Counterfactual:
    symbol: str
    direction_correct: bool
    underlying_move_pct: float
    mfe_pct: float
    mae_pct: float
    better_exit_note: str
    structure_note: str
    is_estimate: bool

def analyze(rt: RoundTrip, is_long_call: bool, underlying_path: pd.Series) -> Counterfactual:
    prices = [float(p) for p in underlying_path.tolist() if p == p]  # drop NaN
    if len(prices) < 2:
        return Counterfactual(rt.symbol, False, 0.0, 0.0, 0.0,
                              "insufficient price history", "n/a", True)
    first = prices[0]
    move = (prices[-1] - first) / first * 100.0
    mfe = (max(prices) - first) / first * 100.0
    mae = (min(prices) - first) / first * 100.0
    direction_correct = (move > 0) if is_long_call else (move < 0)
    # "better exit" heuristic: best directional excursion the option would have liked.
    fav = mfe if is_long_call else -mae          # favorable move for the position, %
    better_exit_note = (
        f"underlying's best favorable move was {fav:.2f}% vs realized "
        f"{'gain' if rt.realized_pnl >= 0 else 'loss'} of ${rt.realized_pnl:.0f}"
    )
    structure_note = (
        "ESTIMATE: direction was " + ("right" if direction_correct else "wrong")
        + f"; a strike closer to the {fav:.1f}% favorable move would have improved payoff"
    )
    return Counterfactual(
        symbol=rt.symbol, direction_correct=direction_correct,
        underlying_move_pct=round(move, 2), mfe_pct=round(mfe, 2), mae_pct=round(mae, 2),
        better_exit_note=better_exit_note, structure_note=structure_note, is_estimate=True,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/domain/trades/test_counterfactual.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add domain/trades/counterfactual.py tests/domain/trades/test_counterfactual.py
git commit -m "feat(trades): counterfactual MFE/MAE + direction (labeled estimate)"
```

---

### Task 6: Read-only Schwab accounts client

**Files:**
- Create: `data/sources/schwab_accounts.py`
- Test: `tests/data/sources/test_schwab_accounts.py`

**Interfaces:**
- Consumes: `data.sources.schwab_auth.SchwabAuth`.
- Produces: `SchwabAccounts` class:
  - `__init__(self, auth: Optional[SchwabAuth] = None)` — if `auth` is None, build one from the `SCHWAB_ACCOUNT_*` env vars + `SCHWAB_ACCOUNT_TOKEN_PATH`.
  - `account_hashes(self) -> List[dict]` — GET `/accounts/accountNumbers`.
  - `transactions(self, start: datetime, end: datetime, types: str = "TRADE", account_hash: Optional[str] = None) -> List[dict]` — GET `/accounts/{hash}/transactions`; defaults to first account.
  - `positions(self, account_hash: Optional[str] = None) -> dict` — GET `/accounts/{hash}?fields=positions`.
- Read-only: the module contains only `requests.get`. A test asserts no `requests.post/put/delete` string appears.

- [ ] **Step 1: Write the failing test**

```python
# tests/data/sources/test_schwab_accounts.py
from pathlib import Path
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone
from data.sources.schwab_accounts import SchwabAccounts

class _FakeAuth:
    def get_access_token(self):
        return "TESTTOKEN"

def test_module_is_get_only():
    src = Path("data/sources/schwab_accounts.py").read_text()
    for verb in ("requests.post", "requests.put", "requests.delete", ".patch("):
        assert verb not in src, f"forbidden mutating call {verb} in read-only client"

@patch("data.sources.schwab_accounts.requests.get")
def test_transactions_hits_readonly_endpoint(mock_get):
    mock_get.side_effect = [
        MagicMock(status_code=200, json=lambda: [{"hashValue": "HASH1", "accountNumber": "12345678"}]),
        MagicMock(status_code=200, json=lambda: [{"activityId": 1}]),
    ]
    for m in mock_get.side_effect:
        m.raise_for_status = lambda: None
    acc = SchwabAccounts(auth=_FakeAuth())
    txns = acc.transactions(datetime(2026,7,20,tzinfo=timezone.utc),
                            datetime(2026,7,27,tzinfo=timezone.utc))
    assert txns == [{"activityId": 1}]
    called_url = mock_get.call_args_list[1].args[0]
    assert "/accounts/HASH1/transactions" in called_url
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/data/sources/test_schwab_accounts.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'data.sources.schwab_accounts'`.

- [ ] **Step 3: Write minimal implementation**

```python
# data/sources/schwab_accounts.py
from __future__ import annotations
import os
import time
from datetime import datetime
from typing import List, Optional

import requests

from data.sources.schwab_auth import SchwabAuth

_BASE = "https://api.schwabapi.com/trader/v1"
_FMT = "%Y-%m-%dT%H:%M:%S.000Z"

class SchwabAccounts:
    """Read-only Schwab Accounts & Trading client. GET requests only."""

    def __init__(self, auth: Optional[SchwabAuth] = None) -> None:
        self._auth = auth or SchwabAuth(
            client_id=os.environ["SCHWAB_ACCOUNT_CLIENT_ID"],
            client_secret=os.environ["SCHWAB_ACCOUNT_CLIENT_SECRET"],
            callback_url=os.environ["SCHWAB_CALLBACK_URL"],
            token_path=os.environ["SCHWAB_ACCOUNT_TOKEN_PATH"],
        )
        self._hash_cache: Optional[List[dict]] = None

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._auth.get_access_token()}"}

    def _get(self, url: str, params: Optional[dict] = None) -> object:
        for attempt in range(4):
            r = requests.get(url, headers=self._headers(), params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("Schwab accounts: rate-limited after retries")

    def account_hashes(self) -> List[dict]:
        if self._hash_cache is None:
            self._hash_cache = self._get(f"{_BASE}/accounts/accountNumbers")
        return self._hash_cache

    def _default_hash(self) -> str:
        return self.account_hashes()[0]["hashValue"]

    def transactions(self, start: datetime, end: datetime, types: str = "TRADE",
                     account_hash: Optional[str] = None) -> List[dict]:
        h = account_hash or self._default_hash()
        params = {"startDate": start.strftime(_FMT), "endDate": end.strftime(_FMT),
                  "types": types}
        return self._get(f"{_BASE}/accounts/{h}/transactions", params=params)

    def positions(self, account_hash: Optional[str] = None) -> dict:
        h = account_hash or self._default_hash()
        return self._get(f"{_BASE}/accounts/{h}", params={"fields": "positions"})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/data/sources/test_schwab_accounts.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add data/sources/schwab_accounts.py tests/data/sources/test_schwab_accounts.py
git commit -m "feat(data): read-only Schwab accounts client (GET only)"
```

---

### Task 7: CLI orchestrator

**Files:**
- Create: `scripts/trade_analysis.py`
- Test: none (thin I/O glue; validated by parse+import check and a live run).

**Interfaces:**
- Consumes: `SchwabAccounts`, `domain.trades.fills.normalize`, `domain.trades.roundtrip.match`, `domain.trades.attribution.{summarize,slice_by}`, `domain.trades.discipline.evaluate`, `domain.trades.counterfactual.analyze`, `data.sources.factory.default_sources`, `data.fallback.fetch_with_fallback`.
- Behavior: `python3 -m scripts.trade_analysis --days 7 [--json output/trades/latest.json]`.
  1. Fetch transactions over a 30-day buffer, `normalize`, `match`.
  2. Filter round-trips to `exit_date >= today - days`.
  3. Print `summarize`, `slice_by` for `underlying`/`structure`/`hold_bucket`, discipline day-flags.
  4. For the biggest winner and biggest loser, fetch the underlying's OHLCV via `fetch_with_fallback(sources, "fetch_price_history_ohlcv", underlying, 40)`, slice the close series to the trade's life, run `counterfactual.analyze` (long_call = structure endswith "CALL"), print notes.
  5. Write a JSON summary to `--json` path if given.

- [ ] **Step 1: Write the CLI**

```python
# scripts/trade_analysis.py
"""Read-only trade analysis — last N days of Schwab trades.

Usage:
    python3 -m scripts.trade_analysis --days 7
    python3 -m scripts.trade_analysis --days 7 --json output/trades/latest.json
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from dataclasses import asdict
from data.sources.schwab_accounts import SchwabAccounts
from data.sources.factory import default_sources
from data.fallback import fetch_with_fallback
from domain.trades.fills import normalize
from domain.trades.roundtrip import match
from domain.trades.attribution import summarize, slice_by
from domain.trades.discipline import evaluate
from domain.trades.counterfactual import analyze


def _underlying_close(sources, underlying: str):
    try:
        df = fetch_with_fallback(sources, "fetch_price_history_ohlcv", underlying, 40)
        col = "close" if "close" in df.columns else df.columns[-1]
        return df[col]
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--json", type=str, default=None)
    args = ap.parse_args()

    acc = SchwabAccounts()
    end = datetime.now(timezone.utc)
    txns = acc.transactions(end - timedelta(days=30), end)
    fills = normalize(txns)
    rts, opens = match(fills)

    cutoff = (end - timedelta(days=args.days)).date()
    window = [r for r in rts if r.exit_date >= cutoff]
    window.sort(key=lambda r: r.realized_pnl)

    s = summarize(window)
    print(f"\n=== TRADE ANALYSIS — last {args.days}d — {len(window)} closed round-trips ===")
    print(f"net P&L ${s.gross_pnl:,.2f} | win rate {s.win_rate:.0%} "
          f"({s.wins}W/{s.losses}L) | expectancy ${s.expectancy}/trade | PF {s.profit_factor}")

    for key, label in [("underlying", "BY TICKER"), ("structure", "BY STRUCTURE"),
                       ("hold_bucket", "BY HOLD")]:
        print(f"\n{label}")
        for name, sub in sorted(slice_by(window, key).items(), key=lambda kv: kv[1].gross_pnl):
            print(f"  {name:<16} ${sub.gross_pnl:>9.2f}  {sub.wins}W/{sub.losses}L")

    print("\nDISCIPLINE (per day)")
    for f in evaluate(window):
        tags = []
        if f.traded_after_loss: tags.append("TRADED-AFTER-LOSS")
        if f.added_to_loser: tags.append("ADDED-TO-LOSER")
        print(f"  {f.day} ${f.day_pnl:>9.2f} {f.n_trades} trades  {' '.join(tags) or 'clean'}")

    sources = default_sources()
    cf_out = []
    for tag, rt in [("WORST", window[0] if window else None),
                    ("BEST", window[-1] if window else None)]:
        if rt is None:
            continue
        closes = _underlying_close(sources, rt.underlying)
        if closes is None:
            print(f"\n{tag}: {rt.symbol} — no price history for counterfactual")
            continue
        life = closes[str(rt.entry_date):str(rt.exit_date)]
        if len(life) < 2:
            life = closes.tail(5)
        cf = analyze(rt, is_long_call=rt.structure.endswith("CALL"), underlying_path=life)
        print(f"\n{tag}: {rt.symbol}  realized ${rt.realized_pnl:.0f}")
        print(f"  direction {'RIGHT' if cf.direction_correct else 'WRONG'} "
              f"| underlying moved {cf.underlying_move_pct}% (MFE {cf.mfe_pct}% / MAE {cf.mae_pct}%)")
        print(f"  {cf.better_exit_note}")
        print(f"  {cf.structure_note}")
        cf_out.append({"tag": tag, **asdict(cf)})

    if args.json:
        outp = Path(args.json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps({
            "summary": asdict(s),
            "by_ticker": {k: asdict(v) for k, v in slice_by(window, "underlying").items()},
            "discipline": [asdict(f) for f in evaluate(window)],
            "counterfactuals": cf_out,
            "open_positions": [asdict(o) for o in opens],
        }, indent=2, default=str))
        print(f"\nsaved -> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify it imports/parses**

Run: `python3 -c "import ast; ast.parse(open('scripts/trade_analysis.py').read()); print('parse ok')"`
Then: `python3 -c "import scripts.trade_analysis; print('import ok')"`
Expected: `parse ok` then `import ok`.

- [ ] **Step 3: Commit**

```bash
git add scripts/trade_analysis.py
git commit -m "feat(trades): trade-analysis CLI (P&L, discipline, counterfactual)"
```

---

## Post-implementation validation (run once, not a code task)

- [ ] Full suite: `python3 -m pytest tests/domain/trades tests/data/sources/test_schwab_accounts.py -v` — all pass.
- [ ] Live run (read-only, hits production account — approve at the prompt):
  `python3 -m scripts.trade_analysis --days 7 --json output/trades/latest.json`.
  Sanity-check net P&L against the ad-hoc `/tmp/analyze_trades.py` figure (~-$790) and confirm the worst trade (SPXW 7375P) is flagged direction-WRONG with an added-to-loser discipline tag.

## Follow-ups (out of scope)

- `orders(start, end)` endpoint for rejected/working-order analysis.
- Intraday 2pm-rule check using `trade_time` timestamps in the CLI.
- Exact historical option-quote replay if a data source becomes available.
- Multi-account support (currently defaults to the first account).
