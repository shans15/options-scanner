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
    entry_time: str
    exit_time: str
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
            # averaging DOWN: new open >10% cheaper than the cheapest existing lot = added to loser
            if q and f.price < min(l["price"] for l in q) * 0.9:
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
                    entry_time=lot["f"].trade_time, exit_time=f.trade_time,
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
