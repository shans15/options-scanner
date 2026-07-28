from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from typing import Deque, Dict, List, Optional, Tuple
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
    expiry: Optional[date]
    structure: str
    entry_time: str
    cash_per: float

def _structure(f: Fill) -> str:
    return f"OPTION {f.put_call}" if f.strike is not None else "EQUITY"

def match(fills: List[Fill]) -> Tuple[List[RoundTrip], List[OpenLot]]:
    # Per-symbol FIFO queues of open lots: each entry is a dict with remaining qty.
    lots: Dict[str, Deque[dict]] = defaultdict(deque)
    round_trips: List[RoundTrip] = []
    # Sort: date first, then OPEN before CLOSE within the same day so every open lot
    # exists before any same-day close tries to consume it (Schwab returns newest-first,
    # so a close can appear before its open in the raw list), then by trade_time, then
    # original index for deterministic FIFO stability.
    ordered = sorted(
        enumerate(fills),
        key=lambda iv: (iv[1].trade_date, 0 if iv[1].side == "OPEN" else 1, iv[1].trade_time, iv[0]),
    )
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
    open_lots = [OpenLot(sym, l["f"].underlying, l["qty"], l["price"], l["date"],
                         expiry=l["f"].expiry, structure=_structure(l["f"]),
                         entry_time=l["f"].trade_time, cash_per=l["cash_per"])
                 for sym, q in lots.items() for l in q if l["qty"] > 1e-9]
    return round_trips, open_lots


def realize_expired(open_lots: List[OpenLot], as_of: date) -> Tuple[List[RoundTrip], List[OpenLot]]:
    """Long option lots whose expiry has passed with no closing trade expired
    worthless (Schwab emits no expiration txn). Realize each at $0 = full premium lost.
    Non-expired and non-option (equity) lots stay open. ITM cash-settled expirations
    are approximated as worthless (conservative; data carries no settlement record)."""
    expired: List[RoundTrip] = []
    still_open: List[OpenLot] = []
    for o in open_lots:
        if o.expiry is not None and o.expiry < as_of:
            expired.append(RoundTrip(
                symbol=o.symbol, underlying=o.underlying, structure=o.structure,
                qty=o.qty, entry_price=o.entry_price, exit_price=0.0,
                entry_date=o.entry_date, exit_date=o.expiry,
                entry_time=o.entry_time, exit_time=o.expiry.isoformat(),
                hold_days=(o.expiry - o.entry_date).days,
                realized_pnl=round(o.qty * o.cash_per, 2), added_to_loser=False))
        else:
            still_open.append(o)
    return expired, still_open
