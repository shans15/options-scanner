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
