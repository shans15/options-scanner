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
