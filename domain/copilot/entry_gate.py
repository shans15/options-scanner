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
