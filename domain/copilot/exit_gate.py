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
