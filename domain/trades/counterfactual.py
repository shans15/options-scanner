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
