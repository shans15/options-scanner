from __future__ import annotations


def hold_plan(regime: str) -> dict:
    if regime == "REVERSION":
        return {"hold_days": (2, 5), "dte": (7, 14), "delta": (0.40, 0.55),
                "exit": "mean/VWAP target or 5-day time-stop"}
    if regime == "MOMENTUM":
        return {"hold_days": (5, 20), "dte": (21, 45), "delta": (0.45, 0.60),
                "exit": "trend-break / trailing stop / target"}
    return {"hold_days": (0, 0), "dte": (0, 0), "delta": (0.0, 0.0), "exit": "n/a"}
