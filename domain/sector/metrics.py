from __future__ import annotations
import pandas as pd

HORIZONS = {"1D": 1, "1W": 5, "2W": 10, "1M": 21, "3M": 63, "6M": 126, "1Y": 252}


def pct_change_over(closes, n: int) -> float | None:
    if closes is None or len(closes) <= n:
        return None
    prev = float(closes.iloc[-1 - n])
    if prev == 0.0:
        return None
    return (float(closes.iloc[-1]) / prev - 1.0) * 100.0


def pct_changes(closes) -> dict[str, float | None]:
    return {label: pct_change_over(closes, n) for label, n in HORIZONS.items()}


def volume_change(volumes, window: int = 20) -> float | None:
    if volumes is None or len(volumes) <= window:
        return None
    avg = float(volumes.iloc[-1 - window:-1].mean())
    if avg == 0.0:
        return None
    return float(volumes.iloc[-1]) / avg - 1.0


def relative_strength(sec_closes, spy_closes, n: int) -> float | None:
    a = pct_change_over(sec_closes, n)
    b = pct_change_over(spy_closes, n)
    if a is None or b is None:
        return None
    return a - b
