from __future__ import annotations


def risk_pct(realized_vol_20d: float, vol_ref: float, base: float = 0.01,
             lo: float = 0.0025, hi: float = 0.02, vix_regime: str | None = None) -> float:
    if realized_vol_20d <= 0:
        return base
    r = base * vol_ref / realized_vol_20d
    if vix_regime == "expansion":
        r *= 0.5
    return max(lo, min(hi, r))


def contracts(account: float, risk_pct_value: float, entry: float, stop: float,
              mult: int = 100) -> int:
    per = abs(entry - stop) * mult
    return int(account * risk_pct_value / per) if per > 0 else 0
