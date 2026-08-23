from __future__ import annotations


def pth(close: float, high_252d: float) -> float:
    """Price-to-52-week-high ratio in [0,1]. 0.0 if high is missing."""
    return close / high_252d if high_252d else 0.0


def turnover_pct(today_dollar_vol: float, trailing_60d: list[float]) -> float:
    """Percentile of today's dollar volume vs the trailing distribution. 50 if empty."""
    if not trailing_60d:
        return 50.0
    below = sum(1 for v in trailing_60d if v <= today_dollar_vol)
    return below / len(trailing_60d) * 100.0


def classify_regime(pth_value: float, turn_pct: float) -> str:
    if pth_value >= 0.90 and turn_pct >= 66:
        return "MOMENTUM"
    if pth_value <= 0.75 and turn_pct <= 33:
        return "REVERSION"
    return "NEUTRAL"
