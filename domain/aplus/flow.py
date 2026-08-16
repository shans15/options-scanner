from __future__ import annotations

import math


def _ols_slope(ys: list[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / denom


def score_flow_slope(
    series: list[float | None] | None,
    setup_direction: str,
    window: int = 6,
) -> float:
    """Direction-aware flow score in [0, 10] from trailing daily net premium.

    Pure. Rising net premium confirms a bullish setup (high score); falling
    confirms a bearish setup. Neutral 5.0 when there is too little signal.
    """
    vals = []
    for x in (series or []):
        if x is None:
            continue
        try:
            vals.append(float(x))
        except (TypeError, ValueError):
            continue
    vals = vals[-window:]
    if len(vals) < 3:
        return 5.0
    scale = sum(abs(v) for v in vals) / len(vals)
    if scale == 0 or not math.isfinite(scale):
        return 5.0

    # Normalize to make slopes comparable across tickers of different sizes
    norm = [v / scale for v in vals]

    slope = _ols_slope(norm) * (len(norm) - 1)
    aligned = slope if setup_direction == "bullish" else -slope
    score = 5.0 + max(-1.0, min(1.0, aligned)) * 5.0

    # bounded acceleration tie-breaker (+/-1) when a full window is present
    if len(vals) >= 6:
        first_a = _ols_slope(norm[:3]) * 2
        last_a = _ols_slope(norm[3:]) * 2
        if setup_direction != "bullish":
            first_a, last_a = -first_a, -last_a
        if last_a > first_a and last_a > 0:
            score += 1.0
        elif last_a < first_a and last_a < 0:
            score -= 1.0

    return max(0.0, min(10.0, score))
