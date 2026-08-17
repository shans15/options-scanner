from __future__ import annotations

from domain.gex.compute import GexContext, total_gex, top_zones


def flip_from_profile(per_strike: dict[float, float]) -> float | None:
    """Strike where the cumulative-by-strike GEX profile changes sign.
    v1 proxy for the gamma-flip level (UW-native per-strike can't be re-priced
    at other spots like the chain can). Linear interpolation; None if no sign
    change. The MR regime factor does not use flip — only leaderboard code does."""
    if not per_strike:
        return None
    items = sorted(per_strike.items())
    cum = 0.0
    prev_k: float | None = None
    prev_cum: float | None = None
    for k, v in items:
        cum += v
        if prev_cum is not None and (prev_cum < 0) != (cum < 0):
            if cum != prev_cum:
                return prev_k + (k - prev_k) * (0.0 - prev_cum) / (cum - prev_cum)
            return k
        prev_k, prev_cum = k, cum
    return None


def build_context_uw(
    ticker: str,
    spot: float,
    per_strike: dict[float, float],
    n_zones: int = 5,
    zone_max_distance_pct: float = 0.05,
) -> GexContext:
    """Build the standard GexContext from a UW native per-strike GEX dict."""
    supply, demand = top_zones(per_strike, spot, n=n_zones, max_distance_pct=zone_max_distance_pct)
    return GexContext(
        ticker=ticker,
        spot=spot,
        total_gex_dollars=total_gex(per_strike),
        gamma_flip_level=flip_from_profile(per_strike),
        supply_zones=supply,
        demand_zones=demand,
        chain_size=len(per_strike),
    )
