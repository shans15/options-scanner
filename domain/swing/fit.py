from __future__ import annotations

_SETUP_CLASS = {
    "compression_breakout": "MOMENTUM",
    "stage_2_breakout": "MOMENTUM",
    "pullback_in_trend": "MOMENTUM",
    "failed_breakdown_reversal": "REVERSION",
}


def setup_fits_regime(setup_name: str, regime: str) -> bool:
    """True only if the setup's class matches a tradeable (non-NEUTRAL) regime."""
    return regime in ("MOMENTUM", "REVERSION") and _SETUP_CLASS.get(setup_name) == regime
