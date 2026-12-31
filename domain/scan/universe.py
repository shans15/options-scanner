"""Focused liquid optionable universe for the RVOL midday discovery scan:
the curated liquid list unioned with the user's traded single names, minus
index/no-volume roots (which have no share volume for RVOL)."""
from __future__ import annotations

from pipeline.universe import KNOWN_GOOD_FALLBACK

_TRADED = ["HOOD", "NFLX", "ORCL", "NOW", "UBER", "UPS", "VLO", "XOM",
           "DXCM", "CSCO", "INTC", "C", "CHTR", "NKE", "GOOG"]
_EXCLUDE = {"$SPX", "SPXW", "XSP", "$NDX", "$RUT", "$VIX"}

_seen: dict = {}
for _t in list(KNOWN_GOOD_FALLBACK) + _TRADED:
    if _t not in _EXCLUDE and _t not in _seen:
        _seen[_t] = True
RVOL_UNIVERSE = list(_seen.keys())
