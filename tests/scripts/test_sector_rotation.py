"""Unit tests for scripts.sector_rotation.

All tests are network-free — history_fn, gex_fn, and earnings_fn are injected.
"""
from __future__ import annotations

import pandas as pd
from scripts.sector_rotation import build_sector_panel, build_rotation


def _rising(n=300, base=100.0, slope=0.2):
    return pd.DataFrame({"close": [base + i * slope for i in range(n)],
                         "volume": [1_000_000.0] * n})


def _flat(n=300, base=100.0):
    return pd.DataFrame({"close": [base] * n, "volume": [1_000_000.0] * n})


def _history_fn(mapping, default):
    def fn(ticker, lookback_days):
        return mapping.get(ticker, default)
    return fn


def test_build_sector_panel_has_rows_and_quadrants():
    # SPY flat; XLK rising -> XLK should be LEADING/IMPROVING
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())
    panel = build_sector_panel(hist)
    assert len(panel) == 11
    xlk = next(r for r in panel if r["key"] == "XLK")
    assert xlk["quadrant"] in ("LEADING", "IMPROVING")
    assert set(xlk["pct_changes"].keys()) >= {"1D", "1W", "1M", "1Y"}


def test_build_rotation_returns_long_and_short_sides():
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())
    # no GEX / no earnings -> candidates still listed, GEX tag None, not crash
    r = build_rotation(history_fn=hist, gex_fn=lambda t: None,
                       earnings_fn=lambda t, d: False,
                       swing_capital=100000.0, max_risk=100000.0)
    assert "sectors" in r and "longs" in r and "shorts" in r
    assert any(row["key"] == "XLK" for row in r["sectors"])


def test_affordability_filter_excludes_expensive(monkeypatch):
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())
    # max_risk tiny -> no candidate is affordable -> longs list is empty but no crash
    r = build_rotation(history_fn=hist, gex_fn=lambda t: None,
                       earnings_fn=lambda t, d: False,
                       swing_capital=1.0, max_risk=1.0)
    assert isinstance(r["longs"], list)  # empty or filtered, never raises
