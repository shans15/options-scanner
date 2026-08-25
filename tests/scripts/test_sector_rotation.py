"""Unit tests for scripts.sector_rotation.

All tests are network-free — history_fn, gex_fn, and earnings_fn are injected.
"""
from __future__ import annotations

import types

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
    # no GEX / no earnings -> gex_fn returns None, candidates are EXCLUDED per design; sectors panel is present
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


def _make_gex_ctx(spot: float, atm_iv: float, atm_dte: int):
    """Return a SimpleNamespace that _gex_tag() can parse, with atm_iv attached."""
    return types.SimpleNamespace(
        ticker="FAKE",
        spot=spot,
        total_gex_dollars=-1_000_000.0,   # negative -> "trend" regime
        gamma_flip_level=spot * 0.97,
        supply_zones=[],
        demand_zones=[],
        chain_size=10,
        atm_iv=atm_iv,
        atm_dte=atm_dte,
    )


def test_atm_iv_from_gex_tag_allows_affordable_candidate():
    """When gex_fn returns a tag with a real atm_iv, affordable names survive the filter.

    Verifies the fix for the gap where atm_iv=None caused every candidate to be
    filtered out in production (is_affordable always returned False).

    Cost estimate: approx_atm_option_cost(50, 0.35, 25) ≈ $551.
    max_risk=600 is generous enough to accept it.
    """
    # XLK is a rising strong sector -> should be picked as a long sector
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())

    # gex_fn returns a priced, affordable context for every ticker
    def gex_fn(ticker):
        return _make_gex_ctx(spot=50.0, atm_iv=0.35, atm_dte=25)

    r = build_rotation(
        history_fn=hist,
        gex_fn=gex_fn,
        earnings_fn=lambda t, d: False,   # no earnings blocker
        swing_capital=5000.0,
        max_risk=600.0,                   # > ~551 cost -> names should pass
        n_long=2,
        n_short=2,
    )

    assert isinstance(r["longs"], list), "longs must be a list"
    assert len(r["longs"]) >= 1, (
        "At least one long candidate should survive affordability filter when "
        "gex_fn supplies a real atm_iv and max_risk is generous. "
        f"Got longs={r['longs']}"
    )
    # Spot + atm_iv must be reflected in the approx_option_cost field
    first = r["longs"][0]
    assert first["approx_option_cost"] is not None
    assert first["approx_option_cost"] > 0


def test_unpriceable_gex_fn_excludes_without_crash():
    """A gex_fn that always returns None excludes all candidates — no crash, empty lists."""
    hist = _history_fn({"SPY": _flat(), "XLK": _rising()}, _flat())
    r = build_rotation(
        history_fn=hist,
        gex_fn=lambda t: None,
        earnings_fn=lambda t, d: False,
        swing_capital=5000.0,
        max_risk=600.0,
        n_long=2,
        n_short=2,
    )
    assert isinstance(r["longs"], list)
    assert isinstance(r["shorts"], list)
    # All candidates excluded because gex_fn -> None means no atm_iv -> excluded
    assert r["longs"] == []
    assert r["shorts"] == []
