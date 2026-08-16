import json
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

from scripts.aplus_watchlist import render_watchlist


def _write_scan(tmp_path):
    scan = {"candidates": [{
        "contract": {"ticker": "AAPL", "spot_price": 200.0, "bid": 0.99, "ask": 1.01,
                     "implied_volatility": 0.25, "volume": 1000, "open_interest": 2000},
        "strategy": "long_call", "setup_name": "compression_breakout",
        "setup_direction": "bullish", "setup_strength": 0.9,
        "weekly_ribbon_agreement": True, "pct_change_1w": 0.02, "pct_change_4w": 0.05,
        "vix_regime": "neutral", "vix_pct_vs_7d": 0.0,
    }]}
    p = tmp_path / "scan.json"
    p.write_text(json.dumps(scan))
    return p


def test_flow_enabled_attaches_series(tmp_path, monkeypatch):
    # avoid the earnings network call
    monkeypatch.setattr("scripts.aplus_watchlist._fetch_days_to_earnings", lambda t: 10)
    client = MagicMock()
    client.net_premium_series.return_value = [1, 2, 3, 4, 5, 6]
    captured = {}
    import scripts.aplus_watchlist as mod
    orig = mod.extract_features
    def fake_extract(cand, mc, days_to_earnings=None):
        captured["cand"] = cand
        return orig(cand, mc, days_to_earnings=days_to_earnings)
    monkeypatch.setattr(mod, "extract_features", fake_extract)

    render_watchlist(_write_scan(tmp_path), tmp_path, today=date(2026, 8, 14),
                     flow_enabled=True, flow_client=client)
    assert captured["cand"]["flow_net_prem_series"] == [1, 2, 3, 4, 5, 6]
    assert client.net_premium_series.called


def test_flow_client_error_abstains(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.aplus_watchlist._fetch_days_to_earnings", lambda t: 10)
    client = MagicMock()
    client.net_premium_series.side_effect = RuntimeError("boom")
    # must not raise, and must still produce output
    render_watchlist(_write_scan(tmp_path), tmp_path, today=date(2026, 8, 14),
                     flow_enabled=True, flow_client=client)
    assert (tmp_path / "latest.json").exists()


def test_flow_disabled_makes_no_client(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.aplus_watchlist._fetch_days_to_earnings", lambda t: 10)
    # flow_enabled False must not require or call a client
    render_watchlist(_write_scan(tmp_path), tmp_path, today=date(2026, 8, 14),
                     flow_enabled=False)
    assert (tmp_path / "latest.json").exists()
