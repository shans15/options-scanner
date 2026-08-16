from unittest.mock import MagicMock

import scripts.aplus_backtest_90d as bt


def _helpers():
    # minimal helpers; grade_row tolerates neutral macro when slices are short
    import pandas as pd
    empty = pd.DataFrame({"close": []})
    return {"spy": empty, "sector_dfs": {}, "vix_series": pd.Series(dtype=float)}


def _row(direction="bullish"):
    return {
        "as_of": "2026-08-14", "ticker": "AAPL", "setup_name": "compression_breakout",
        "direction": direction, "strength": 0.9, "spot_at_setup": 200.0,
        "vix_at_setup": 15.0, "vix_regime": "neutral",
        "weekly_ribbon_agreement": "True", "pct_change_1w": 0.02, "pct_change_4w": 0.05,
        "correct_1d": "True", "correct_5d": "True",
    }


def test_flow_off_matches_baseline():
    graded_off = bt.grade_row(_row(), _helpers(), flow_enabled=False)
    graded_default = bt.grade_row(_row(), _helpers())
    assert graded_off["composite_score"] == graded_default["composite_score"]


def test_flow_on_uses_client_series_and_shifts_technical():
    client = MagicMock()
    client.net_premium_series.return_value = [1, 2, 3, 4, 5, 6]   # rising, aligned bullish
    up = bt.grade_row(_row("bullish"), _helpers(), flow_enabled=True, flow_client=client)
    client.net_premium_series.return_value = [6, 5, 4, 3, 2, 1]   # falling, conflicting
    down = bt.grade_row(_row("bullish"), _helpers(), flow_enabled=True, flow_client=client)
    assert up["cat_technical"] > down["cat_technical"]
    assert client.net_premium_series.called


def test_flow_client_error_abstains_to_baseline():
    client = MagicMock()
    client.net_premium_series.side_effect = RuntimeError("boom")
    graded = bt.grade_row(_row(), _helpers(), flow_enabled=True, flow_client=client)
    baseline = bt.grade_row(_row(), _helpers(), flow_enabled=False)
    assert graded["cat_technical"] == baseline["cat_technical"]  # abstained to 5.0 neutral
