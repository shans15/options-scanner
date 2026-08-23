import pandas as pd
from scripts.swing_backtest import simulate_hold


def _bars(prices):
    idx = pd.date_range("2026-01-02", periods=len(prices), freq="B")
    s = pd.Series(prices, index=idx)
    return pd.DataFrame({"open": s, "high": s * 1.001, "low": s * 0.999, "close": s}, index=idx)


def test_hits_target():
    # bullish, entry 100, target 106, stop 97; price rises to 107 on day 3
    r = simulate_hold(100, 106, 97, hold_max_days=5, forward_bars=_bars([101,103,107,108]), direction="bullish")
    assert r["outcome"] == "target" and r["pnl_R"] > 0


def test_hits_stop():
    r = simulate_hold(100, 106, 97, hold_max_days=5, forward_bars=_bars([99,96,95]), direction="bullish")
    assert r["outcome"] == "stop" and r["pnl_R"] < 0


def test_time_stop():
    r = simulate_hold(100, 106, 97, hold_max_days=3, forward_bars=_bars([100.5,101,101.5,102,103]),
                      direction="bullish")
    assert r["outcome"] == "time"
