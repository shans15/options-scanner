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


# --- bearish mirror path (separate branch: bar.low <= target / bar.high >= stop) ---

def test_bearish_hits_target():
    # bearish, entry 100, target 94 (below), stop 103 (above); price falls to 93 on day 3
    r = simulate_hold(100, 94, 103, hold_max_days=5,
                      forward_bars=_bars([99, 97, 93, 92]), direction="bearish")
    assert r["outcome"] == "target" and r["pnl_R"] > 0


def test_bearish_hits_stop():
    # bearish; price rises above stop 103 on day 2
    r = simulate_hold(100, 94, 103, hold_max_days=5,
                      forward_bars=_bars([101, 104, 105]), direction="bearish")
    assert r["outcome"] == "stop" and r["pnl_R"] < 0


def test_bearish_time_stop_profit():
    # bearish; neither level hit within window, drifts down -> positive pnl_R at time-stop
    r = simulate_hold(100, 94, 103, hold_max_days=3,
                      forward_bars=_bars([99.5, 99, 98.5, 98, 97]), direction="bearish")
    assert r["outcome"] == "time" and r["pnl_R"] > 0
