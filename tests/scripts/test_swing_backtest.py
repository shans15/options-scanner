import pandas as pd
import pytest
from scripts.swing_backtest import simulate_hold, run_swing_backtest
from domain.swing.regime import classify_regime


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


# ---------------------------------------------------------------------------
# NEUTRAL regime exclusion from A/B cohorts
# ---------------------------------------------------------------------------

def _stub_loader_bars():
    """Returns 30 flat bars at 100 so the hold simulation always time-stops."""
    return _bars([100.0] * 30)


def _make_rows_with_neutral():
    """Build three rows: one MOMENTUM, one REVERSION, one NEUTRAL.

    NEUTRAL conditions per classify_regime: pth_value in mid range and
    turn_pct in mid range (e.g. pth=0.80, turn=50 → NEUTRAL).
    Verify each regime before returning so the test is self-contained.
    """
    assert classify_regime(0.95, 80) == "MOMENTUM"
    assert classify_regime(0.70, 20) == "REVERSION"
    assert classify_regime(0.80, 50) == "NEUTRAL"

    momentum_row = {
        "ticker": "AAPL",
        "date": "2026-01-02",
        "entry": 100.0,
        "target": 104.0,
        "stop": 97.6,
        "direction": "bullish",
        "regime": "MOMENTUM",
        "setup_name": "compression_breakout",  # MOMENTUM setup → fits
    }
    reversion_row = {
        "ticker": "MSFT",
        "date": "2026-01-02",
        "entry": 100.0,
        "target": 102.0,
        "stop": 97.6,
        "direction": "bullish",
        "regime": "REVERSION",
        "setup_name": "compression_breakout",  # MOMENTUM setup → conflicts
    }
    neutral_row = {
        "ticker": "NVDA",
        "date": "2026-01-02",
        "entry": 100.0,
        "target": 102.0,
        "stop": 97.6,
        "direction": "bullish",
        "regime": "NEUTRAL",
        "setup_name": "compression_breakout",
    }
    return [momentum_row, reversion_row, neutral_row]


def test_neutral_row_excluded_from_both_cohorts():
    """NEUTRAL-regime rows must appear in NEITHER matched NOR conflicting cohorts."""
    rows = _make_rows_with_neutral()

    def loader(ticker, as_of_date):
        return _stub_loader_bars()

    results = run_swing_backtest(rows, loader)

    # matched (A) + conflicting (B) must not include the NEUTRAL row
    # We have 3 rows: MOMENTUM fits, REVERSION conflicts, NEUTRAL skipped
    assert results["matched"]["n"] == 1, (
        f"Expected 1 matched (MOMENTUM fit), got {results['matched']['n']}"
    )
    assert results["conflicting"]["n"] == 1, (
        f"Expected 1 conflicting (REVERSION row with MOMENTUM setup), got {results['conflicting']['n']}"
    )

    # Total raw records must NOT include the NEUTRAL row
    neutral_in_raw = [r for r in results["raw"] if r["regime"] == "NEUTRAL"]
    assert neutral_in_raw == [], (
        f"NEUTRAL rows must not appear in raw output, found: {neutral_in_raw}"
    )

    # skipped_neutral counter must be 1
    assert results.get("skipped_neutral") == 1, (
        f"Expected skipped_neutral=1, got {results.get('skipped_neutral')}"
    )
