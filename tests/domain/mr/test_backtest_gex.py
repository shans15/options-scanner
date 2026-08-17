import pandas as pd
from domain.mr.backtest import walk_forward


def _bars():
    idx = pd.date_range("2026-08-14 13:30", periods=80, freq="5min", tz="UTC")
    # a stretched-then-revert intraday path so the scanner can fire
    import numpy as np
    close = pd.Series(500 + np.concatenate([np.linspace(0, 5, 40), np.linspace(5, 0, 40)]), index=idx)
    return pd.DataFrame({"open": close, "high": close + 0.2, "low": close - 0.2,
                         "close": close, "volume": 1000}, index=idx)


def test_regime_fn_overrides_approximation():
    bars = _bars()
    vix = pd.Series([16.0] * len(bars), index=bars.index)
    seen = {}
    def regime_fn(ticker, day):
        seen["called"] = (ticker, str(day))
        return "POSITIVE"
    trades = walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=regime_fn)
    assert seen.get("called") is not None
    # every trade this day should carry the injected regime
    assert all(getattr(t, "regime", None) == "POSITIVE" for t in trades) or trades == []


def test_regime_fn_error_falls_back_to_approx():
    bars = _bars()
    vix = pd.Series([16.0] * len(bars), index=bars.index)
    def boom(ticker, day):
        raise RuntimeError("no UW")
    # must not raise; produces trades (or none) using the approximation
    walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=boom)


def test_default_matches_baseline():
    bars = _bars()
    vix = pd.Series([16.0] * len(bars), index=bars.index)
    a = walk_forward(ticker="SPY", bars=bars, vix_series=vix)
    b = walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=None)
    assert [getattr(t, "regime", None) for t in a] == [getattr(t, "regime", None) for t in b]
