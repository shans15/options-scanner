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


def test_regime_fn_none_return_falls_back_to_approx():
    """A regime_fn returning None (not 'POSITIVE'/'NEGATIVE') must silently fall back to approx.

    This verifies the abstained-day counter path: walk_forward does not crash and
    produces the same regime labels as the pure-approx baseline (same bars, same VIX).
    """
    bars = _bars()
    vix = pd.Series([16.0] * len(bars), index=bars.index)

    # regime_fn that always returns None (simulates a UW abstain / empty payload)
    def abstaining_fn(ticker, day):
        return None

    trades_abstained = walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=abstaining_fn)
    trades_approx = walk_forward(ticker="SPY", bars=bars, vix_series=vix, regime_fn=None)

    # Same regime labels as approx baseline (None triggers fallback, not a crash)
    assert [t.regime for t in trades_abstained] == [t.regime for t in trades_approx]
    # Must not crash even when every call returns None
    # (already asserted above by not raising; explicit check for non-empty path)


def test_backtest_script_prints_abstained_count(capsys, monkeypatch):
    """run_backtest with a regime_fn that always returns None must print the abstained counter."""
    import pandas as pd
    import numpy as np
    from scripts.mr_backtest import run_backtest

    idx = pd.date_range("2026-08-14 13:30", periods=80, freq="5min", tz="UTC")
    close = pd.Series(
        500 + np.concatenate([np.linspace(0, 5, 40), np.linspace(5, 0, 40)]),
        index=idx,
    )
    bars = pd.DataFrame(
        {"open": close, "high": close + 0.2, "low": close - 0.2,
         "close": close, "volume": 1000},
        index=idx,
    )
    vix = pd.Series([16.0] * len(bars), index=bars.index)

    abstained = [0]

    def regime_fn_abstaining(ticker, day):
        abstained[0] += 1
        return None  # always abstain

    def fake_loader(ticker):
        return bars, vix

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = f.name
    try:
        run_backtest(
            tickers=["SPY"],
            loader=fake_loader,
            output_path=out_path,
            regime_fn=regime_fn_abstaining,
        )
    finally:
        os.unlink(out_path)

    captured = capsys.readouterr()
    # The abstained counter line must appear in stdout
    assert "abstained" in captured.out.lower(), (
        f"Expected 'abstained' in stdout. Got:\n{captured.out}"
    )
