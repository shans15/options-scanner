import numpy as np
import pandas as pd
from scripts.swing_scan import evaluate_ticker


def _hist(trend="up", n=260, base=100.0):
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    if trend == "up":
        close = pd.Series(np.linspace(base, base * 1.5, n), index=idx)  # near highs
    else:
        close = pd.Series(np.linspace(base * 1.5, base, n), index=idx)  # off highs
    vol = pd.Series([1_000_000] * n, index=idx)
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": vol}, index=idx)


def test_momentum_fit_returns_candidate(monkeypatch):
    import scripts.swing_scan as mod
    # force a momentum setup + high turnover so regime=MOMENTUM and it fits
    from domain.technical_signals import TechnicalSetup
    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="compression_breakout",
                                                  direction="bullish", strength=0.9,
                                                  notes="")])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([1.0] * 59, 10.0))  # today in top pct
    monkeypatch.setattr(mod, "blend_pop", lambda *a, **k: 0.55)
    h = _hist("up")
    c = evaluate_ticker("AAA", h, spot=float(h["close"].iloc[-1]), chain=[], account=10000)
    assert c is not None and c.regime == "MOMENTUM" and c.fits and c.rr >= 1.5


def test_regime_conflict_dropped(monkeypatch):
    import scripts.swing_scan as mod
    from domain.technical_signals import TechnicalSetup
    # a reversion setup but momentum regime (up trend near highs, high turnover) -> conflict -> None
    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="failed_breakdown_reversal",
                                                  direction="bullish", strength=0.9,
                                                  notes="")])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([1.0] * 59, 10.0))
    monkeypatch.setattr(mod, "blend_pop", lambda *a, **k: 0.55)
    h = _hist("up")
    assert evaluate_ticker("BBB", h, spot=float(h["close"].iloc[-1]), chain=[], account=10000) is None


def test_fade_with_catalyst_dropped(monkeypatch):
    import scripts.swing_scan as mod
    from domain.technical_signals import TechnicalSetup
    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="failed_breakdown_reversal",
                                                  direction="bullish", strength=0.9,
                                                  notes="")])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([10.0] * 59, 1.0))  # low turnover
    monkeypatch.setattr(mod, "blend_pop", lambda *a, **k: 0.55)
    h = _hist("down")  # off highs -> low PTH -> REVERSION
    assert evaluate_ticker("CCC", h, spot=float(h["close"].iloc[-1]), chain=[], account=10000,
                           has_catalyst=True) is None
