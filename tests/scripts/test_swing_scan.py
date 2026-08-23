import numpy as np
import pandas as pd
from datetime import date, timedelta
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


def _make_chain(spot: float, last_bar_date: date, opt_type: str = "call"):
    """Build a minimal fake chain with two contracts near ATM."""
    from data.sources.base import RawContract

    def _raw(strike, dte_val):
        expiry = last_bar_date + timedelta(days=dte_val)
        return RawContract(
            ticker="DDD",
            expiration=expiry,
            strike=strike,
            option_type=opt_type,
            bid=1.0,
            ask=1.10,
            volume=500,
            open_interest=1000,
            implied_volatility=0.30,
            dte=dte_val,
            spot_price=spot,
        )

    # Two strikes around spot, DTE=30 falls in MOMENTUM window (21-45).
    return [_raw(spot - 2.5, 30), _raw(spot + 2.5, 30),
            _raw(spot - 5.0, 14), _raw(spot + 5.0, 14)]


def test_real_chain_path_calls_pop_models(monkeypatch):
    """With a non-empty chain, blend_pop must receive outputs from the four real PoP models
    (not 0.5 proxies). Verify by monkeypatching all five callables and asserting call args."""
    import scripts.swing_scan as mod
    from domain.technical_signals import TechnicalSetup

    # Force MOMENTUM regime with a bullish compression_breakout setup.
    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="compression_breakout",
                                                  direction="bullish", strength=0.9,
                                                  notes="")])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([1.0] * 59, 10.0))

    # Sentinel return values for each PoP model — all distinct so we can verify wiring.
    monkeypatch.setattr(mod, "pop_delta", lambda *a, **k: 0.61)
    monkeypatch.setattr(mod, "pop_black_scholes", lambda *a, **k: 0.62)
    monkeypatch.setattr(mod, "pop_historical", lambda *a, **k: 0.63)
    monkeypatch.setattr(mod, "pop_garch_mc", lambda *a, **k: 0.64)

    # Capture blend_pop args; return a plausible PoP so expectancy passes.
    blend_calls = []

    def _blend_pop(*args, **kwargs):
        blend_calls.append(args)
        return 0.65

    monkeypatch.setattr(mod, "blend_pop", _blend_pop)

    # to_contract must return a truthy object (a real Contract requires compute_greeks; mock it).
    dummy_contract = object()
    monkeypatch.setattr(mod, "to_contract", lambda *a, **k: dummy_contract)

    h = _hist("up")
    spot = float(h["close"].iloc[-1])
    last_bar_date = h.index[-1].date()
    chain = _make_chain(spot, last_bar_date, opt_type="call")

    c = evaluate_ticker("DDD", h, spot=spot, chain=chain, account=10000)

    # blend_pop must have been called exactly once with the four sentinel values.
    assert len(blend_calls) == 1, f"blend_pop called {len(blend_calls)} time(s), expected 1"
    args = blend_calls[0]
    assert args == (0.61, 0.62, 0.63, 0.64), (
        f"blend_pop received {args!r}; expected (0.61, 0.62, 0.63, 0.64) from the four PoP models"
    )
    # A valid candidate must be returned (not dropped by expectancy/RR).
    assert c is not None, "evaluate_ticker returned None on real-chain path"
    assert c.pop == round(0.65, 4)


def test_empty_chain_uses_proxy(monkeypatch):
    """With chain=[], blend_pop must be called with (0.5, 0.5, 0.5, 0.5) — the proxy fallback."""
    import scripts.swing_scan as mod
    from domain.technical_signals import TechnicalSetup

    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="compression_breakout",
                                                  direction="bullish", strength=0.9,
                                                  notes="")])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([1.0] * 59, 10.0))

    blend_calls = []

    def _blend_pop(*args, **kwargs):
        blend_calls.append(args)
        return 0.55

    monkeypatch.setattr(mod, "blend_pop", _blend_pop)

    h = _hist("up")
    c = evaluate_ticker("EEE", h, spot=float(h["close"].iloc[-1]), chain=[], account=10000)

    assert len(blend_calls) == 1, f"blend_pop called {len(blend_calls)} time(s), expected 1"
    assert blend_calls[0] == (0.5, 0.5, 0.5, 0.5), (
        f"proxy fallback must call blend_pop(0.5, 0.5, 0.5, 0.5), got {blend_calls[0]!r}"
    )
    assert c is not None
