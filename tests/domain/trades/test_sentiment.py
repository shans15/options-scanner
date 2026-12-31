from datetime import date
import pandas as pd
import pytest
from domain.trades.sentiment import market_backdrop, daily_posture


def _series(vals, start="2026-06-01"):
    idx = pd.date_range(start, periods=len(vals), freq="D")
    return pd.Series(vals, index=idx)


def test_backdrop_risk_on_uptrend_calm_vix():
    spx = _series([100 + i for i in range(60)])          # steadily rising
    vix = _series([13.0] * 60)                            # calm, flat
    out = market_backdrop(spx, vix, date(2026, 7, 30))
    assert out["spx_trend"] == "UP"
    assert out["vix_level"] == "CALM"
    assert out["regime"] == "RISK_ON"


def test_backdrop_risk_off_downtrend_stressed_vix():
    spx = _series([200 - i for i in range(60)])           # steadily falling
    vix = _series([20 + i * 0.3 for i in range(60)])      # rising into stress
    out = market_backdrop(spx, vix, date(2026, 7, 30))
    assert out["spx_trend"] == "DOWN"
    assert out["vix_level"] in ("ELEVATED", "STRESSED")
    assert out["vix_rising"] is True
    assert out["regime"] == "RISK_OFF"


def test_backdrop_neutral_mixed():
    spx = _series([100.0] * 60)                           # flat: last == SMAs
    vix = _series([17.0] * 60)
    out = market_backdrop(spx, vix, date(2026, 7, 30))
    assert out["spx_trend"] == "FLAT"
    assert out["regime"] == "NEUTRAL"


def test_daily_posture_tolerates_non_datetime_index():
    # Some fallback feeds return a positional index; must not raise.
    spx = pd.Series([100 + i for i in range(60)])   # RangeIndex, not datetime
    out = daily_posture(spx, date(2026, 7, 10))
    assert out["trend"] == "UP"
    assert out["resolution"] == "daily"


def test_daily_posture_insufficient_data():
    spx = _series([100, 101, 102])
    out = daily_posture(spx, date(2026, 6, 3))
    assert out["trend"] == "UNKNOWN"
    assert out["resolution"] == "daily"


def test_daily_posture_uptrend_overbought():
    # 60 bars so SMA50 exists; strong steady rise -> UP trend + high RSI
    spx = _series([100 + i * 2 for i in range(60)])
    out = daily_posture(spx, date(2026, 7, 30))
    assert out["trend"] == "UP"
    assert out["rsi_bucket"] == "OVERBOUGHT"
