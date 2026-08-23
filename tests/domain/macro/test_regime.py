import pandas as pd
import pytest
from domain.macro.regime import (
    level_percentile, trend_signal, indicator_signal, family_score, band, combine,
)
from domain.macro.indicators import INDICATORS


def test_level_percentile():
    s = pd.Series([1, 2, 3, 4, 10])   # latest=10 is the max
    assert level_percentile(s) == pytest.approx(100.0)
    assert level_percentile(pd.Series([5, 4, 3, 2, 1])) == pytest.approx(20.0)  # latest=1 lowest
    assert level_percentile(pd.Series([], dtype=float)) is None


def test_trend_signal():
    assert trend_signal(pd.Series([1, 1.05]), lookback=6) == "RISING"
    assert trend_signal(pd.Series([1, 0.95]), lookback=6) == "FALLING"
    assert trend_signal(pd.Series([1, 1.001]), lookback=6) == "FLAT"


def test_indicator_signal_level_polarity():
    # high reading = risk-off (e.g. valuation): 90th pct -> RISK_OFF, 10th -> RISK_ON
    assert indicator_signal("level_pct", 90, "high_risk_off") == "RISK_OFF"
    assert indicator_signal("level_pct", 10, "high_risk_off") == "RISK_ON"
    assert indicator_signal("level_pct", 50, "high_risk_off") == "NEUTRAL"
    assert indicator_signal("level_pct", None, "high_risk_off") == "NEUTRAL"


def test_indicator_signal_trend_polarity():
    # rising delinquency (high_risk_off) -> RISK_OFF; rising GDP (high_risk_on) -> RISK_ON
    assert indicator_signal("trend", "RISING", "high_risk_off") == "RISK_OFF"
    assert indicator_signal("trend", "RISING", "high_risk_on") == "RISK_ON"
    assert indicator_signal("trend", "FLAT", "high_risk_off") == "NEUTRAL"


def test_family_score_ignores_unavailable():
    assert family_score(["RISK_OFF", "RISK_OFF"]) == pytest.approx(100.0)
    assert family_score(["RISK_ON", "RISK_OFF"]) == pytest.approx(50.0)
    assert family_score(["RISK_ON", None, "NEUTRAL"]) == pytest.approx(25.0)  # None dropped
    assert family_score([None, None]) is None


def test_band_and_combine_corners():
    assert band(80) == "HIGH" and band(20) == "LOW" and band(50) == "MID" and band(None) == "UNKNOWN"
    # Expensive (val HIGH) + Contracting (cyc HIGH) -> Defensive
    assert combine(85, 85)["posture"] == "Defensive"
    # Cheap (val LOW) + Expanding (cyc LOW) -> Risk-On
    assert combine(15, 15)["posture"] == "Risk-On"
    # Expensive + Expanding -> Risk-on but fragile
    assert combine(85, 15)["posture"] == "Risk-On but fragile"


def test_registry_shape():
    keys = {i["key"] for i in INDICATORS}
    assert {"buffett", "cape", "ps", "unemployment", "cc_delinq", "hy_spread"} <= keys
    for i in INDICATORS:
        assert i["family"] in ("VALUATION", "CYCLE")
        assert i["signal_kind"] in ("level_pct", "trend")
        assert i["polarity"] in ("high_risk_off", "high_risk_on")
