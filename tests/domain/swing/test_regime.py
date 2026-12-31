import pytest
from domain.swing.regime import pth, turnover_pct, classify_regime


def test_pth_ratio():
    assert pth(95.0, 100.0) == pytest.approx(0.95)
    assert pth(50.0, 0.0) == 0.0  # guard


def test_turnover_pct_percentile():
    trailing = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert turnover_pct(10, trailing) == pytest.approx(100.0)
    assert turnover_pct(1, trailing) == pytest.approx(10.0)
    assert turnover_pct(999, []) == 50.0  # no history -> neutral


def test_classify_regime():
    assert classify_regime(0.95, 80) == "MOMENTUM"
    assert classify_regime(0.70, 20) == "REVERSION"
    assert classify_regime(0.95, 20) == "NEUTRAL"   # high PTH, low turnover
    assert classify_regime(0.80, 50) == "NEUTRAL"   # mid


def test_classify_regime_boundaries():
    # exact MOMENTUM thresholds are inclusive (>=)
    assert classify_regime(0.90, 66) == "MOMENTUM"
    # just below either MOMENTUM threshold falls through to NEUTRAL
    assert classify_regime(0.89, 66) == "NEUTRAL"
    assert classify_regime(0.90, 65) == "NEUTRAL"

    # exact REVERSION thresholds are inclusive (<=)
    assert classify_regime(0.75, 33) == "REVERSION"
    # just above either REVERSION threshold falls through to NEUTRAL
    assert classify_regime(0.76, 33) == "NEUTRAL"
    assert classify_regime(0.75, 34) == "NEUTRAL"
