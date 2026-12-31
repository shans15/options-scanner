import pytest
from domain.swing.expectancy import stop_level, target_level, rr, expectancy


def test_stop_below_for_bullish():
    assert stop_level(100.0, 2.0, "bullish", k=1.5) == pytest.approx(97.0)
    assert stop_level(100.0, 2.0, "bearish", k=1.5) == pytest.approx(103.0)


def test_momentum_target_uses_wall_when_favorable():
    # bullish momentum: a call wall above entry is the target
    assert target_level(100, "bullish", "MOMENTUM", 2.0, wall=106) == 106
    # wall below entry is ignored -> measured move (entry + 2*atr)
    assert target_level(100, "bullish", "MOMENTUM", 2.0, wall=95) == pytest.approx(104.0)


def test_reversion_target_uses_mean_ref():
    assert target_level(100, "bullish", "REVERSION", 2.0, mean_ref=103) == 103
    assert target_level(100, "bullish", "REVERSION", 2.0) == pytest.approx(103.0)  # 1.5*atr fallback


def test_rr_and_expectancy():
    assert rr(100, 106, 97) == pytest.approx(2.0)      # reward 6 / risk 3
    assert rr(100, 100, 97) == 0.0
    # PoP 0.5, reward 6, risk 3 -> 0.5*6 - 0.5*3 = 1.5
    assert expectancy(0.5, 100, 106, 97) == pytest.approx(1.5)
    assert expectancy(0.3, 100, 103, 97) == pytest.approx(0.3*3 - 0.7*3)
