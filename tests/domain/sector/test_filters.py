import pytest
from domain.sector.filters import approx_atm_option_cost, is_affordable, cap_candidates


def test_approx_atm_option_cost():
    # spot 50, iv 0.35, dte 25 -> ~ 50 * 0.35 * sqrt(25/252) * 100
    cost = approx_atm_option_cost(50.0, 0.35, 25)
    assert cost == pytest.approx(50 * 0.35 * (25/252) ** 0.5 * 100, rel=1e-6)
    assert approx_atm_option_cost(50.0, None, 25) is None
    assert approx_atm_option_cost(50.0, 0.35, 0) is None


def test_is_affordable():
    assert is_affordable(68.0, 80.0) is True
    assert is_affordable(138.0, 80.0) is False
    assert is_affordable(None, 80.0) is False


def test_cap_candidates():
    assert cap_candidates([1, 2, 3, 4], 2) == [1, 2]
    assert cap_candidates([1], 2) == [1]
