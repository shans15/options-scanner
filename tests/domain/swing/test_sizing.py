import pytest
from domain.swing.sizing import risk_pct, contracts


def test_risk_scales_inverse_to_vol():
    # vol == ref -> base
    assert risk_pct(0.20, 0.20, base=0.01) == pytest.approx(0.01)
    # double vol -> half risk
    assert risk_pct(0.40, 0.20, base=0.01) == pytest.approx(0.005)


def test_risk_clamped():
    assert risk_pct(0.01, 0.20, base=0.01, hi=0.02) == 0.02   # very low vol capped
    assert risk_pct(2.0, 0.20, base=0.01, lo=0.0025) == 0.0025  # very high vol floored


def test_expansion_halves_risk():
    assert risk_pct(0.20, 0.20, base=0.01, vix_regime="expansion") == pytest.approx(0.005)


def test_contracts_from_risk_budget():
    # account 10000, risk 1% = $100; stop distance $2 * 100 mult = $200/contract -> 0 contracts
    assert contracts(10000, 0.01, 100.0, 98.0) == 0
    # $5000 risk budget, $200/contract -> 25
    assert contracts(100000, 0.05, 100.0, 98.0) == 25
    assert contracts(10000, 0.01, 100.0, 100.0) == 0  # zero stop distance guard
