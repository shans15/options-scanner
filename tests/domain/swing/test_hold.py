from domain.swing.hold import hold_plan


def test_reversion_plan():
    p = hold_plan("REVERSION")
    assert p["hold_days"] == (2, 5)
    assert p["dte"] == (7, 14)
    assert p["delta"] == (0.40, 0.55)


def test_momentum_plan():
    p = hold_plan("MOMENTUM")
    assert p["hold_days"] == (5, 20)
    assert p["dte"] == (21, 45)
    assert p["delta"] == (0.45, 0.60)


def test_neutral_plan_is_empty():
    p = hold_plan("NEUTRAL")
    assert p["hold_days"] == (0, 0)
