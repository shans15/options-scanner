import pytest
from domain.trades.counterfactual import Counterfactual
from domain.trades.scoring import letter, exit_discipline, process_grade, outcome_grade


def _cf(move, mfe, mae):
    return Counterfactual("X", move > 0, move, mfe, mae, "", "", True)


def test_letter_cutoffs():
    assert letter(95) == "A"
    assert letter(80) == "B"
    assert letter(72) == "C"
    assert letter(60) == "D"
    assert letter(59.9) == "F"


def test_exit_discipline_full_capture_long_call():
    # underlying rose +1.0% and that equalled the best favorable move -> ~full capture
    cf = _cf(move=1.0, mfe=1.0, mae=0.0)
    assert exit_discipline(cf, is_long_call=True) == pytest.approx(100.0)


def test_exit_discipline_left_money_on_table():
    # captured +0.5% of an available +1.0% favorable move -> 50
    cf = _cf(move=0.5, mfe=1.0, mae=-0.2)
    assert exit_discipline(cf, is_long_call=True) == pytest.approx(50.0)


def test_exit_discipline_wrong_direction_low():
    # long call but underlying fell; no favorable move captured
    cf = _cf(move=-0.8, mfe=0.0, mae=-0.8)
    assert exit_discipline(cf, is_long_call=True) <= 20.0


def test_process_grade_applies_penalties():
    base = process_grade(80.0, 80.0, revenge=False, added_to_loser=False)
    assert base == pytest.approx(0.6 * 80 + 0.4 * 80)
    penalized = process_grade(80.0, 80.0, revenge=True, added_to_loser=True)
    assert penalized == pytest.approx(base - 20.0)


def test_process_grade_none_without_advisability():
    assert process_grade(None, 80.0, False, False) is None


def test_outcome_grade_winner_and_loser():
    win = outcome_grade(realized_pnl=200.0, premium_at_risk=200.0, capture=100.0)
    loss = outcome_grade(realized_pnl=-200.0, premium_at_risk=200.0, capture=0.0)
    assert win > 90.0
    assert loss < 20.0
