# tests/domain/copilot/test_exit_gate.py
from datetime import datetime
from domain.copilot.exit_gate import (
    OpenPosition, ExitContext, ExitParams, evaluate_exit,
)

P = ExitParams()

def _pos(right="PUT", usd=-100.0, pct=-0.30, peak=0.0):
    return OpenPosition("SPXW  260728P07400000", "SPXW", right, 1.0, usd, pct, peak)

def _ctx(trend="FLAT", hour=11):
    return ExitContext(now_et=datetime(2026,7,28,hour,0), trend=trend)

def test_loser_hard_stop_cut():
    v = evaluate_exit(_pos(usd=-100, pct=-0.50), _ctx(), P)
    assert v.action == "CUT" and any("hard stop" in r for r in v.reasons)

def test_loser_above_stop_before_trigger_holds():
    v = evaluate_exit(_pos(usd=-100, pct=-0.49), _ctx(trend="FLAT", hour=11), P)
    assert v.action == "HOLD" and any("Watch" in r for r in v.reasons)

def test_loser_put_against_up_tape_cut():
    v = evaluate_exit(_pos(right="PUT", usd=-50, pct=-0.20), _ctx(trend="UP"), P)
    assert v.action == "CUT" and any("trend-reversal" in r for r in v.reasons)

def test_loser_call_against_down_tape_cut():
    v = evaluate_exit(_pos(right="CALL", usd=-50, pct=-0.20), _ctx(trend="DOWN"), P)
    assert v.action == "CUT"

def test_loser_call_with_up_tape_not_reversal():
    v = evaluate_exit(_pos(right="CALL", usd=-50, pct=-0.20), _ctx(trend="UP", hour=11), P)
    assert v.action == "HOLD"

def test_loser_theta_time_cut_options_only():
    v = evaluate_exit(_pos(right="PUT", usd=-50, pct=-0.20), _ctx(trend="FLAT", hour=14), P)
    assert v.action == "CUT" and any("theta-time" in r for r in v.reasons)

def test_equity_loser_no_theta_cut():
    v = evaluate_exit(_pos(right="EQUITY", usd=-50, pct=-0.20), _ctx(trend="FLAT", hour=15), P)
    assert v.action == "HOLD"

def test_equity_loser_against_down_tape_cut():
    v = evaluate_exit(_pos(right="EQUITY", usd=-50, pct=-0.20), _ctx(trend="DOWN", hour=11), P)
    assert v.action == "CUT"

def test_unknown_trend_no_reversal():
    v = evaluate_exit(_pos(right="PUT", usd=-50, pct=-0.20), _ctx(trend="UNKNOWN", hour=11), P)
    assert v.action == "HOLD"

def test_winner_trailing_take():
    v = evaluate_exit(_pos(right="PUT", usd=100, pct=0.69, peak=1.0), _ctx(), P)
    assert v.action == "TAKE" and any("trailing stop" in r for r in v.reasons)

def test_winner_still_running_holds():
    v = evaluate_exit(_pos(right="PUT", usd=100, pct=0.80, peak=1.0), _ctx(), P)
    assert v.action == "HOLD" and any("run" in r for r in v.reasons)

def test_flat_holds():
    v = evaluate_exit(_pos(usd=0.0, pct=0.0), _ctx(), P)
    assert v.action == "HOLD"
