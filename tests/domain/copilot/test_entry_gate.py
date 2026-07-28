from datetime import datetime
from domain.copilot.entry_gate import (
    ProposedTrade, LiveContext, TrackerState, evaluate,
)

EDGE = {"structure_alignment": {
    "P:WITH":    {"n": 11, "wins": 9, "losses": 2, "win_rate": 0.8182, "net_pnl": 1071.0, "avg_pnl": 97.36},
    "P:COUNTER": {"n": 6,  "wins": 4, "losses": 2, "win_rate": 0.4,    "net_pnl": -480.0, "avg_pnl": -80.0},
    "C:WITH":    {"n": 11, "wins": 7, "losses": 4, "win_rate": 0.636,  "net_pnl": -245.0, "avg_pnl": -22.27},
}}

def _put(): return ProposedTrade("SPX", "PUT", 7375.0)
def _ctx(alignment="WITH", hour=10):
    return LiveContext(now_et=datetime(2026,7,28,hour,0), trend="DOWN",
                       alignment=alignment, time_bucket="MORNING")
def _clean(): return TrackerState(closed_loss_today=False, adding_to_open_loser=False)

def test_layer1_closed_loss_is_hard_block():
    v = evaluate(_put(), _ctx(), TrackerState(True, False), EDGE)
    assert v.level == "RED" and v.hard_block is True
    assert any("stop-after-loss" in r for r in v.reasons)

def test_layer1_averaging_down_is_hard_block():
    v = evaluate(_put(), _ctx(), TrackerState(False, True), EDGE)
    assert v.level == "RED" and v.hard_block is True
    assert any("averaging down" in r for r in v.reasons)

def test_layer1_after_2pm_is_hard_block():
    v = evaluate(_put(), _ctx(hour=14), _clean(), EDGE)
    assert v.level == "RED" and v.hard_block is True
    assert any("2:00 PM" in r for r in v.reasons)

def test_layer1_precedence_over_green_context():
    # P:WITH would be GREEN, but a hard block wins
    v = evaluate(_put(), _ctx(alignment="WITH"), TrackerState(True, False), EDGE)
    assert v.level == "RED" and v.hard_block is True

def test_layer2_green_on_proven_edge():
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), EDGE)
    assert v.level == "GREEN" and v.hard_block is False
    assert any("proven edge" in r for r in v.reasons)

def test_layer2_soft_red_on_proven_leak():
    v = evaluate(_put(), _ctx(alignment="COUNTER"), _clean(), EDGE)
    assert v.level == "RED" and v.hard_block is False   # soft — no override needed
    assert any("proven leak" in r.lower() for r in v.reasons)

def test_layer2_yellow_on_unknown_alignment():
    v = evaluate(_put(), _ctx(alignment="UNKNOWN"), _clean(), EDGE)
    assert v.level == "YELLOW" and v.hard_block is False

def test_layer2_yellow_on_thin_bucket():
    thin = {"structure_alignment": {"P:WITH": {"n": 2, "wins": 2, "losses": 0, "win_rate": 1.0, "net_pnl": 50.0, "avg_pnl": 25.0}}}
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), thin)
    assert v.level == "YELLOW"

def test_reasons_cite_numbers():
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), EDGE)
    assert any("11" in r for r in v.reasons)   # n cited
