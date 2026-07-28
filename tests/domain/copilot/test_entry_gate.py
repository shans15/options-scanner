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

# --- Boundary-pinning tests (guard the thresholds against regression) ---

def _edge(right="P", alignment="WITH", **fields):
    """Build a single-bucket edge_map with the given stats fields."""
    return {"structure_alignment": {f"{right}:{alignment}": fields}}

def test_boundary_win_rate_exactly_055_is_green():
    # wr == 0.55 must qualify for GREEN (>=, not >)
    e = _edge(n=10, wins=6, losses=4, win_rate=0.55, net_pnl=100.0, avg_pnl=10.0)
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), e)
    assert v.level == "GREEN"

def test_boundary_n_exactly_5_is_not_thin():
    # n == 5 must pass the thin gate (n < 5) and be evaluated on stats
    e = _edge(n=5, wins=4, losses=1, win_rate=0.8, net_pnl=200.0, avg_pnl=40.0)
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), e)
    assert v.level == "GREEN"

def test_boundary_net_zero_is_yellow_not_green():
    # net == 0 fails the strict `net > 0` GREEN gate -> YELLOW
    e = _edge(n=10, wins=6, losses=4, win_rate=0.6, net_pnl=0.0, avg_pnl=0.0)
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), e)
    assert v.level == "YELLOW"

def test_boundary_win_rate_exactly_05_is_not_soft_red():
    # wr == 0.5 fails the strict `wr < 0.5` soft-RED gate -> YELLOW
    e = _edge(n=10, wins=5, losses=5, win_rate=0.5, net_pnl=-100.0, avg_pnl=-10.0)
    v = evaluate(_put(), _ctx(alignment="WITH"), _clean(), e)
    assert v.level == "YELLOW" and v.hard_block is False

def test_call_path_routes_through_c_key():
    # right="CALL" must map to the "C:" bucket (exercises _sa_key CALL branch)
    e = _edge(right="C", alignment="WITH",
              n=11, wins=7, losses=4, win_rate=0.636, net_pnl=-245.0, avg_pnl=-22.27)
    call = ProposedTrade("SPX", "CALL", 7375.0)
    v = evaluate(call, _ctx(alignment="WITH"), _clean(), e)
    # net < 0 but wr >= 0.5 -> mixed YELLOW; key proves CALL routed to C:WITH
    assert v.level == "YELLOW"
    assert any("C:WITH" in r for r in v.reasons)
