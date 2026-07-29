from domain.leaderboard.vwap_accumulator import update, vwap_of, load_state, dump_state

def test_first_poll_is_baseline_returns_mark():
    st = {}
    v = update(st, "K", mark=1.00, cum_volume=100)
    assert v == 1.00
    assert st["K"]["sum_v"] == 0.0 and st["K"]["last_vol"] == 100

def test_second_poll_delta_returns_that_mark():
    st = {}
    update(st, "K", 1.00, 100)          # baseline
    v = update(st, "K", 1.20, 150)      # Δ50 @1.20
    assert round(v, 4) == 1.20
    assert st["K"]["sum_v"] == 50

def test_third_poll_blends_two_deltas():
    st = {}
    update(st, "K", 1.00, 100)          # baseline
    update(st, "K", 1.20, 150)          # Δ50 @1.20
    v = update(st, "K", 1.40, 200)      # Δ50 @1.40
    assert round(v, 4) == 1.30          # (50*1.2 + 50*1.4)/100

def test_volume_decrease_contributes_zero():
    st = {}
    update(st, "K", 1.00, 100)
    update(st, "K", 1.20, 150)          # sum_v=50
    v = update(st, "K", 1.50, 120)      # volume dropped -> Δ=0
    assert st["K"]["sum_v"] == 50       # unchanged
    assert round(v, 4) == 1.20          # still the prior vwap

def test_load_dump_round_trip_and_restart_continues():
    st = {}
    update(st, "K", 1.00, 100)
    update(st, "K", 1.20, 150)          # sum_v=50, sum_pv=60
    dumped = dump_state(st)
    st2 = load_state(dumped)
    v = update(st2, "K", 1.40, 200)     # continue: Δ50 @1.40
    assert round(v, 4) == 1.30
