from domain.leaderboard.shakeout import (
    itm_contracts, rank_itm, crowd_status, eye_of_sauron, synthesize,
)

def _c(strike, typ, vol=1, oi=1):
    return {"strike": strike, "option_type": typ, "volume": vol, "open_interest": oi}

def test_itm_filter():
    cs = [_c(95,"call"), _c(105,"call"), _c(105,"put"), _c(95,"put")]
    itm = itm_contracts(cs, spot=100.0)
    # ITM calls: strike<100 -> 95call ; ITM puts: strike>100 -> 105put
    assert {(c["strike"], c["option_type"]) for c in itm} == {(95,"call"), (105,"put")}

def test_rank_itm_by_volume_then_oi_then_strike():
    cs = [_c(95,"call",vol=50,oi=1), _c(96,"call",vol=50,oi=9), _c(97,"call",vol=10)]
    top = rank_itm(cs, spot=100.0, n=3)
    assert [c["strike"] for c in top] == [96, 95, 97]   # vol tie 50 -> higher OI (96) first

def test_rank_itm_caps_n():
    cs = [_c(90+i,"call",vol=i) for i in range(20)]
    assert len(rank_itm(cs, spot=200.0, n=10)) == 10

def test_crowd_status():
    assert crowd_status(2.0, None) == "unknown"
    assert crowd_status(2.5, 2.0) == "green"
    assert crowd_status(1.5, 2.0) == "red"

def test_eye_of_sauron_most_negative():
    per = {100.0: -5e9, 105.0: -20e9, 110.0: 3e9}
    assert eye_of_sauron(per) == (105.0, -20e9)

def test_eye_of_sauron_none_when_no_negative():
    assert eye_of_sauron({100.0: 1e9, 105.0: 2e9}) is None
    assert eye_of_sauron({}) is None

def test_synthesize_is_read_prefixed_and_cites_levels():
    rows = [_c(95,"call",vol=100), _c(105,"put",vol=10)]
    s = synthesize(100.0, max_pain_lb=98.0, eye=(97.0, -2e10), flip=99.0, itm_rows=rows)
    assert s.startswith("READ (not a prediction):")
    assert "98" in s and "97" in s

def test_synthesize_direction_crowd_consistency_down():
    # max_pain_lb < spot → dirn "down" → shakes ITM CALLS (below spot)
    rows = [_c(105,"put",vol=9999)]  # volume favors puts, but must be overridden by direction
    s = synthesize(spot=100, max_pain_lb=98, eye=None, flip=None, itm_rows=rows)
    assert "down" in s
    assert "CALLS" in s
    assert "PUTS" not in s

def test_synthesize_direction_crowd_consistency_up():
    # max_pain_lb > spot → dirn "up" → shakes ITM PUTS (above spot)
    rows = [_c(95,"call",vol=9999)]  # volume favors calls, but must be overridden by direction
    s = synthesize(spot=100, max_pain_lb=103, eye=None, flip=None, itm_rows=rows)
    assert "up" in s
    assert "PUTS" in s
    assert "CALLS" not in s
