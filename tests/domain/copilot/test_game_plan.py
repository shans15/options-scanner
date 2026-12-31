from domain.copilot.game_plan import classify, near_money_strikes, edge_note

def test_classify_put_below_vwap_downtrend():
    assert classify("DOWN", 99.0, 100.0) == "PUT"

def test_classify_call_above_vwap_uptrend():
    assert classify("UP", 101.0, 100.0) == "CALL"

def test_classify_disagree_below_but_uptrend_is_neutral():
    assert classify("UP", 99.0, 100.0) == "NEUTRAL"

def test_classify_disagree_above_but_downtrend_is_neutral():
    assert classify("DOWN", 101.0, 100.0) == "NEUTRAL"

def test_classify_flat_is_neutral():
    assert classify("FLAT", 99.0, 100.0) == "NEUTRAL"

def test_classify_unknown_trend_is_neutral():
    assert classify("UNKNOWN", 99.0, 100.0) == "NEUTRAL"

def test_classify_no_vwap_is_neutral():
    assert classify("DOWN", 99.0, None) == "NEUTRAL"

def test_near_money_strikes_picks_nearest_on_side():
    cs = [{"strike": 90, "option_type": "put"}, {"strike": 99, "option_type": "put"},
          {"strike": 101, "option_type": "put"}, {"strike": 120, "option_type": "put"},
          {"strike": 100, "option_type": "call"}]  # call filtered out for PUT
    got = near_money_strikes(cs, spot=100.0, right="PUT", n=3)
    assert [c["strike"] for c in got] == [99, 101, 90]
    assert all(c["option_type"] == "put" for c in got)

def test_near_money_strikes_call_side_and_n_over_len():
    cs = [{"strike": 100, "option_type": "call"}, {"strike": 105, "option_type": "call"}]
    got = near_money_strikes(cs, spot=100.0, right="CALL", n=6)
    assert [c["strike"] for c in got] == [100, 105]

def test_edge_note_strings():
    assert "EDGE" in edge_note("PUT")
    assert "LEAK" in edge_note("CALL")
