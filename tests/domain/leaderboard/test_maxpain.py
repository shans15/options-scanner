from domain.leaderboard.maxpain import intrinsic_at, max_pain

def _c(strike, typ, vol=1, oi=1):
    return {"strike": strike, "option_type": typ, "volume": vol, "open_interest": oi}

def test_intrinsic_at_call_and_put():
    cs = [_c(100, "call", vol=2), _c(110, "put", vol=3)]
    # at spot 105: call intrinsic max(105-100,0)*2=10 ; put max(110-105,0)*3=15 => 25
    assert intrinsic_at(cs, 105.0) == 25.0

def test_intrinsic_zero_when_otm():
    cs = [_c(100, "call", vol=5)]
    assert intrinsic_at(cs, 90.0) == 0.0   # call OTM at 90

def test_max_pain_pins_where_intrinsic_min():
    # calls below + puts above a center; pin should land where total weighted intrinsic is least
    cs = [_c(95,"call",vol=10), _c(100,"call",vol=5), _c(105,"put",vol=5), _c(110,"put",vol=10)]
    mp = max_pain(cs)
    assert mp in (100.0, 105.0)  # near the volume-balanced center

def test_max_pain_weight_open_interest():
    cs = [_c(100,"call",vol=1,oi=50), _c(120,"put",vol=1,oi=1)]
    # OI-weighted: heavy call OI at 100 -> pin pulled toward 100 to kill it
    assert max_pain(cs, weight="open_interest") == 100.0

def test_max_pain_empty_returns_none():
    assert max_pain([]) is None

def test_max_pain_tie_breaks_lowest_strike():
    cs = [_c(100,"call",vol=0), _c(110,"call",vol=0)]  # all zero weight -> intrinsic 0 everywhere
    assert max_pain(cs) == 100.0
