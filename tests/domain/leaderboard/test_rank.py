from domain.leaderboard.rank import top_n

def _c(strike, typ, vol, oi=0):
    return {"strike": strike, "option_type": typ, "volume": vol, "open_interest": oi}

def test_top_n_picks_highest_volume_mixed_pc():
    cs = [_c(100,"put",10), _c(101,"call",90), _c(102,"put",50),
          _c(103,"call",30), _c(104,"put",70), _c(105,"call",20), _c(106,"put",5)]
    top = top_n(cs, 6)
    assert [c["volume"] for c in top] == [90,70,50,30,20,10]
    assert len(top) == 6
    # mixed puts and calls present
    assert {c["option_type"] for c in top} == {"put","call"}

def test_tie_break_oi_then_strike():
    cs = [_c(100,"put",50,oi=10), _c(101,"call",50,oi=99), _c(102,"put",50,oi=10)]
    top = top_n(cs, 3)
    # same volume -> higher OI first (101), then OI tie -> lower strike (100 before 102)
    assert [c["strike"] for c in top] == [101,100,102]

def test_n_larger_than_list_returns_all():
    cs = [_c(100,"put",10), _c(101,"call",20)]
    assert len(top_n(cs, 6)) == 2
