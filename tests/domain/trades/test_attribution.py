from datetime import date
from domain.trades.roundtrip import RoundTrip
from domain.trades.attribution import summarize, slice_by

def _rt(pnl, hold=0, sym="SPXW", struct="OPTION PUT"):
    return RoundTrip(symbol=sym, underlying=sym, structure=struct, qty=1,
                     entry_price=1.0, exit_price=1.0, entry_date=date(2026,7,27),
                     exit_date=date(2026,7,27),
                     entry_time="2026-07-27T14:00:00+0000",
                     exit_time="2026-07-27T15:00:00+0000",
                     hold_days=hold, realized_pnl=pnl,
                     added_to_loser=False)

def test_summary_win_rate_and_expectancy():
    s = summarize([_rt(100), _rt(100), _rt(-50)])
    assert s.n == 3 and s.wins == 2 and s.losses == 1
    assert round(s.win_rate, 3) == 0.667
    assert s.gross_pnl == 150.0
    assert s.avg_win == 100.0 and s.avg_loss == -50.0
    # expectancy = 0.667*100 + 0.333*(-50)
    assert round(s.expectancy, 2) == 50.0
    assert round(s.profit_factor, 2) == 4.0     # 200 won / 50 lost

def test_slice_by_structure():
    groups = slice_by([_rt(100, struct="OPTION PUT"), _rt(-50, struct="OPTION CALL")], "structure")
    assert set(groups) == {"OPTION PUT", "OPTION CALL"}
    assert groups["OPTION PUT"].gross_pnl == 100.0

def test_slice_by_hold_bucket():
    groups = slice_by([_rt(10, hold=0), _rt(-5, hold=3)], "hold_bucket")
    assert set(groups) == {"0DTE", "multiday"}
