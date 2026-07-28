from datetime import date
from domain.trades.roundtrip import RoundTrip
from domain.trades.discipline import evaluate

def _rt(pnl, exit_time, added=False):
    # exit_time controls intra-day chronology (real trade timestamp)
    return RoundTrip(symbol="X", underlying="X", structure="OPTION PUT", qty=1,
                     entry_price=1.0, exit_price=1.0, entry_date=date(2026,7,27),
                     exit_date=date(2026,7,27),
                     entry_time="2026-07-27T14:00:00+0000", exit_time=exit_time,
                     hold_days=0, realized_pnl=pnl, added_to_loser=added)

def test_traded_after_loss_flagged():
    # first trade (14:30) loses, second (15:00) happens after
    flags = evaluate([_rt(-50, "2026-07-27T14:30:00+0000"),
                      _rt(20, "2026-07-27T15:00:00+0000")])
    assert len(flags) == 1
    assert flags[0].traded_after_loss is True
    assert flags[0].day_pnl == -30.0

def test_no_loss_no_flag():
    flags = evaluate([_rt(10, "2026-07-27T14:30:00+0000"),
                      _rt(20, "2026-07-27T15:00:00+0000")])
    assert flags[0].traded_after_loss is False

def test_added_to_loser_rolls_up():
    flags = evaluate([_rt(10, "2026-07-27T14:30:00+0000", added=True)])
    assert flags[0].added_to_loser is True
