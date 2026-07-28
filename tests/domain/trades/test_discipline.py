from datetime import date
from domain.trades.roundtrip import RoundTrip
from domain.trades.discipline import evaluate

def _rt(pnl, exit_hint, added=False):
    # exit_hint orders trades within the day via exit_price as a proxy for time
    return RoundTrip(symbol="X", underlying="X", structure="OPTION PUT", qty=1,
                     entry_price=1.0, exit_price=exit_hint, entry_date=date(2026,7,27),
                     exit_date=date(2026,7,27), hold_days=0, realized_pnl=pnl,
                     added_to_loser=added)

def test_traded_after_loss_flagged():
    # first trade (exit_price 1) loses, second (exit_price 2) happens after
    flags = evaluate([_rt(-50, 1.0), _rt(20, 2.0)])
    assert len(flags) == 1
    assert flags[0].traded_after_loss is True
    assert flags[0].day_pnl == -30.0

def test_no_loss_no_flag():
    flags = evaluate([_rt(10, 1.0), _rt(20, 2.0)])
    assert flags[0].traded_after_loss is False

def test_added_to_loser_rolls_up():
    flags = evaluate([_rt(10, 1.0, added=True)])
    assert flags[0].added_to_loser is True
