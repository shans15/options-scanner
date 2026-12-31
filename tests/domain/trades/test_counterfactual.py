from datetime import date
import pandas as pd
from domain.trades.roundtrip import RoundTrip
from domain.trades.counterfactual import analyze

def _rt(struct="OPTION PUT"):
    return RoundTrip(symbol="SPXW", underlying="SPXW", structure=struct, qty=1,
                     entry_price=1.0, exit_price=0.3, entry_date=date(2026,7,25),
                     exit_date=date(2026,7,27),
                     entry_time="2026-07-25T14:00:00+0000",
                     exit_time="2026-07-27T15:00:00+0000",
                     hold_days=2, realized_pnl=-70.0,
                     added_to_loser=False)

def test_long_put_direction_wrong_when_underlying_rallies():
    path = pd.Series([100.0, 102.0, 105.0])          # underlying rose
    cf = analyze(_rt("OPTION PUT"), is_long_call=False, underlying_path=path)
    assert cf.direction_correct is False
    assert round(cf.underlying_move_pct, 2) == 5.0
    assert round(cf.mfe_pct, 2) == 5.0
    assert cf.is_estimate is True

def test_long_call_direction_right_when_underlying_rallies():
    path = pd.Series([100.0, 98.0, 104.0])
    cf = analyze(_rt("OPTION CALL"), is_long_call=True, underlying_path=path)
    assert cf.direction_correct is True
    assert round(cf.mae_pct, 2) == -2.0              # dipped to 98 first
