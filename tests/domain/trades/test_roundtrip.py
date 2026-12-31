from datetime import date
from domain.trades.fills import Fill
from domain.trades.roundtrip import match, RoundTrip, OpenLot

def _fill(sym, side, qty, price, cash, d, strike=7375.0, pc="PUT", t=None):
    return Fill(symbol=sym, underlying="SPXW", asset_type="OPTION", put_call=pc,
                strike=strike, expiry=date(2026,7,27), side=side, signed_qty=qty,
                price=price, cash=cash, trade_date=d,
                trade_time=t if t is not None else f"{d}T00:00:00+0000")

def test_simple_round_trip_realized_pnl():
    fills = [
        _fill("X", "OPEN", 1, 0.90, -90.0, date(2026,7,27), t="2026-07-27T14:00:00+0000"),
        _fill("X", "CLOSE", -1, 0.30, 30.0, date(2026,7,27), t="2026-07-27T15:30:00+0000"),
    ]
    rts, opens = match(fills)
    assert len(rts) == 1 and not opens
    rt = rts[0]
    assert rt.realized_pnl == -60.0
    assert rt.entry_price == 0.90 and rt.exit_price == 0.30
    assert rt.structure == "OPTION PUT"
    # trade timestamps flow through from the matched fills
    assert rt.entry_time == "2026-07-27T14:00:00+0000"
    assert rt.exit_time == "2026-07-27T15:30:00+0000"

def test_partial_fifo_leaves_open_lot():
    fills = [
        _fill("X", "OPEN", 2, 1.00, -200.0, date(2026,7,26)),
        _fill("X", "CLOSE", -1, 1.50, 150.0, date(2026,7,27)),
    ]
    rts, opens = match(fills)
    assert len(rts) == 1 and len(opens) == 1
    assert rts[0].realized_pnl == 50.0            # 1 lot: -100 + 150
    assert opens[0].qty == 1

def test_added_to_loser_flagged_on_cheaper_scale_in():
    # averaging DOWN: 0.90 is <90% of 3.50 -> flagged
    fills = [
        _fill("X", "OPEN", 1, 3.50, -350.0, date(2026,7,27)),
        _fill("X", "OPEN", 2, 0.90, -180.0, date(2026,7,27)),   # added at much cheaper price
        _fill("X", "CLOSE", -3, 0.30, 90.0, date(2026,7,27)),
    ]
    rts, opens = match(fills)
    assert any(rt.added_to_loser for rt in rts)

def test_added_to_loser_not_flagged_on_higher_priced_scale_in():
    # buying MORE expensive (adding to a winner) is not the anti-pattern
    fills = [
        _fill("X", "OPEN", 1, 0.90, -90.0, date(2026,7,27)),
        _fill("X", "OPEN", 2, 3.50, -700.0, date(2026,7,27)),   # added at higher price
        _fill("X", "CLOSE", -3, 0.30, 90.0, date(2026,7,27)),
    ]
    rts, opens = match(fills)
    assert not any(rt.added_to_loser for rt in rts)

def test_realize_expired_worthless_option():
    from datetime import date
    from domain.trades.roundtrip import realize_expired, OpenLot
    lot = OpenLot(symbol="X", underlying="SPXW", qty=2, entry_price=0.90,
                  entry_date=date(2026,7,27), expiry=date(2026,7,27),
                  structure="OPTION PUT", entry_time="2026-07-27T14:00:00+0000",
                  cash_per=-90.0)
    rts, still_open = realize_expired([lot], as_of=date(2026,7,28))
    assert len(rts) == 1 and still_open == []
    rt = rts[0]
    assert rt.exit_price == 0.0
    assert rt.realized_pnl == -180.0          # 2 contracts * -90 premium = full loss
    assert rt.exit_date == date(2026,7,27)
    assert rt.structure == "OPTION PUT"

def test_same_day_close_listed_before_open_still_matches():
    """Regression: Schwab returns fills newest-first, so a CLOSE can appear before its
    OPEN in the list even though both happened on the same calendar day.  The matcher
    must produce exactly one round-trip and ZERO dangling open lots."""
    d = date(2026, 7, 27)
    fills = [
        # CLOSE is first in the list (as Schwab delivers newest-first)
        _fill("X", "CLOSE", -1, 0.30,  30.0, d, t="2026-07-27T15:00:00+0000"),
        # OPEN is second in the list
        _fill("X", "OPEN",   1, 0.90, -90.0, d, t="2026-07-27T14:00:00+0000"),
    ]
    rts, opens = match(fills)
    assert len(rts) == 1, f"expected 1 round-trip, got {len(rts)}"
    assert opens == [], f"expected 0 open lots, got {opens}"
    assert rts[0].realized_pnl == -60.0


def test_realize_expired_keeps_future_and_equity_open():
    from datetime import date
    from domain.trades.roundtrip import realize_expired, OpenLot
    future = OpenLot(symbol="Y", underlying="AMZN", qty=1, entry_price=5.0,
                     entry_date=date(2026,7,27), expiry=date(2026,8,21),
                     structure="OPTION CALL", entry_time="t", cash_per=-500.0)
    equity = OpenLot(symbol="Z", underlying="MSFT", qty=100, entry_price=400.0,
                     entry_date=date(2026,7,27), expiry=None,
                     structure="EQUITY", entry_time="t", cash_per=-40000.0)
    rts, still_open = realize_expired([future, equity], as_of=date(2026,7,28))
    assert rts == []
    assert len(still_open) == 2
