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
