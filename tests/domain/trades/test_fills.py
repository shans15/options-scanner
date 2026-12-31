from datetime import date
from domain.trades.fills import parse_occ, normalize, Fill

def test_parse_occ_put():
    o = parse_occ("SPXW  260727P07375000")
    assert o is not None
    assert o.underlying == "SPXW"
    assert o.expiry == date(2026, 7, 27)
    assert o.put_call == "PUT"
    assert o.strike == 7375.0

def test_parse_occ_call_fractional_strike():
    o = parse_occ("QQQ   260724P00688500")
    assert o.underlying == "QQQ"
    assert o.strike == 688.5
    assert o.put_call == "PUT"

def test_parse_occ_equity_returns_none():
    assert parse_occ("AAPL") is None

def test_normalize_drops_currency_and_maps_side():
    txns = [{
        "netAmount": 225.0, "tradeDate": "2026-07-27T14:00:00+0000",
        "transferItems": [
            {"instrument": {"assetType": "OPTION", "symbol": "SPXW  260727P07375000"},
             "amount": -3.0, "price": 0.75, "positionEffect": "CLOSING", "cost": 225.0},
            {"instrument": {"assetType": "CURRENCY", "symbol": "USD"},
             "amount": 0.0, "price": 0.0, "cost": 0.0},
        ],
    }]
    fills = normalize(txns)
    assert len(fills) == 1
    f = fills[0]
    assert f.underlying == "SPXW" and f.put_call == "PUT" and f.strike == 7375.0
    assert f.side == "CLOSE" and f.signed_qty == -3.0 and f.cash == 225.0
    assert f.trade_date == date(2026, 7, 27)

def test_normalize_skips_transaction_with_no_date():
    # a TRADE txn with neither tradeDate nor time must not crash normalize
    txns = [{
        "transferItems": [
            {"instrument": {"assetType": "OPTION", "symbol": "SPXW  260727P07375000"},
             "amount": -1.0, "price": 0.75, "positionEffect": "CLOSING", "cost": 75.0},
        ],
    }]
    fills = normalize(txns)
    assert fills == []
