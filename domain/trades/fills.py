from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Optional

@dataclass
class OccOption:
    underlying: str
    expiry: date
    put_call: str
    strike: float

@dataclass
class Fill:
    symbol: str
    underlying: str
    asset_type: str
    put_call: str
    strike: Optional[float]
    expiry: Optional[date]
    side: str
    signed_qty: float
    price: float
    cash: float
    trade_date: date
    trade_time: str

def parse_occ(symbol: str) -> Optional[OccOption]:
    # Option symbols are 21 chars: ROOT(6) + YYMMDD(6) + P/C(1) + strike*1000(8).
    if len(symbol) != 21 or symbol[12] not in ("P", "C"):
        return None
    root = symbol[:6].strip()
    yy, mm, dd = int(symbol[6:8]), int(symbol[8:10]), int(symbol[10:12])
    expiry = date(2000 + yy, mm, dd)
    put_call = "PUT" if symbol[12] == "P" else "CALL"
    strike = int(symbol[13:21]) / 1000.0
    return OccOption(root, expiry, put_call, strike)

def _parse_date(raw: str) -> Optional[date]:
    # Schwab dates look like "2026-07-27T14:00:00+0000"; take the date part.
    # Guard against transactions with no usable date (empty/too short) — skip them.
    if not raw or len(raw) < 10:
        return None
    try:
        return datetime.strptime(raw[:10], "%Y-%m-%d").date()
    except ValueError:
        return None

def normalize(transactions: List[dict]) -> List[Fill]:
    fills: List[Fill] = []
    for t in transactions:
        raw_time = t.get("tradeDate") or t.get("time", "")
        trade_date = _parse_date(raw_time)
        if trade_date is None:
            continue  # no usable date — skip this transaction rather than abort the run
        for leg in t.get("transferItems", []):
            instr = leg.get("instrument", {})
            asset = instr.get("assetType", "?")
            if asset == "CURRENCY":
                continue
            sym = instr.get("symbol") or instr.get("underlyingSymbol", "?")
            occ = parse_occ(sym) if asset == "OPTION" else None
            effect = leg.get("positionEffect", "")
            side = "OPEN" if effect == "OPENING" else "CLOSE"
            fills.append(Fill(
                symbol=sym,
                underlying=occ.underlying if occ else sym,
                asset_type=asset,
                put_call=occ.put_call if occ else "",
                strike=occ.strike if occ else None,
                expiry=occ.expiry if occ else None,
                side=side,
                signed_qty=float(leg.get("amount", 0.0)),
                price=float(leg.get("price", 0.0)),
                cash=float(leg.get("cost", 0.0)),
                trade_date=trade_date,
                trade_time=raw_time,
            ))
    return fills
