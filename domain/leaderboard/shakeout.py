from __future__ import annotations
from typing import Dict, List, Optional, Tuple

def itm_contracts(contracts: List[dict], spot: float) -> List[dict]:
    out = []
    for c in contracts:
        k = float(c["strike"])
        if c["option_type"] == "call" and k < spot:
            out.append(c)
        elif c["option_type"] == "put" and k > spot:
            out.append(c)
    return out

def rank_itm(contracts: List[dict], spot: float, n: int = 10) -> List[dict]:
    itm = itm_contracts(contracts, spot)
    return sorted(itm, key=lambda c: (-int(c.get("volume", 0)),
                                      -int(c.get("open_interest", 0)),
                                      float(c["strike"])))[:n]

def crowd_status(mark: float, contract_vwap: Optional[float]) -> str:
    if contract_vwap is None:
        return "unknown"
    return "green" if mark > contract_vwap else "red"

def eye_of_sauron(per_strike_gex: Dict[float, float]) -> Optional[Tuple[float, float]]:
    if not per_strike_gex:
        return None
    strike = min(per_strike_gex, key=lambda k: per_strike_gex[k])
    val = per_strike_gex[strike]
    return (strike, val) if val < 0 else None

def synthesize(spot: float, max_pain_lb: Optional[float],
               eye: Optional[Tuple[float, float]], flip: Optional[float],
               itm_rows: List[dict]) -> str:
    call_vol = sum(int(c.get("volume", 0)) for c in itm_rows if c["option_type"] == "call")
    put_vol = sum(int(c.get("volume", 0)) for c in itm_rows if c["option_type"] == "put")
    heavy = "ITM CALLS (below spot)" if call_vol >= put_vol else "ITM PUTS (above spot)"
    parts = ["READ (not a prediction):"]
    if max_pain_lb is not None:
        dirn = "down" if max_pain_lb < spot else "up"
        parts.append(f"spot {spot:.1f}, max-pain-LB {max_pain_lb:.1f} — price likely pulled "
                     f"{dirn} toward {max_pain_lb:.1f} to shake the crowded {heavy}.")
    else:
        parts.append(f"spot {spot:.1f}; no ITM crowd to pin.")
    if eye is not None:
        parts.append(f"Eye of Sauron {eye[0]:.1f} (neg-gamma node) = magnet then violent repel.")
    if flip is not None:
        parts.append(f"Gamma flip {flip:.1f} is the regime line.")
    return " ".join(parts)
