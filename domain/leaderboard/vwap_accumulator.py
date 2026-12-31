from __future__ import annotations
from typing import Dict

def vwap_of(entry: dict, mark: float) -> float:
    sv = entry.get("sum_v", 0.0)
    return entry["sum_pv"] / sv if sv > 0 else mark

def update(state: Dict[str, dict], key: str, mark: float, cum_volume: int) -> float:
    entry = state.get(key)
    if entry is None:
        # first sight: baseline only, no delta (VWAP tracks from poll-start)
        state[key] = {"last_vol": int(cum_volume), "sum_pv": 0.0, "sum_v": 0.0}
        return mark
    dvol = max(int(cum_volume) - entry["last_vol"], 0)
    entry["last_vol"] = int(cum_volume)
    if dvol > 0:
        entry["sum_pv"] += mark * dvol
        entry["sum_v"] += dvol
    return vwap_of(entry, mark)

def load_state(raw: dict) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for k, v in (raw or {}).items():
        out[str(k)] = {
            "last_vol": int(v.get("last_vol", 0)),
            "sum_pv": float(v.get("sum_pv", 0.0)),
            "sum_v": float(v.get("sum_v", 0.0)),
        }
    return out

def dump_state(state: Dict[str, dict]) -> dict:
    return {
        k: {"last_vol": int(v["last_vol"]), "sum_pv": float(v["sum_pv"]), "sum_v": float(v["sum_v"])}
        for k, v in state.items()
    }
