# scripts/eod_playbook.py
"""EOD shakeout / max-pain overlay — power-hour (~3:45 ET) 0DTE read.

Per index: the crowded ITM contracts likely to be shaken, the max-pain level
they get pinned toward, the Eye of Sauron (largest negative-gamma node), and a
synthesis of the likely shake/pin into the close. Read-only; no orders.

Usage:
    python3 -m scripts.eod_playbook
    python3 -m scripts.eod_playbook --top 10
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

try:
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo("America/New_York")
except ImportError:
    import pytz
    _ET = pytz.timezone("America/New_York")

from data.fallback import fetch_with_fallback
from data.sources.factory import default_sources
from domain.gex.compute import gex_per_strike, build_context
from domain.leaderboard.vwap_accumulator import load_state, vwap_of
from domain.leaderboard.maxpain import max_pain
from domain.leaderboard.shakeout import rank_itm, crowd_status, eye_of_sauron, synthesize

_REPO_ROOT = Path(__file__).resolve().parents[1]
INDICES = ["$SPX", "SPY", "QQQ", "IWM"]
_G = "\033[92m"; _R = "\033[91m"; _RESET = "\033[0m"


def _select_zero(chain):
    zero = [c for c in chain if c.dte == 0]
    if zero:
        return zero, 0
    if not chain:
        return [], None
    m = min(c.dte for c in chain)
    return [c for c in chain if c.dte == m], m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="indices")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--state", default=str(_REPO_ROOT / "output/leaderboard/vwap_state.json"))
    args = ap.parse_args()

    state = {}
    sp = Path(args.state)
    have_vwap = False
    if sp.exists():
        try:
            state = load_state(json.loads(sp.read_text())); have_vwap = True
        except Exception:
            state = {}

    sources = default_sources()
    now = datetime.now(_ET)
    print(f"\n########## EOD PLAYBOOK {now:%H:%M} ET ##########")
    if not have_vwap:
        print("(no vwap_state.json — crowd green/red unavailable; run `leaderboard --watch` during the day. Max-pain/Eye/ranking still valid.)")

    for tk in INDICES:
        try:
            chain = fetch_with_fallback(sources, "fetch_option_chain", tk)
        except Exception as e:
            print(f"\n=== {tk}: unavailable ({str(e)[:50]}) ==="); continue
        if not chain:
            print(f"\n=== {tk}: empty chain ==="); continue
        spot = chain[0].spot_price
        zero, dte = _select_zero(chain)
        note = "" if dte == 0 else f" (no 0DTE — using dte={dte})"
        dicts = [{"strike": c.strike, "option_type": c.option_type, "volume": c.volume,
                  "open_interest": c.open_interest, "bid": c.bid, "ask": c.ask,
                  "expiration": c.expiration} for c in zero]
        per = gex_per_strike(zero, spot)
        eye = eye_of_sauron(per)
        try:
            ctx = build_context(tk, chain, spot, max_dte=2)
            flip = ctx.gamma_flip_level
        except Exception:
            flip = None
        rows = rank_itm(dicts, spot, args.top)
        mp_lb = max_pain(rank_itm(dicts, spot, 9999), weight="volume")
        mp_all = max_pain(dicts, weight="open_interest")

        print(f"\n=== {tk}  spot ${spot:.2f}{note} ===")
        print("  ITM SHAKEOUT LEADERBOARD (top by volume):")
        print(f"    {'strike':>9} {'PC':>3} {'vol':>8} {'mark':>7} {'cVWAP':>7} {'crowd':>7} {'ITM$':>6}")
        for r in rows:
            mark = (r["bid"] + r["ask"]) / 2.0
            key = f"{tk}|{r['expiration']}|{r['strike']}|{r['option_type']}"
            entry = state.get(key)
            cvwap = vwap_of(entry, mark) if entry else None
            crowd = crowd_status(mark, cvwap)
            col = _G if crowd == "green" else (_R if crowd == "red" else "")
            pc = "P" if r["option_type"] == "put" else "C"
            itmv = (spot - r["strike"]) if pc == "C" else (r["strike"] - spot)
            cvs = f"{cvwap:.2f}" if cvwap is not None else "—"
            print(f"    {r['strike']:>9.1f} {pc:>3} {r['volume']:>8} {mark:>7.2f} {cvs:>7} "
                  f"{col}{crowd:>7}{_RESET} {itmv:>6.1f}")
        print(f"  MAX PAIN (ITM-LB, vol-wtd): {mp_lb if mp_lb is not None else '—'}  "
              f"| classic (all, OI): {mp_all if mp_all is not None else '—'}")
        if eye is not None:
            print(f"  EYE OF SAURON: {eye[0]:.1f}  (${eye[1]/1e9:+.1f}B neg-gamma node, {eye[0]-spot:+.1f} from spot)")
        else:
            print("  EYE OF SAURON: none (no negative node)")
        print(f"  GAMMA FLIP: {flip:.1f}" if flip is not None else "  GAMMA FLIP: n/a")
        print(f"  {synthesize(spot, mp_lb, eye, flip, rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
