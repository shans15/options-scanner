# scripts/morning_plan.py
"""Morning game-plan — co-pilot surface 2.

Across the watchlist (indices + Mag-7), classify each underlying by spot-vs-VWAP
and 5-min trend, then list near-money option candidates with the entry-gate
verdict: puts-with-trend as your edge, calls flagged as your leak, plus the
index gamma flip. Read-only; no orders.

Usage:
    python3 -m scripts.morning_plan
    python3 -m scripts.morning_plan --group mag7 --strikes 3
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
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

import pandas as pd

from data.fallback import fetch_with_fallback
from data.sources.factory import default_sources
from domain.mr.vwap import compute_vwap
from domain.trades.edge_map import trend_at, alignment, time_bucket
from domain.copilot.game_plan import classify, near_money_strikes, edge_note
from domain.copilot.entry_gate import ProposedTrade, LiveContext, TrackerState, evaluate
from scripts.leaderboard import INDICES, MAG7, coming_friday, _select_expiry

_REPO_ROOT = Path(__file__).resolve().parents[1]
_G = "\033[92m"; _Y = "\033[93m"; _R = "\033[91m"; _RESET = "\033[0m"
_LEVEL_COLOR = {"GREEN": _G, "YELLOW": _Y, "RED": _R}


def _vwap_and_trend(ticker, now_utc_iso):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    try:
        df = fetch_intraday_history_5m_with_fallback(SchwabSource(), ticker, days=5)
    except Exception:
        return None, "UNKNOWN"
    if df is None or len(df) == 0:
        return None, "UNKNOWN"
    idx = df.index
    dates = idx.tz_convert(None).normalize() if getattr(idx, "tz", None) is not None else idx.normalize()
    today = pd.Timestamp(datetime.now(_ET).date())
    day = df[dates == today]
    if len(day) == 0:
        return None, "UNKNOWN"
    vwap = compute_vwap(day)
    close = day["close"] if "close" in day.columns else day.iloc[:, -1]
    trend = trend_at(now_utc_iso, close)
    return vwap, trend


def _index_flip(ticker, chain, spot):
    try:
        from domain.gex.compute import build_context
        return build_context(ticker, chain, spot, max_dte=2).gamma_flip_level
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["all", "indices", "mag7"], default="all")
    ap.add_argument("--strikes", type=int, default=3)
    ap.add_argument("--edge-map", default=str(_REPO_ROOT / "output/trades/edgemap30.json"))
    args = ap.parse_args()

    tickers = []
    if args.group in ("all", "indices"):
        tickers += [(t, True) for t in INDICES]
    if args.group in ("all", "mag7"):
        tickers += [(t, False) for t in MAG7]

    edge_map = {}
    emp = Path(args.edge_map)
    if emp.exists():
        edge_map = json.loads(emp.read_text()).get("edge_map", {})

    sources = default_sources()
    now_et = datetime.now(_ET)
    now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")
    tb = time_bucket(now_utc_iso)
    fri = coming_friday(now_et.date())

    edge_rows, leak_rows, neutral, flips = [], [], [], []
    below = above = 0

    for ticker, is_index in tickers:
        try:
            chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)
        except Exception:
            neutral.append(f"{ticker} (data unavailable)")
            continue
        if not chain:
            neutral.append(f"{ticker} (empty chain)")
            continue
        spot = chain[0].spot_price
        vwap, trend = _vwap_and_trend(ticker, now_utc_iso)
        if vwap is not None:
            below += int(spot < vwap); above += int(spot > vwap)
        direction = classify(trend, spot, vwap)

        if is_index:
            fl = _index_flip(ticker, chain, spot)
            if fl is not None:
                side = "below" if spot < fl else "above"
                flips.append(f"{ticker} {fl:,.0f} (spot {side})")

        if direction == "NEUTRAL":
            vtxt = f"{((spot-vwap)/vwap*100):+.2f}%" if vwap else "VWAP —"
            neutral.append(f"{ticker} (spot ${spot:.2f} {vtxt} trend {trend})")
            continue

        selected = _select_expiry(chain, is_index, fri)
        cdicts = [{"strike": c.strike, "option_type": c.option_type, "bid": c.bid,
                   "ask": c.ask, "volume": c.volume, "open_interest": c.open_interest}
                  for c in selected]
        cands = near_money_strikes(cdicts, spot, direction, args.strikes)
        rel = (spot - vwap) / vwap * 100 if vwap else 0.0
        rows = []
        for c in cands:
            v = evaluate(ProposedTrade(ticker, direction, c["strike"]),
                         LiveContext(now_et, trend, alignment(direction, trend), tb),
                         TrackerState(False, False), edge_map)
            mark = (c["bid"] + c["ask"]) / 2.0
            rows.append({"strike": c["strike"], "mark": mark, "vol": c["volume"],
                         "oi": c["open_interest"], "level": v.level})
        entry = {"ticker": ticker, "spot": spot, "vwap": vwap, "rel": rel,
                 "trend": trend, "right": direction, "rows": rows}
        (edge_rows if direction == "PUT" else leak_rows).append(entry)

    edge_rows.sort(key=lambda e: e["rel"])            # most-below-VWAP first
    leak_rows.sort(key=lambda e: -e["rel"])           # most-above first

    print(f"\n===== MORNING GAME PLAN — {now_et:%H:%M} ET  |  posture: {below} below VWAP / {above} above =====")

    def _emit(title, group):
        print(f"\n{title}")
        if not group:
            print("  (none)")
            return
        for e in group:
            pc = "P" if e["right"] == "PUT" else "C"
            vtxt = f"{e['vwap']:.2f}" if e["vwap"] is not None else "—"
            rel = "below" if e["right"] == "PUT" else "above"
            print(f"  {e['ticker']}  ${e['spot']:.2f}  {rel} VWAP {vtxt} ({e['rel']:+.2f}%)  trend {e['trend']}   [{edge_note(e['right'])}]")
            for r in e["rows"]:
                col = _LEVEL_COLOR.get(r["level"], "")
                print(f"     {r['strike']:>8.1f}{pc}  {col}{r['level']:<6}{_RESET} mark {r['mark']:>6.2f}  vol {r['vol']:>7}  oi {r['oi']:>7}")

    _emit(f"{_G}EDGE — PUTS WITH TREND (your lane){_RESET}", edge_rows)
    _emit(f"{_Y}LEAK — CALLS (above VWAP — caution, your bleed){_RESET}", leak_rows)
    print(f"\n{_RESET}NEUTRAL / STAND DOWN (trend vs VWAP disagree, or trend forming)")
    print("  " + (", ".join(neutral) if neutral else "(none)"))
    if flips:
        print(f"\nINDEX GAMMA FLIP:  " + " · ".join(flips))
    if tb == "UNKNOWN" or any(e["trend"] == "UNKNOWN" for e in edge_rows + leak_rows):
        print("\n(note: trend needs ~35 min of bars — early-open reads may be UNKNOWN/forming)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
