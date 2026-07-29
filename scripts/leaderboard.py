"""Live 0DTE / weekly options leaderboard.

Per underlying: spot + underlying VWAP, then the top-6 most-active contracts
(mark, contract-VWAP, volume, OI, bid, ask). Indices are 0DTE; Mag-7 uses the
coming-Friday weekly. Contract VWAP is built by polling (accurate from when you
start --watch). Read-only; no orders.

Usage:
    python3 -m scripts.leaderboard                 # one-shot snapshot
    python3 -m scripts.leaderboard --watch 45      # refresh every 45s
    python3 -m scripts.leaderboard --group indices
"""
from __future__ import annotations
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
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
from domain.leaderboard.vwap_accumulator import update, load_state, dump_state
from domain.leaderboard.rank import top_n

_REPO_ROOT = Path(__file__).resolve().parents[1]
INDICES = ["$SPX", "SPY", "QQQ", "IWM"]
MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"]
_G = "\033[92m"; _R = "\033[91m"; _RESET = "\033[0m"


def coming_friday(today):
    return today + timedelta(days=(4 - today.weekday()) % 7)


def _select_expiry(chain, is_index, fri):
    if is_index:
        zero = [c for c in chain if c.dte == 0]
        if zero:
            return zero
        if not chain:
            return []
        m = min(c.dte for c in chain)
        return [c for c in chain if c.dte == m]
    exact = [c for c in chain if c.expiration == fri]
    if exact:
        return exact
    future = sorted({c.expiration for c in chain if c.expiration >= fri})
    if not future:
        return []
    return [c for c in chain if c.expiration == future[0]]


def _underlying_vwap(sources, ticker):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    try:
        df = fetch_intraday_history_5m_with_fallback(SchwabSource(), ticker, days=5)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    idx = df.index
    dates = idx.tz_convert(None).normalize() if getattr(idx, "tz", None) is not None else idx.normalize()
    today = pd.Timestamp(datetime.now(_ET).date())
    day = df[dates == today]
    if len(day) == 0:
        return None
    return compute_vwap(day)


def _render(ticker, spot, uvwap, rows):
    if uvwap is not None and spot:
        rel = (spot - uvwap) / uvwap * 100
        col = _G if spot >= uvwap else _R
        head = f"spot ${spot:.2f} | VWAP ${uvwap:.2f} | {col}{rel:+.2f}%{_RESET}"
    else:
        head = f"spot ${spot:.2f} | VWAP —" if spot else "spot — | VWAP —"
    print(f"\n=== {ticker}  {head} ===")
    print(f"  {'strike':>9} {'PC':>3} {'mark':>7} {'cVWAP':>7} {'vol':>8} {'oi':>7} {'bid':>7} {'ask':>7}")
    for r in rows:
        pc = "P" if r["option_type"] == "put" else "C"
        print(f"  {r['strike']:>9.1f} {pc:>3} {r['mark']:>7.2f} {r['vwap']:>7.2f} "
              f"{r['volume']:>8} {r['open_interest']:>7} {r['bid']:>7.2f} {r['ask']:>7.2f}")


def _run_once(sources, tickers_is_index, state, fri, top):
    for ticker, is_index in tickers_is_index:
        try:
            chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)
        except Exception as e:
            print(f"\n=== {ticker}  unavailable ({str(e)[:60]}) ===")
            continue
        if not chain:
            print(f"\n=== {ticker}  empty chain ===")
            continue
        spot = chain[0].spot_price
        selected = _select_expiry(chain, is_index, fri)
        rows = []
        for c in selected:
            mark = (c.bid + c.ask) / 2.0
            key = f"{ticker}|{c.expiration}|{c.strike}|{c.option_type}"
            vwap = update(state, key, mark, c.volume)
            rows.append({"strike": c.strike, "option_type": c.option_type,
                         "volume": c.volume, "open_interest": c.open_interest,
                         "bid": c.bid, "ask": c.ask, "mark": mark, "vwap": vwap})
        rows = top_n(rows, top)
        _render(ticker, spot, _underlying_vwap(sources, ticker), rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=None)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--group", choices=["all", "indices", "mag7"], default="all")
    ap.add_argument("--state", default=str(_REPO_ROOT / "output/leaderboard/vwap_state.json"))
    args = ap.parse_args()

    tickers = []
    if args.group in ("all", "indices"):
        tickers += [(t, True) for t in INDICES]
    if args.group in ("all", "mag7"):
        tickers += [(t, False) for t in MAG7]

    statep = Path(args.state)
    state = {}
    if statep.exists():
        try:
            state = load_state(json.loads(statep.read_text()))
        except Exception:
            state = {}

    sources = default_sources()
    started = datetime.now(_ET).strftime("%H:%M")
    while True:
        fri = coming_friday(datetime.now(_ET).date())
        now = datetime.now(_ET).strftime("%H:%M:%S")
        print(f"\n########## LEADERBOARD {now} ET  (contract VWAP tracking since {started}) ##########")
        _run_once(sources, tickers, state, fri, args.top)
        statep.parent.mkdir(parents=True, exist_ok=True)
        statep.write_text(json.dumps(dump_state(state), indent=2))
        if not args.watch:
            break
        time.sleep(args.watch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
