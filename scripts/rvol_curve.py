"""Show a ticker's RVOL curve: today's cumulative volume vs the 20-day normal
band, by time of day, as an ASCII chart.

Usage:
    python3 -m scripts.rvol_curve NVDA
    python3 -m scripts.rvol_curve NVDA --at 15:30   # UTC time of day
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from data.sources.schwab_source import SchwabSource
from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
from domain.scan.rvol import rvol_curve, rvol_at


def _bar(ratio: float, width: int = 30) -> str:
    # 1.0x sits at the '|' baseline; scale so 3x fills the bar.
    filled = int(min(max(ratio, 0.0), 3.0) / 3.0 * width)
    return "#" * filled + "-" * (width - filled)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--at", type=str, default=None, help="UTC HH:MM to mark as 'now'")
    ap.add_argument("--every", type=int, default=3, help="print every Nth 5-min slot")
    args = ap.parse_args(argv)

    schwab = SchwabSource()
    bars = fetch_intraday_history_5m_with_fallback(schwab, args.ticker, days=30)
    if bars is None or len(bars) == 0:
        print(f"no intraday bars for {args.ticker}")
        return 1
    idx = bars.index
    today = idx.normalize().max()
    tb = bars[idx.normalize() == today]
    if args.at:
        hh, mm = (int(x) for x in args.at.split(":"))
        as_of = today + pd.Timedelta(hours=hh, minutes=mm)
    else:
        as_of = tb.index[-1]

    curve = rvol_curve(bars, as_of)
    if not curve:
        print(f"{args.ticker}: not enough history for an RVOL curve (need 10+ prior sessions)")
        return 1

    et = as_of.tz_convert("US/Eastern").strftime("%H:%M") if as_of.tz else str(as_of)
    now_rvol = rvol_at(bars, as_of)
    print(f"\n{args.ticker} — RVOL curve (today vs 20-day normal), as of {et} ET")
    print(f"{'time':>6}  {'ratio':>6}  {'today':>10}  {'normal(med)':>11}   0x{'':<12}1x{'':<11}3x")
    for i, s in enumerate(curve):
        if i % args.every and i != len(curve) - 1:
            continue
        r = s["ratio"] if s["ratio"] is not None else 0.0
        flag = " *" if r >= 1.5 else ""
        hh, mm = (int(x) for x in s["time"].split(":"))          # slot time is UTC
        et_lbl = (today + pd.Timedelta(hours=hh, minutes=mm)).tz_convert(
            "US/Eastern").strftime("%H:%M")
        print(f"{et_lbl:>6}  {r:>5.2f}x  {s['today_cum']:>10,.0f}  "
              f"{s['median_cum']:>11,.0f}  |{_bar(r)}|{flag}")
    if now_rvol is not None:
        tag = "IN PLAY" if now_rvol >= 1.5 else ("elevated" if now_rvol >= 1.2 else "normal/quiet")
        print(f"\nCurrent RVOL: {now_rvol:.2f}x  ({tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
