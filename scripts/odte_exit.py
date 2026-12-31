"""On-demand 0DTE exit / position-management check over LIVE open positions.

Reads positions read-only via the Schwab accounts API and prints CUT / TAKE /
HOLD per position: aggressive on losers (hard stop, trend-reversal, theta-time),
patient on winners (trailing stop). No orders are placed.

Usage:
    python3 -m scripts.odte_exit
    python3 -m scripts.odte_exit --stop-pct 0.5 --theta-hour 14 --trail-pct 0.3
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

from domain.copilot.exit_gate import OpenPosition, ExitContext, ExitParams, evaluate_exit
from domain.copilot.trail_state import update_peak, load_peaks, dump_peaks
from domain.trades.fills import parse_occ
from domain.trades.edge_map import trend_at

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PRICE_TICKER = {"SPX": "$SPX", "SPXW": "$SPX", "NDX": "$NDX", "NDXP": "$NDX",
                 "RUT": "$RUT", "VIX": "$VIX"}
_COLOR = {"CUT": "\033[91m", "TAKE": "\033[93m", "HOLD": "\033[92m"}
_RESET = "\033[0m"


def _today_session_close(underlying: str):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    import pandas as pd
    ticker = _PRICE_TICKER.get(underlying.upper(), underlying)
    try:
        df = fetch_intraday_history_5m_with_fallback(SchwabSource(), ticker, days=5)
    except Exception:
        return None
    if df is None or len(df) == 0:
        return None
    idx = df.index
    dates = idx.tz_convert(None).normalize() if getattr(idx, "tz", None) is not None else idx.normalize()
    today = pd.Timestamp(datetime.now(_ET).date())
    col = "close" if "close" in df.columns else df.columns[-1]
    sub = df[dates == today][col]
    return sub if len(sub) >= 2 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-pct", type=float, default=0.50)
    ap.add_argument("--theta-hour", type=int, default=14)
    ap.add_argument("--trail-pct", type=float, default=0.30)
    ap.add_argument("--state", default=str(_REPO_ROOT / "output/copilot/trail_state.json"))
    args = ap.parse_args()
    params = ExitParams(stop_pct=args.stop_pct, theta_hour=args.theta_hour, trail_pct=args.trail_pct)

    from data.sources.schwab_accounts import SchwabAccounts
    raw = SchwabAccounts().positions()
    plist = raw.get("securitiesAccount", raw).get("positions", [])
    if not plist:
        print("No open positions.")
        return 0

    statep = Path(args.state)
    peaks = {}
    if statep.exists():
        try:
            peaks = load_peaks(json.loads(statep.read_text()))
        except Exception:
            peaks = {}

    now_et = datetime.now(_ET)
    now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")
    trend_cache = {}

    rows = []
    for p in plist:
        inst = p.get("instrument", {})
        sym = inst.get("symbol", "")
        occ = parse_occ(sym)
        right = occ.put_call if occ else "EQUITY"
        underlying = occ.underlying if occ else sym
        qty = float(p.get("longQuantity", 0.0) or 0.0)
        avg = float(p.get("averagePrice", 0.0) or 0.0)
        mult = 100 if occ else 1
        cost = avg * qty * mult
        upnl = float(p.get("longOpenProfitLoss", 0.0) or 0.0)
        upct = upnl / cost if cost else 0.0

        peak = update_peak(peaks.get(sym), upct)
        peaks[sym] = peak

        if underlying not in trend_cache:
            series = _today_session_close(underlying)
            trend_cache[underlying] = trend_at(now_utc_iso, series) if series is not None else "UNKNOWN"
        trend = trend_cache[underlying]

        pos = OpenPosition(sym, underlying, right, qty, upnl, upct, peak)
        verdict = evaluate_exit(pos, ExitContext(now_et=now_et, trend=trend), params)
        rows.append((pos, trend, verdict))

    statep.parent.mkdir(parents=True, exist_ok=True)
    statep.write_text(json.dumps(dump_peaks(peaks), indent=2))

    print(f"\n=== EXIT PLAN — {len(rows)} open position(s) — {now_et:%H:%M} ET ===")
    counts = {"CUT": 0, "TAKE": 0, "HOLD": 0}
    for pos, trend, v in sorted(rows, key=lambda r: r[0].unrealized_usd):
        counts[v.action] = counts.get(v.action, 0) + 1
        c = _COLOR.get(v.action, "")
        print(f"\n{c}{v.action:<4}{_RESET} {pos.symbol}  {pos.right}  qty={pos.qty:g}  "
              f"uP&L=${pos.unrealized_usd:+.0f} ({pos.unrealized_pct:+.0%})  "
              f"peak={pos.peak_pct:+.0%}  trend={trend}")
        for r in v.reasons:
            print(f"     • {r}")
    print(f"\nsummary: {counts.get('CUT',0)} CUT / {counts.get('TAKE',0)} TAKE / {counts.get('HOLD',0)} HOLD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
