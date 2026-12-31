"""On-demand 0DTE entry + discipline gate.

Usage:
    python3 -m scripts.odte_check --put --strike 7375
    python3 -m scripts.odte_check --call --strike 7450 --underlying SPX
    python3 -m scripts.odte_check --put --strike 7375 --override   # bypass a hard block (logged)
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

try:
    from zoneinfo import ZoneInfo
    _ET = ZoneInfo("America/New_York")
except ImportError:  # py<3.9 safety / missing tzdata
    import pytz
    _ET = pytz.timezone("America/New_York")

import pandas as pd

from domain.copilot.entry_gate import ProposedTrade, LiveContext, TrackerState, evaluate
from domain.trades.edge_map import trend_at, alignment, time_bucket
from scripts.daily_tracker import load_session

_PRICE_TICKER = {"SPX": "$SPX", "SPXW": "$SPX", "NDX": "$NDX", "NDXP": "$NDX",
                 "RUT": "$RUT", "VIX": "$VIX"}

_COLOR = {"RED": "\033[91m", "YELLOW": "\033[93m", "GREEN": "\033[92m"}
_RESET = "\033[0m"


def _today_session_close(underlying: str):
    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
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
    side = ap.add_mutually_exclusive_group(required=True)
    side.add_argument("--put", action="store_true")
    side.add_argument("--call", action="store_true")
    ap.add_argument("--strike", type=float, required=True)
    ap.add_argument("--underlying", default="SPX")
    ap.add_argument("--edge-map", default="output/trades/edgemap30.json")
    ap.add_argument("--session", default=None)
    ap.add_argument("--override", action="store_true")
    args = ap.parse_args()

    right = "PUT" if args.put else "CALL"
    trade = ProposedTrade(args.underlying.upper(), right, args.strike)

    # --- live context ---
    now_et = datetime.now(_ET)
    series = _today_session_close(args.underlying)
    now_utc_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+0000")
    trend = trend_at(now_utc_iso, series) if series is not None else "UNKNOWN"
    ctx = LiveContext(now_et=now_et, trend=trend,
                      alignment=alignment(right, trend), time_bucket=time_bucket(now_utc_iso))

    # --- tracker state ---
    session = None
    if args.session:
        try:
            session = _load_session_file(args.session)
        except Exception:
            session = None
    else:
        try:
            session = load_session()
        except Exception:
            session = None
    closed_loss = bool(session and any(
        t.pnl is not None and t.pnl < 0 for t in session.trades if t.action == "close"))
    adding = bool(session and any(
        o.ticker.upper() == trade.underlying and o.option_type.upper() == right
        and abs(o.strike - args.strike) < 1e-6 for o in session.open_positions))
    tracker = TrackerState(closed_loss_today=closed_loss, adding_to_open_loser=adding)

    # --- edge map ---
    edge_map = {}
    emp = Path(args.edge_map)
    if emp.exists():
        edge_map = json.loads(emp.read_text()).get("edge_map", {})
    else:
        print(f"(no edge-map at {emp} — Layer-2 skipped; run trade_analysis --edge-map)")

    verdict = evaluate(trade, ctx, tracker, edge_map)

    color = _COLOR.get(verdict.level, "")
    print(f"\n{color}=== {verdict.level}{' (HARD BLOCK)' if verdict.hard_block else ''} ==={_RESET}")
    print(f"trade: {right} {args.underlying.upper()} {args.strike:g}  |  "
          f"trend={ctx.trend} alignment={ctx.alignment} time={ctx.time_bucket} now={now_et:%H:%M} ET")
    for r in verdict.reasons:
        print(f"  • {r}")

    if verdict.hard_block and not args.override:
        print(f"\n{_COLOR['RED']}BLOCKED. Re-run with --override to consciously bypass (it will be logged).{_RESET}")
        return 2
    if verdict.hard_block and args.override:
        _log_override(session, trade, verdict, now_et)
        print(f"\n{_COLOR['YELLOW']}OVERRIDE logged. You are bypassing a hard rule — own it.{_RESET}")
    return 0


def _load_session_file(path: str):
    from scripts.daily_tracker import Session
    return Session.from_dict(json.loads(Path(path).read_text()))


def _log_override(session, trade, verdict, now_et) -> None:
    rec = {"ts": now_et.isoformat(), "trade": f"{trade.right} {trade.underlying} {trade.strike:g}",
           "reasons": verdict.reasons}
    outp = _REPO_ROOT / "output/daily_tracker/overrides.jsonl"
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
