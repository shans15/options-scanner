"""Read-only trade analysis — last N days of Schwab trades.

Usage:
    python3 -m scripts.trade_analysis --days 7
    python3 -m scripts.trade_analysis --days 7 --json output/trades/latest.json
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from dataclasses import asdict
from data.sources.schwab_accounts import SchwabAccounts
from data.sources.factory import default_sources
from data.fallback import fetch_with_fallback
from domain.trades.fills import normalize
from domain.trades.roundtrip import match, realize_expired
from domain.trades.attribution import summarize, slice_by
from domain.trades.discipline import evaluate
from domain.trades.counterfactual import analyze


# Index option roots aren't valid price-history symbols; map them to the index level.
_PRICE_TICKER = {"SPX": "$SPX", "SPXW": "$SPX", "NDX": "$NDX", "NDXP": "$NDX",
                 "RUT": "$RUT", "VIX": "$VIX"}


def _underlying_close(sources, underlying: str):
    """Return a close Series with a tz-naive DatetimeIndex, or None on failure."""
    try:
        df = fetch_with_fallback(sources, "fetch_price_history_ohlcv", underlying, 40)
        col = "close" if "close" in df.columns else df.columns[-1]
        s = df[col]
        # Normalise index to tz-naive DatetimeIndex so date-string slicing works.
        if not isinstance(s.index, pd.DatetimeIndex):
            # Try promoting a date/datetime column named 'date' or 'datetime'.
            date_col = next((c for c in df.columns if c in ("date", "datetime")), None)
            if date_col is not None:
                s = s.copy()
                s.index = pd.to_datetime(df[date_col])
        if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
            s = s.copy()
            s.index = s.index.tz_localize(None)
        return s
    except Exception:
        return None


def _slice_life(closes: pd.Series, entry_date, exit_date, hold_days: int) -> pd.Series:
    """Return the closes covering entry_date..exit_date (inclusive).

    Strategy:
    1. If the series has a DatetimeIndex, filter rows by date.
    2. Otherwise (RangeIndex or other), fall back to the last (hold_days + 2) bars.
    """
    if isinstance(closes.index, pd.DatetimeIndex):
        start = pd.Timestamp(str(entry_date))
        end = pd.Timestamp(str(exit_date)) + pd.Timedelta(days=1)
        mask = (closes.index >= start) & (closes.index < end)
        life = closes.loc[mask]
        if len(life) >= 2:
            return life
    # Positional fallback: last max(hold_days + 2, 2) bars.
    n = max((hold_days if hold_days is not None else 0) + 2, 2)
    return closes.tail(n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--json", type=str, default=None)
    args = ap.parse_args()

    acc = SchwabAccounts()
    end = datetime.now(timezone.utc)
    txns = acc.transactions(end - timedelta(days=30), end)
    fills = normalize(txns)
    rts, opens = match(fills)
    expired, opens = realize_expired(opens, end.date())
    rts = rts + expired

    cutoff = (end - timedelta(days=args.days)).date()
    window = [r for r in rts if r.exit_date >= cutoff]
    window.sort(key=lambda r: r.realized_pnl)

    s = summarize(window)
    print(f"\n=== TRADE ANALYSIS — last {args.days}d — {len(window)} closed round-trips ===")
    print(f"  ({len(expired)} expired-worthless option lots realized as losses)")
    print(f"net P&L ${s.gross_pnl:,.2f} | win rate {s.win_rate:.0%} "
          f"({s.wins}W/{s.losses}L) | expectancy ${s.expectancy}/trade | PF {s.profit_factor}")

    for key, label in [("underlying", "BY TICKER"), ("structure", "BY STRUCTURE"),
                       ("hold_bucket", "BY HOLD")]:
        print(f"\n{label}")
        for name, sub in sorted(slice_by(window, key).items(), key=lambda kv: kv[1].gross_pnl):
            print(f"  {name:<16} ${sub.gross_pnl:>9.2f}  {sub.wins}W/{sub.losses}L")

    print("\nDISCIPLINE (per day)")
    for f in evaluate(window):
        tags = []
        if f.traded_after_loss: tags.append("TRADED-AFTER-LOSS")
        if f.added_to_loser: tags.append("ADDED-TO-LOSER")
        print(f"  {f.day} ${f.day_pnl:>9.2f} {f.n_trades} trades  {' '.join(tags) or 'clean'}")

    sources = default_sources()
    cf_out = []
    for tag, rt in [("WORST", window[0] if window else None),
                    ("BEST", window[-1] if window else None)]:
        if rt is None:
            continue
        # 0DTE: only daily OHLCV is available, so there is no honest intraday path.
        # Do NOT fabricate excursions from an unrelated tail window; skip and say so.
        if rt.hold_days == 0:
            note = ("0DTE — intraday path unavailable from daily bars; "
                    "excursion counterfactual skipped (follow-up: fetch minute bars)")
            print(f"\n{tag}: {rt.symbol}  realized ${rt.realized_pnl:.0f}")
            print(f"  {note}")
            cf_out.append({"tag": tag, "symbol": rt.symbol,
                           "realized_pnl": rt.realized_pnl, "available": False,
                           "note": note})
            continue
        price_ticker = _PRICE_TICKER.get(rt.underlying, rt.underlying)
        closes = _underlying_close(sources, price_ticker)
        if closes is None:
            print(f"\n{tag}: {rt.symbol} — no price history for counterfactual")
            continue
        life = _slice_life(closes, rt.entry_date, rt.exit_date, rt.hold_days)
        if len(life) < 2:
            life = closes.tail(5)
        cf = analyze(rt, is_long_call=rt.structure.endswith("CALL"), underlying_path=life)
        print(f"\n{tag}: {rt.symbol}  realized ${rt.realized_pnl:.0f}")
        print(f"  direction {'RIGHT' if cf.direction_correct else 'WRONG'} "
              f"| underlying moved {cf.underlying_move_pct}% (MFE {cf.mfe_pct}% / MAE {cf.mae_pct}%)")
        print(f"  {cf.better_exit_note}")
        print(f"  {cf.structure_note}")
        cf_out.append({"tag": tag, "available": True, **asdict(cf)})

    if args.json:
        outp = Path(args.json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps({
            "summary": asdict(s),
            "by_ticker": {k: asdict(v) for k, v in slice_by(window, "underlying").items()},
            "discipline": [asdict(f) for f in evaluate(window)],
            "counterfactuals": cf_out,
            "open_positions": [asdict(o) for o in opens],
        }, indent=2, default=str))
        print(f"\nsaved -> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
