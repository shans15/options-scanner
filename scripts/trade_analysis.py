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
from domain.trades.roundtrip import match
from domain.trades.attribution import summarize, slice_by
from domain.trades.discipline import evaluate
from domain.trades.counterfactual import analyze


def _underlying_close(sources, underlying: str):
    try:
        df = fetch_with_fallback(sources, "fetch_price_history_ohlcv", underlying, 40)
        col = "close" if "close" in df.columns else df.columns[-1]
        return df[col]
    except Exception:
        return None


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

    cutoff = (end - timedelta(days=args.days)).date()
    window = [r for r in rts if r.exit_date >= cutoff]
    window.sort(key=lambda r: r.realized_pnl)

    s = summarize(window)
    print(f"\n=== TRADE ANALYSIS — last {args.days}d — {len(window)} closed round-trips ===")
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
        closes = _underlying_close(sources, rt.underlying)
        if closes is None:
            print(f"\n{tag}: {rt.symbol} — no price history for counterfactual")
            continue
        life = closes[str(rt.entry_date):str(rt.exit_date)]
        if len(life) < 2:
            life = closes.tail(5)
        cf = analyze(rt, is_long_call=rt.structure.endswith("CALL"), underlying_path=life)
        print(f"\n{tag}: {rt.symbol}  realized ${rt.realized_pnl:.0f}")
        print(f"  direction {'RIGHT' if cf.direction_correct else 'WRONG'} "
              f"| underlying moved {cf.underlying_move_pct}% (MFE {cf.mfe_pct}% / MAE {cf.mae_pct}%)")
        print(f"  {cf.better_exit_note}")
        print(f"  {cf.structure_note}")
        cf_out.append({"tag": tag, **asdict(cf)})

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
