"""RVOL midday discovery — Phase 1 signal backtest.

Does a midday RVOL spike on a trending name predict a favorable 60-min underlying
move? Measures underlying directional move vs a random-midday baseline. No option
pricing (no historical option data); no live scan (Phase 2).

Usage:
    python3 -m scripts.rvol_backtest [--rvol 1.5] [--sample 15:30] [--horizon 60]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from domain.scan.rvol import rvol_at
from domain.scan.forward_return import forward_move_pct
from domain.scan.universe import RVOL_UNIVERSE
from domain.trades.momentum import momentum_read


def _stats(moves):
    n = len(moves)
    if not n:
        return {"n": 0, "win": 0.0, "avg_move": 0.0}
    wins = sum(1 for m in moves if m > 0)
    return {"n": n, "win": round(wins / n, 3), "avg_move": round(sum(moves) / n, 3)}


def evaluate_signals(bars_by_ticker, sample_utc="15:30", rvol_threshold=1.5,
                     horizon_min=60):
    hh, mm = (int(x) for x in sample_utc.split(":"))
    signals, sig_moves, base_moves, buckets = [], [], [], {}
    for ticker, bars in bars_by_ticker.items():
        if bars is None or len(bars) == 0:
            continue
        idx = bars.index
        for day in sorted({d for d in idx.normalize()}):
            as_of = day + pd.Timedelta(hours=hh, minutes=mm)
            upto = bars[idx <= as_of]
            if len(upto[upto.index.normalize() == day]) == 0:
                continue
            r = rvol_at(bars, as_of)
            if r is None:
                continue
            # Momentum is an INTRADAY read: use today's session bars up to entry,
            # not the whole multi-day history (which would sawtooth across days).
            today_upto = upto[upto.index.normalize() == day]
            spot = float(today_upto["close"].iloc[-1])
            mr = momentum_read(today_upto, spot, "OPTION CALL")
            if mr is None or mr.direction == "FLAT":
                continue
            fwd = forward_move_pct(bars, as_of, horizon_min)
            if fwd is None:
                continue
            dir_move = fwd if mr.direction == "UP" else -fwd
            is_signal = r >= rvol_threshold and mr.location != "EXTENDED"
            if is_signal:
                signals.append({"ticker": ticker, "date": str(day.date()),
                                "rvol": round(r, 2), "direction": mr.direction,
                                "location": mr.location,
                                "fwd_dir_move": round(dir_move, 3)})
                sig_moves.append(dir_move)
                b = "3+" if r >= 3 else "2-3" if r >= 2 else "1.5-2"
                buckets.setdefault(b, []).append(dir_move)
            else:
                base_moves.append(dir_move)
    return {"signals": signals, "signal_stats": _stats(sig_moves),
            "baseline_stats": _stats(base_moves),
            "by_rvol_bucket": {k: _stats(v) for k, v in buckets.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rvol", type=float, default=1.5)
    ap.add_argument("--sample", type=str, default="15:30")
    ap.add_argument("--horizon", type=int, default=60)
    args = ap.parse_args(argv)

    from data.sources.schwab_source import SchwabSource
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    schwab = SchwabSource()
    bars_by_ticker = {}
    for t in RVOL_UNIVERSE:
        try:
            df = fetch_intraday_history_5m_with_fallback(schwab, t, days=90)
            if df is not None and len(df):
                bars_by_ticker[t] = df
        except Exception as exc:
            print(f"  skip {t}: {exc}")
    out = evaluate_signals(bars_by_ticker, sample_utc=args.sample,
                           rvol_threshold=args.rvol, horizon_min=args.horizon)
    ss, bs = out["signal_stats"], out["baseline_stats"]
    print(f"\n=== RVOL MIDDAY DISCOVERY BACKTEST — sample {args.sample}Z, "
          f"RVOL>={args.rvol}, +{args.horizon}m ===")
    print(f"SIGNAL   n={ss['n']:<4} win={ss['win']*100:4.0f}%  avg move={ss['avg_move']:+.3f}%")
    print(f"BASELINE n={bs['n']:<4} win={bs['win']*100:4.0f}%  avg move={bs['avg_move']:+.3f}%")
    print("BY RVOL BUCKET")
    for b, st in sorted(out["by_rvol_bucket"].items()):
        print(f"  {b:<6} n={st['n']:<4} win={st['win']*100:4.0f}%  avg={st['avg_move']:+.3f}%")
    outp = Path("output/scan/rvol_backtest.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps({"params": vars(args), **out}, indent=2, default=str))
    print(f"\nsaved -> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
