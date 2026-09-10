"""Velocity / ATR filter — Phase 1 backtest.

Does high directional velocity (ATR-normalized 30-min move) predict a forward
30-min move big enough to pay an option buyer (fwd_atr >= T)? Buckets by
|velocity| and compares vs a slow-mover baseline. Underlying-only (no option
prices); no live scan (Phase 2).

Usage:
    python3 -m scripts.velocity_backtest [--k 6] [--horizon 30] [--T 0.75]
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

from domain.scan.velocity import velocity, _atr
from domain.scan.universe import RVOL_UNIVERSE

_DEFAULT_SAMPLES = [f"{h:02d}:{m:02d}" for h in range(14, 19) for m in (0, 15, 30, 45)]  # 14:00-18:45 UTC


def _bucket(absv: float) -> str:
    if absv < 0.5:
        return "<0.5"
    if absv < 1.5:
        return "0.5-1.5"
    if absv < 3.0:
        return "1.5-3"
    return "3+"


def _stats(rows, T):
    n = len(rows)
    if not n:
        return {"n": 0, "mean_fwd_atr": 0.0, "hit_rate": 0.0, "mean_fwd_pct": 0.0}
    fa = [r[0] for r in rows]
    fp = [r[1] for r in rows]
    hits = sum(1 for x in fa if x >= T)
    return {"n": n, "mean_fwd_atr": round(sum(fa) / n, 3),
            "hit_rate": round(hits / n, 3), "mean_fwd_pct": round(sum(fp) / n, 3)}


def evaluate_velocity(bars_by_ticker, sample_times_utc=None, k=6, horizon_min=30,
                      atr_period=14, T=0.75):
    samples = sample_times_utc or _DEFAULT_SAMPLES
    hm = [(int(a), int(b)) for a, b in (s.split(":") for s in samples)]
    buckets: dict = {}
    for ticker, bars in bars_by_ticker.items():
        if bars is None or len(bars) == 0:
            continue
        idx = bars.index
        for day in sorted({d for d in idx.normalize()}):
            day_bars = bars[idx.normalize() == day]
            if len(day_bars) < k + atr_period + 2:
                continue
            atr = _atr(day_bars["high"].astype(float), day_bars["low"].astype(float),
                       day_bars["close"].astype(float), atr_period)
            if atr <= 0:
                continue
            for h, m in hm:
                as_of = day + pd.Timedelta(hours=h, minutes=m)
                upto = day_bars[day_bars.index <= as_of]
                v = velocity(upto, k=k, atr_period=atr_period)
                if v is None:
                    continue
                entry = float(upto["close"].iloc[-1])
                fwd = day_bars[day_bars.index <= as_of + pd.Timedelta(minutes=horizon_min)]
                if len(fwd) == 0 or fwd.index[-1] <= upto.index[-1]:
                    continue
                exitp = float(fwd["close"].iloc[-1])
                sign = 1.0 if v >= 0 else -1.0
                fwd_pct = (exitp - entry) / entry * 100.0 * sign
                fwd_atr = (exitp - entry) / atr * sign
                buckets.setdefault(_bucket(abs(v)), []).append((fwd_atr, fwd_pct))
    by_bucket = {b: _stats(rows, T) for b, rows in buckets.items()}
    return {"by_bucket": by_bucket, "baseline": by_bucket.get("<0.5", _stats([], T)),
            "params": {"k": k, "horizon_min": horizon_min, "atr_period": atr_period, "T": T}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--T", type=float, default=0.75)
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
    out = evaluate_velocity(bars_by_ticker, k=args.k, horizon_min=args.horizon, T=args.T)
    print(f"\n=== VELOCITY BACKTEST — k={args.k} ({args.k*5}m), +{args.horizon}m, "
          f"beat-theta T={args.T} ATR ===")
    print(f"{'|velocity|':<10} {'n':>6} {'mean_fwd_atr':>13} {'hit%>=T':>9} {'mean_fwd%':>10}")
    for b in ["<0.5", "0.5-1.5", "1.5-3", "3+"]:
        st = out["by_bucket"].get(b)
        if st:
            print(f"{b:<10} {st['n']:>6} {st['mean_fwd_atr']:>13.3f} "
                  f"{st['hit_rate']*100:>8.0f}% {st['mean_fwd_pct']:>+9.3f}%")
    bl = out["baseline"]
    print(f"\nBASELINE (<0.5): mean_fwd_atr {bl['mean_fwd_atr']:.3f}, hit {bl['hit_rate']*100:.0f}%")
    outp = Path("output/scan/velocity_backtest.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2, default=str))
    print(f"saved -> {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
