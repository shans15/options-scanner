"""XSP ATR bull put spread weekly backtest.

Strategy (Milkman Trades — ATR-Based SPX Premium Selling, scaled to XSP):
  Entry : Monday open (~10:00 ET)
  Short : put at round_half(prior_weekly_close − 1.0 × weekly_ATR14)
  Long  : put 5 points below short (hedge leg)
  Credit: BS spread price at entry
  Exit  : Friday PM cash settlement — no stops, no adjustments
  Gate  : natural credit must be positive

XSP vs SPX:
  XSP = SPX / 10, $100 multiplier (identical notional per point to SPX)
  5-point wide spread → $500 max risk per lot, ~$30 avg credit
  Strikes in $0.50 increments
  Cash-settled European (no early assignment risk)

We use SPY daily bars as the XSP/SPX price proxy (SPY ≈ SPX/10).
IV proxy = VIX close at Monday entry (VIX/100 = 30-day annualized implied vol).
Fallback = 20-session trailing realized vol if VIX unavailable for that date.
Use --no-vix to force realized-vol mode.

Usage:
    python3 -m scripts.xsp_backtest --weeks 300
    python3 -m scripts.xsp_backtest --weeks 300 --no-vix           # realized vol
    python3 -m scripts.xsp_backtest --weeks 150 --atr-mult 1.5 --spread-width 10
    python3 -m scripts.xsp_backtest --weeks 300 --output output/backtest/xsp_300w.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

from data.sources.schwab_source import SchwabSource

try:
    from py_vollib.black_scholes import black_scholes as _bs_price
    _PYVOLLIB = True
except ImportError:
    _PYVOLLIB = False
    from scipy.stats import norm as _norm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TICKER = "SPY"          # proxy for XSP
ATR_PERIOD = 14         # weekly bars
IV_LOOKBACK = 20        # daily sessions for realized vol
MULTIPLIER = 100        # XSP $100/point
FEES_PER_SIDE = 0.65    # per contract per leg (open only — cash settlement, no close leg)
SLIPPAGE_SPREAD = 0.02  # slippage on credit ($0.02/share = $2/lot — spreads are liquid)
CORPUS = 591.0
MARGIN_BUFFER = 1.05    # margin = spread_width * MULTIPLIER * MARGIN_BUFFER

# ---------------------------------------------------------------------------
# BS helpers (reused from double_backtest)
# ---------------------------------------------------------------------------

def _scipy_bs_put(S, K, T, r, sigma):
    from scipy.stats import norm
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 1e-9 or sigma <= 0 or S <= 0 or K <= 0:
        return max(K - S, 0.0)
    try:
        if _PYVOLLIB:
            return max(float(_bs_price('p', S, K, T, r, sigma)), 0.0)
        return max(_scipy_bs_put(S, K, T, r, sigma), 0.0)
    except Exception:
        return max(K - S, 0.0)


def spread_credit(S, short_K, long_K, T, r, sigma):
    """Net credit for selling short_K / buying long_K put spread."""
    return bs_put(S, short_K, T, r, sigma) - bs_put(S, long_K, T, r, sigma)


def t_years_weekly(entry_day: pd.Timestamp, expiry_day: pd.Timestamp) -> float:
    """Calendar days (not trading days) to expiry, annualized."""
    cal_days = max((expiry_day - entry_day).days, 1)
    return cal_days / 365.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_vix_daily(schwab: SchwabSource, weeks: int) -> pd.Series:
    """Return daily VIX close series. VIX/100 = annualized 30d implied vol."""
    days = weeks * 7 + 120
    print(f"[data] fetching {days}d of $VIX daily closes...")
    try:
        df = schwab.fetch_price_history_ohlcv("$VIX", days)
        if df is None or df.empty:
            print("[data] $VIX unavailable — will use realized vol fallback")
            return pd.Series(dtype=float)
        if df.index.tz is None:
            df = df.tz_localize("UTC")
        df = df.tz_convert("America/New_York")
        s = df["close"].astype(float)
        print(f"[data] VIX loaded: {s.index[0].date()} → {s.index[-1].date()}  "
              f"range {s.min():.1f}–{s.max():.1f}")
        return s
    except Exception as exc:
        print(f"[data] $VIX fetch failed ({exc}) — will use realized vol fallback")
        return pd.Series(dtype=float)


def vix_iv_at(vix_series: pd.Series, as_of: pd.Timestamp) -> Optional[float]:
    """Return VIX/100 for the last available day at/before as_of, or None."""
    if vix_series.empty:
        return None
    past = vix_series[vix_series.index <= as_of]
    if past.empty:
        return None
    return float(past.iloc[-1]) / 100.0


def vix_bucket(vix_level: Optional[float]) -> str:
    """Classify raw VIX level (not divided by 100) into regime."""
    if vix_level is None:
        return "UNKNOWN"
    v = vix_level * 100  # back to VIX points
    if v < 15:
        return "LOW_VIX"      # calm market
    if v < 20:
        return "MID_VIX"      # normal
    if v < 30:
        return "HIGH_VIX"     # elevated
    return "SPIKE_VIX"        # crisis / >30


def load_daily_bars(schwab: SchwabSource, weeks: int) -> pd.DataFrame:
    """Return daily OHLCV for SPY covering weeks * 7 + 90 calendar days."""
    days = weeks * 7 + 120
    print(f"[data] fetching {days}d of SPY daily bars...")
    df = schwab.fetch_price_history_ohlcv(TICKER, days)
    if df is None or df.empty:
        raise RuntimeError("No SPY daily data returned")
    if df.index.tz is None:
        df = df.tz_localize("UTC")
    df = df.tz_convert("America/New_York")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    print(f"[data] loaded {len(df)} daily bars: {df.index[0].date()} → {df.index[-1].date()}")
    return df


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV to week-ending-Friday weekly bars."""
    weekly = daily.resample("W-FRI").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()
    return weekly


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def weekly_atr(weekly: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    high = weekly["high"].astype(float)
    low = weekly["low"].astype(float)
    close = weekly["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def realized_iv(daily_close: pd.Series, as_of: pd.Timestamp,
                lookback: int = IV_LOOKBACK) -> Optional[float]:
    closes = daily_close[daily_close.index < as_of].tail(lookback + 1)
    if len(closes) < lookback + 1:
        return None
    lr = np.log(closes / closes.shift(1)).dropna()
    sig = float(lr.std(ddof=1)) * math.sqrt(252.0)
    return sig if sig > 0 else None


# ---------------------------------------------------------------------------
# Strike selection
# ---------------------------------------------------------------------------

def round_to_half(x: float) -> float:
    """Round to nearest $0.50 (XSP tick)."""
    return round(x * 2) / 2


def pick_strikes(prior_close: float, atr: float,
                 atr_mult: float, spread_width: float):
    short_K = round_to_half(prior_close - atr_mult * atr)
    long_K = short_K - spread_width
    return short_K, long_K


# ---------------------------------------------------------------------------
# Settlement P&L
# ---------------------------------------------------------------------------

def settlement_pnl(credit: float, settlement: float,
                   short_K: float, long_K: float,
                   spread_width: float) -> dict:
    """
    Cash-settled P&L at expiry.
    Short put liability: max(short_K - settlement, 0)
    Long put asset:     max(long_K  - settlement, 0)
    """
    short_val = max(short_K - settlement, 0.0)
    long_val = max(long_K - settlement, 0.0)
    spread_val = short_val - long_val          # net liability
    gross_pnl = (credit - spread_val) * MULTIPLIER
    net_pnl = gross_pnl - 2 * FEES_PER_SIDE  # 2 legs to open (cash-settled, no close leg)
    net_pnl -= SLIPPAGE_SPREAD * MULTIPLIER

    if settlement >= short_K:
        outcome = "WIN"
    elif settlement <= long_K:
        outcome = "LOSS"
    else:
        outcome = "PARTIAL"

    pnl_pct_credit = (credit - spread_val) / credit * 100.0 if credit > 0 else 0.0
    max_risk = (spread_width - credit) * MULTIPLIER

    return {
        "outcome": outcome,
        "gross_pnl": round(gross_pnl, 2),
        "net_pnl": round(net_pnl, 2),
        "spread_val_at_settlement": round(spread_val, 4),
        "pnl_pct_credit": round(pnl_pct_credit, 2),
        "max_risk": round(max_risk, 2),
    }


# ---------------------------------------------------------------------------
# Vol regime helpers
# ---------------------------------------------------------------------------

def vol_regime(atr_pct: float, trailing_atr_pcts: list) -> str:
    if len(trailing_atr_pcts) < 20:
        return "NA"
    med = float(np.median(trailing_atr_pcts))
    return "HIGH" if atr_pct >= med else "LOW"


def above_200ma(daily_close: pd.Series, as_of: pd.Timestamp) -> Optional[bool]:
    past = daily_close[daily_close.index < as_of].tail(210)
    if len(past) < 200:
        return None
    ma200 = float(past.tail(200).mean())
    spot = float(past.iloc[-1])
    return spot > ma200


# ---------------------------------------------------------------------------
# Summary + Wilson CI
# ---------------------------------------------------------------------------

def wilson_ci(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (round(max(center - half, 0), 3), round(min(center + half, 1), 3))


def summarize(trades: list, spread_width: float) -> dict:
    n = len(trades)
    if n == 0:
        return {"n_trades": 0}
    wins = sum(1 for t in trades if t["outcome"] == "WIN")
    losses = sum(1 for t in trades if t["outcome"] == "LOSS")
    partials = sum(1 for t in trades if t["outcome"] == "PARTIAL")
    nets = [t["net_pnl"] for t in trades]
    credits = [t["credit"] for t in trades]
    cum = np.cumsum(nets)
    peak = np.maximum.accumulate(cum)
    max_dd = float((peak - cum).max())

    # consecutive loss streak
    max_cons_loss = cur_cons = 0
    for t in trades:
        if t["outcome"] != "WIN":
            cur_cons += 1
            max_cons_loss = max(max_cons_loss, cur_cons)
        else:
            cur_cons = 0

    margin_per_lot = (spread_width - float(np.mean(credits))) * MULTIPLIER * MARGIN_BUFFER
    return {
        "n_trades": n,
        "win_rate": round(wins / n, 4),
        "loss_rate": round(losses / n, 4),
        "partial_rate": round(partials / n, 4),
        "wilson_ci_win": wilson_ci(wins, n),
        "avg_credit": round(float(np.mean(credits)), 4),
        "avg_net_pnl": round(float(np.mean(nets)), 2),
        "total_net_pnl": round(float(sum(nets)), 2),
        "max_drawdown_usd": round(max_dd, 2),
        "max_consec_non_win": max_cons_loss,
        "approx_margin_per_lot": round(margin_per_lot, 2),
        "min_corpus_half_kelly": round(margin_per_lot * 2, 2),
    }


def print_summary(trades: list, summary: dict, spread_width: float) -> None:
    n = summary["n_trades"]
    if n == 0:
        print("No trades generated.")
        return
    print("\n" + "=" * 65)
    print("XSP ATR BULL PUT SPREAD — BACKTEST SUMMARY")
    print("=" * 65)
    print(f"  Trades        : {n}")
    print(f"  Win rate      : {summary['win_rate']:.1%}  (95% CI: {summary['wilson_ci_win']})")
    print(f"  Loss rate     : {summary['loss_rate']:.1%}  (full max-loss hits)")
    print(f"  Partial rate  : {summary['partial_rate']:.1%}  (between strikes at settlement)")
    print(f"  Avg credit    : ${summary['avg_credit']:.2f}/share  (${summary['avg_credit']*MULTIPLIER:.2f}/lot)")
    print(f"  Avg net P&L   : ${summary['avg_net_pnl']:.2f}/lot")
    print(f"  Total net P&L : ${summary['total_net_pnl']:,.2f}  (1-lot, all trades)")
    print(f"  Max drawdown  : ${summary['max_drawdown_usd']:.2f}")
    print(f"  Max consec non-win: {summary['max_consec_non_win']}")
    print(f"\n  --- Sizing (5-pt spread, margin ≈ ${summary['approx_margin_per_lot']:.0f}/lot) ---")
    print(f"  Min corpus for half-Kelly: ${summary['min_corpus_half_kelly']:.0f}")
    print(f"  At $591 corpus: {'❌ UNDER-CAPITALISED' if 591 < summary['approx_margin_per_lot'] else '✅ FITS'}")
    print(f"  At $1,300    : {'❌' if 1300 < summary['approx_margin_per_lot'] else '✅'}")
    print(f"  At $3,900    : {'✅'}")

    # By regime
    print("\n  --- By vol regime (trailing ATR% vs median) ---")
    for regime in ("HIGH", "LOW", "NA"):
        rt = [t for t in trades if t.get("vol_regime") == regime]
        if not rt:
            continue
        rw = sum(1 for t in rt if t["outcome"] == "WIN")
        rn = len(rt)
        rnet = sum(t["net_pnl"] for t in rt)
        print(f"  {regime:4s}: n={rn:3d}  win={rw/rn:.1%}  net=${rnet:,.2f}")

    # By market trend (200 MA)
    print("\n  --- By market trend (above/below 200d MA at entry) ---")
    for trend_key in ("ABOVE_200MA", "BELOW_200MA", "UNKNOWN"):
        rt = [t for t in trades if t.get("trend_200ma") == trend_key]
        if not rt:
            continue
        rw = sum(1 for t in rt if t["outcome"] == "WIN")
        rn = len(rt)
        rnet = sum(t["net_pnl"] for t in rt)
        print(f"  {trend_key:<12}: n={rn:3d}  win={rw/rn:.1%}  net=${rnet:,.2f}")

    # By VIX bucket
    has_vix = any(t.get("vix_bucket", "UNKNOWN") != "UNKNOWN" for t in trades)
    if has_vix:
        print("\n  --- By VIX regime at entry ---")
        avg_vix_all = [t["vix_level"] * 100 for t in trades if t.get("vix_level")]
        if avg_vix_all:
            print(f"  avg VIX across all trades: {sum(avg_vix_all)/len(avg_vix_all):.1f}")
        for bucket in ("LOW_VIX", "MID_VIX", "HIGH_VIX", "SPIKE_VIX", "UNKNOWN"):
            rt = [t for t in trades if t.get("vix_bucket") == bucket]
            if not rt:
                continue
            rw = sum(1 for t in rt if t["outcome"] == "WIN")
            rn = len(rt)
            rnet = sum(t["net_pnl"] for t in rt)
            avg_cr = sum(t["credit_usd"] for t in rt) / rn
            avg_vix = sum(t["vix_level"] * 100 for t in rt if t.get("vix_level")) / rn
            print(f"  {bucket:<10}: n={rn:3d}  VIX~{avg_vix:4.1f}  "
                  f"win={rw/rn:.1%}  avg_credit=${avg_cr:.2f}  net=${rnet:,.2f}")

    print("=" * 65)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="XSP ATR bull put spread backtest")
    ap.add_argument("--weeks", type=int, default=300,
                    help="backtest lookback in weeks (default 300 ≈ 5.8 years)")
    ap.add_argument("--atr-mult", type=float, default=1.0,
                    help="ATR multiplier for short put strike (default 1.0)")
    ap.add_argument("--spread-width", type=float, default=5.0,
                    help="spread width in points (default 5.0 → $500 max risk)")
    ap.add_argument("--rate", type=float, default=0.04,
                    help="risk-free rate (default 0.04)")
    ap.add_argument("--iv-override", type=float, default=None,
                    help="fixed IV; overrides both VIX and realized-vol")
    ap.add_argument("--no-vix", action="store_true",
                    help="skip VIX fetch; use 20d trailing realized vol as IV proxy")
    ap.add_argument("--output", type=Path,
                    default=Path(f"output/backtest/xsp_{datetime.now():%Y%m%d_%H%M}.csv"))
    args = ap.parse_args(argv)

    schwab = SchwabSource()
    daily = load_daily_bars(schwab, args.weeks)
    weekly = to_weekly(daily)
    atr_series = weekly_atr(weekly, ATR_PERIOD)

    daily_close = daily["close"].astype(float)

    # VIX series (empty if --no-vix or fetch fails)
    vix_series: pd.Series = pd.Series(dtype=float)
    if not args.no_vix and args.iv_override is None:
        vix_series = load_vix_daily(schwab, args.weeks)

    warmup = ATR_PERIOD + IV_LOOKBACK + 2
    weekly_dates = weekly.index.tolist()

    if len(weekly_dates) < warmup + 1:
        print("[error] not enough data")
        return 1

    print(f"[scan] scanning {len(weekly_dates) - warmup} weeks...")

    trades: list = []
    trailing_atr_pcts: list = []

    for i in range(warmup, len(weekly_dates)):
        # This week's Friday expiry
        expiry_friday = weekly_dates[i]

        # Entry is the Monday of this week
        entry_monday = expiry_friday - timedelta(days=4)

        # Prior week's close (previous Friday)
        prior_friday = weekly_dates[i - 1]
        prior_close = float(weekly.loc[prior_friday, "close"])

        # ATR from prior week
        atr_val = atr_series.iloc[i - 1]
        if pd.isna(atr_val) or atr_val <= 0:
            continue

        atr_pct = float(atr_val) / prior_close * 100.0

        # Strike selection
        short_K, long_K = pick_strikes(prior_close, float(atr_val),
                                       args.atr_mult, args.spread_width)
        if short_K <= 0 or long_K <= 0:
            continue

        # IV at entry — priority: override > VIX > realized vol
        entry_ts = pd.Timestamp(entry_monday).tz_localize("America/New_York") \
            if pd.Timestamp(entry_monday).tzinfo is None \
            else pd.Timestamp(entry_monday)

        iv_source = "override"
        sigma = args.iv_override
        if sigma is None:
            vix_iv = vix_iv_at(vix_series, entry_ts)
            if vix_iv is not None:
                sigma = vix_iv
                iv_source = "vix"
            else:
                sigma = realized_iv(daily_close, entry_ts)
                iv_source = "realized"
        if sigma is None:
            continue

        raw_vix = sigma if iv_source == "vix" else None

        # Entry spot: Monday open (use prior Friday close as proxy if Monday is missing)
        entry_spot = prior_close
        try:
            mon_rows = daily[(daily.index.date == entry_monday.date())]
            if len(mon_rows) > 0:
                entry_spot = float(mon_rows["open"].iloc[0])
        except Exception:
            pass

        # Time to expiry
        T = t_years_weekly(pd.Timestamp(entry_monday), pd.Timestamp(expiry_friday))

        # Entry credit
        credit = spread_credit(entry_spot, short_K, long_K, T, args.rate, sigma)
        if credit <= 0:
            continue

        # Settlement: Friday close
        settlement = float(weekly.loc[expiry_friday, "close"])

        # P&L
        result = settlement_pnl(credit, settlement, short_K, long_K, args.spread_width)

        # Vol regime
        v_regime = vol_regime(atr_pct, trailing_atr_pcts)
        trailing_atr_pcts.append(atr_pct)
        if len(trailing_atr_pcts) > 60:
            trailing_atr_pcts.pop(0)

        # Trend
        ab200 = above_200ma(daily_close, entry_ts)
        trend_key = "ABOVE_200MA" if ab200 is True else \
                    "BELOW_200MA" if ab200 is False else "UNKNOWN"

        # ATR % bucket
        atr_bucket = "HIGH_VOL" if atr_pct >= 2.0 else \
                     "MID_VOL" if atr_pct >= 1.0 else "LOW_VOL"

        v_bucket = vix_bucket(raw_vix)

        trades.append({
            "week_ending": expiry_friday.date().isoformat(),
            "entry_monday": entry_monday.date().isoformat(),
            "prior_close": round(prior_close, 2),
            "atr_weekly": round(float(atr_val), 3),
            "atr_pct": round(atr_pct, 3),
            "short_strike": short_K,
            "long_strike": long_K,
            "spread_width": args.spread_width,
            "iv_used": round(sigma, 4),
            "entry_spot": round(entry_spot, 2),
            "credit": round(credit, 4),
            "credit_usd": round(credit * MULTIPLIER, 2),
            "settlement": round(settlement, 2),
            "outcome": result["outcome"],
            "net_pnl": result["net_pnl"],
            "gross_pnl": result["gross_pnl"],
            "pnl_pct_credit": result["pnl_pct_credit"],
            "max_risk_usd": result["max_risk"],
            "vol_regime": v_regime,
            "trend_200ma": trend_key,
            "atr_bucket": atr_bucket,
            "vix_level": round(raw_vix, 4) if raw_vix is not None else None,
            "vix_bucket": v_bucket,
            "iv_source": iv_source,
        })

    print(f"[scan] done — {len(trades)} trades")

    summary = summarize(trades, args.spread_width)
    print_summary(trades, summary, args.spread_width)

    # Write CSV
    if trades:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trades[0].keys()))
            writer.writeheader()
            writer.writerows(trades)
        print(f"\n[output] trades → {args.output}")

        json_path = args.output.with_suffix(".json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[output] summary → {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
