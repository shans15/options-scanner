"""SPY 0DTE put 'double' backtest — two entry windows, BS-repriced triple-barrier exits.

Strategy:
  Window A: 10:00–10:45 ET, all 5 filters → hold to 13:55 ET
  Window B: 12:00 ET exactly, 2 filters → hold 90 min
  Exit: +100% TP, -50% SL, time stop
  Instrument: SPY 0DTE put, 45-50 delta, 1 contract

Assumptions:
  - IV proxy = trailing 20-session realized vol (use --iv-override for sensitivity)
  - Sigma frozen at entry for the whole trade (no intraday vol dynamics)
  - TP/SL are ratios of BS model price — level error largely cancels

Usage:
    python3 -m scripts.double_backtest --days 180
    python3 -m scripts.double_backtest --days 180 --iv-override 0.18
    python3 -m scripts.double_backtest --days 90 --no-cache --output output/backtest/double_test.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import warnings
from datetime import date, datetime, time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

from domain.scan.velocity import velocity, _atr
from domain.scan.rvol import rvol_at
from domain.mr.vwap import compute_vwap
from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
from data.sources.historical_intraday import load_or_fetch_history, cache_path_for
from data.sources.schwab_source import SchwabSource

try:
    from py_vollib.black_scholes import black_scholes as _bs_price
    from py_vollib.black_scholes.greeks.analytical import delta as _bs_delta
    _PYVOLLIB = True
except ImportError:
    _PYVOLLIB = False
    from scipy.stats import norm as _norm

ET = "America/New_York"
TICKER = "SPY"

# Strategy constants
VEL_K = 6
VEL_THRESH = -1.0
ATR_PERIOD = 14
BELOW_OPEN_PCT = -0.10      # price must be <= -0.10% from session open
RVOL_MIN = 1.2
RVOL_LOOKBACK = 20
TARGET_DELTA = 0.475
TP_MULT = 2.0
SL_MULT = 0.5
WINDOW_A_START = time(10, 0)
WINDOW_A_END = time(10, 45)
WINDOW_A_STOP = time(13, 55)
WINDOW_B_TIME = time(12, 0)
WINDOW_B_HOLD_MIN = 90
IV_LOOKBACK_SESS = 20
VOLREG_LOOKBACK_SESS = 60
CORPUS = 1500.0
FEES_PER_SIDE = 0.65
SLIPPAGE_PER_SIDE = 2.00
_CACHE_DIR = _ROOT / "cache" / "intraday_5m"

# Kicker constants (monthly deep-OTM put)
KICKER_DELTA_TARGET = 0.07   # ~7-delta (~8% OTM for 21-session put)
KICKER_BUDGET = 50.0          # target risk per monthly kicker (1 contract min)
KICKER_TP_MULT = 10.0         # exit at 10x entry price
KICKER_HOLD_SESSIONS = 21     # ~1 trading month

# ---------------------------------------------------------------------------
# BS pricing helpers
# ---------------------------------------------------------------------------

def _scipy_bs_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * _norm.cdf(-d2) - S * _norm.cdf(-d1)


def bs_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """BS put price; intrinsic floor at T<=0 or bad params."""
    if T <= 1e-9 or sigma <= 0 or S <= 0 or K <= 0:
        return max(K - S, 0.0)
    try:
        if _PYVOLLIB:
            return max(float(_bs_price('p', S, K, T, r, sigma)), 0.0)
        else:
            return max(_scipy_bs_put(S, K, T, r, sigma), 0.0)
    except Exception:
        return max(K - S, 0.0)


def bs_put_delta(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """BS put delta (negative); 0 on failure."""
    if T <= 1e-9 or sigma <= 0:
        return -1.0 if S < K else 0.0
    try:
        if _PYVOLLIB:
            return float(_bs_delta('p', S, K, T, r, sigma))
        else:
            d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
            return float(_norm.cdf(d1) - 1.0)
    except Exception:
        return 0.0


def t_years(ts_et: pd.Timestamp) -> float:
    """Trading-year fraction remaining in session: mins to 16:00 ET / 390 / 252."""
    close_ts = ts_et.normalize().replace(hour=16, minute=0, second=0, microsecond=0)
    if close_ts.tzinfo is None and ts_et.tzinfo is not None:
        close_ts = close_ts.tz_localize(ts_et.tzinfo)
    mins = max((close_ts - ts_et).total_seconds() / 60.0, 0.0)
    return (mins / 390.0) / 252.0


def realized_iv(daily_close: pd.Series, as_of_day, lookback: int = IV_LOOKBACK_SESS) -> Optional[float]:
    """Trailing realized vol from daily closes before as_of_day, annualized."""
    closes = daily_close[daily_close.index < as_of_day].tail(lookback + 1)
    if len(closes) < lookback + 1:
        return None
    lr = np.log(closes / closes.shift(1)).dropna()
    sig = float(lr.std(ddof=1)) * math.sqrt(252.0)
    return sig if sig > 0 else None


def pick_put_strike(S: float, T: float, r: float, sigma: float,
                    target: float = TARGET_DELTA) -> float:
    """Strike closest to |delta|=target on a $1 grid around spot."""
    lo = max(int(math.floor(S)) - 15, 1)
    hi = int(math.ceil(S)) + 16
    cands = range(lo, hi)
    best, best_dist = float(S), float("inf")
    for K in cands:
        d = abs(abs(bs_put_delta(S, float(K), T, r, sigma)) - target)
        if d < best_dist:
            best_dist = d
            best = float(K)
    return best


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------

def _month_fetcher(schwab: SchwabSource, days_guard: int):
    """Return a fetcher(ticker, year_month) closure for load_or_fetch_history."""
    from data.sources.intraday_bars import fetch_intraday_history_5m

    def _fetch(ticker: str, year_month: str) -> pd.DataFrame:
        # Derive start/end for the month and fetch in <=10-day chunks
        y, m = int(year_month[:4]), int(year_month[5:7])
        import calendar
        _, last_day = calendar.monthrange(y, m)
        start = pd.Timestamp(f"{year_month}-01", tz="UTC")
        end = pd.Timestamp(f"{year_month}-{last_day:02d}", tz="UTC") + pd.Timedelta(days=1)
        now = pd.Timestamp.now(tz="UTC")
        end = min(end, now)
        # Fetch via Schwab in 10-day chunks (reuses existing chunked fetcher)
        # but bound to the month window
        all_chunks = []
        cursor = start
        while cursor < end:
            chunk_end = min(cursor + pd.Timedelta(days=10), end)
            try:
                df = schwab._request(
                    "/marketdata/v1/pricehistory",
                    params={
                        "symbol": ticker,
                        "periodType": "day",
                        "frequencyType": "minute",
                        "frequency": 5,
                        "startDate": int(cursor.timestamp() * 1000),
                        "endDate": int(chunk_end.timestamp() * 1000),
                        "needExtendedHoursData": "false",
                    },
                )
                candles = df.get("candles", [])
                if candles:
                    rows = [{
                        "open": c["open"], "high": c["high"],
                        "low": c["low"], "close": c["close"],
                        "volume": c["volume"],
                        "timestamp": pd.to_datetime(c["datetime"], unit="ms", utc=True),
                    } for c in candles]
                    chunk_df = pd.DataFrame(rows).set_index("timestamp")
                    all_chunks.append(chunk_df)
            except Exception:
                pass
            cursor = chunk_end
        if not all_chunks:
            return pd.DataFrame()
        return pd.concat(all_chunks).sort_index()

    return _fetch


def load_spy_bars(schwab: SchwabSource, days: int, use_cache: bool = True) -> pd.DataFrame:
    """Return ET-indexed RTH 5-min OHLCV for SPY covering days+90 calendar days."""
    total_days = days + 90
    print(f"[data] fetching {total_days}d of SPY 5-min bars (cache={'on' if use_cache else 'off'})...")

    # Simpler path: use the existing with-fallback fetcher
    df = fetch_intraday_history_5m_with_fallback(schwab, TICKER, days=total_days)

    if df is None or df.empty:
        raise RuntimeError("No SPY bar data returned")

    # Convert to ET and filter RTH
    if df.index.tz is None:
        df = df.tz_localize("UTC")
    df = df.tz_convert(ET)
    t = df.index.time
    df = df[(t >= time(9, 30)) & (t < time(16, 0))].copy()
    df = df[~df.index.duplicated(keep="first")].sort_index()
    print(f"[data] loaded {len(df)} RTH bars spanning {df.index[0].date()} → {df.index[-1].date()}")
    return df


# ---------------------------------------------------------------------------
# Vol regime helper
# ---------------------------------------------------------------------------

def atr_pct_at_10(all_bars: pd.DataFrame, day: pd.Timestamp) -> Optional[float]:
    """ATR(14) on 5-min bars up to 10:00 ET on day, as % of spot."""
    # Build a 10:00 ET timestamp on the given day
    day_date = day.date() if hasattr(day, 'date') else day
    ts_10 = pd.Timestamp(datetime.combine(day_date, time(10, 0)), tz=ET)
    upto = all_bars[all_bars.index <= ts_10].tail(ATR_PERIOD + VEL_K + 5)
    if len(upto) < ATR_PERIOD + 2:
        return None
    a = _atr(upto["high"].astype(float), upto["low"].astype(float),
             upto["close"].astype(float), ATR_PERIOD)
    spot = float(upto["close"].iloc[-1])
    return (a / spot) * 100.0 if a > 0 and spot > 0 else None


# ---------------------------------------------------------------------------
# Signal detection
# ---------------------------------------------------------------------------

def find_signal(day_date: date, dbars: pd.DataFrame, all_bars: pd.DataFrame,
                prior_close: Optional[float], rvol_min: float,
                vel_k: int, vel_thresh: float) -> Optional[dict]:
    """Return first valid signal for the session, or None.

    Tries Window A (10:00–10:45) bar by bar, then Window B (12:00) if A is empty.
    """
    if len(dbars) < 2:
        return None

    session_open = float(dbars["open"].iloc[0])

    # --- Window A ---
    win_a_bars = dbars[
        (dbars.index.time >= WINDOW_A_START) &
        (dbars.index.time <= WINDOW_A_END)
    ]
    for ts, _bar in win_a_bars.iterrows():
        spot = float(dbars.loc[dbars.index <= ts, "close"].iloc[-1])

        # 1. Velocity (cross-session tail — same-day bars insufficient before ~11:15)
        upto = all_bars[all_bars.index <= ts].tail(60)
        v = velocity(upto, k=vel_k, atr_period=ATR_PERIOD)
        if v is None or v > vel_thresh:
            continue

        # 2. Below open by >0.1%
        pct_from_open = (spot - session_open) / session_open * 100.0
        if pct_from_open > BELOW_OPEN_PCT:
            continue

        # 3. Below VWAP
        session_so_far = dbars[dbars.index <= ts]
        vwap = compute_vwap(session_so_far)
        if vwap is None or spot >= vwap:
            continue

        # 4. RVOL >= min
        rv = rvol_at(all_bars, ts, lookback_days=RVOL_LOOKBACK)
        if rv is None or rv < rvol_min:
            continue

        # 5. Below prior close
        if prior_close is None or spot >= prior_close:
            continue

        time_stop_ts = pd.Timestamp(datetime.combine(day_date, WINDOW_A_STOP), tz=ET)
        return {
            "window": "A",
            "entry_ts": ts,
            "spot": spot,
            "velocity": round(v, 3),
            "rvol": round(rv, 3) if rv else None,
            "time_stop_ts": time_stop_ts,
        }

    # --- Window B (only if A fired nothing) ---
    win_b_bars = dbars[dbars.index.time == WINDOW_B_TIME]
    if len(win_b_bars) == 0:
        return None

    ts = win_b_bars.index[0]
    spot = float(dbars.loc[dbars.index <= ts, "close"].iloc[-1])

    # Filter 1: velocity
    upto = all_bars[all_bars.index <= ts].tail(60)
    v = velocity(upto, k=vel_k, atr_period=ATR_PERIOD)
    if v is None or v > vel_thresh:
        return None

    # Filter 3: below VWAP
    session_so_far = dbars[dbars.index <= ts]
    vwap = compute_vwap(session_so_far)
    if vwap is None or spot >= vwap:
        return None

    time_stop_ts = ts + pd.Timedelta(minutes=WINDOW_B_HOLD_MIN)
    return {
        "window": "B",
        "entry_ts": ts,
        "spot": spot,
        "velocity": round(v, 3),
        "rvol": None,
        "time_stop_ts": time_stop_ts,
    }


# ---------------------------------------------------------------------------
# Triple-barrier exit simulation
# ---------------------------------------------------------------------------

def _mk_exit(outcome: str, exit_ts: pd.Timestamp, exit_px: float,
             entry_ts: pd.Timestamp, entry_px: float) -> dict:
    hold_min = int((exit_ts - entry_ts).total_seconds() // 60)
    pnl_pct = (exit_px / entry_px - 1.0) * 100.0
    net_pnl = (exit_px - entry_px) * 100 - 2 * (FEES_PER_SIDE + SLIPPAGE_PER_SIDE)
    return {
        "outcome": outcome,
        "exit_ts": exit_ts,
        "exit_price": round(exit_px, 4),
        "hold_min": hold_min,
        "pnl_pct": round(pnl_pct, 2),
        "net_pnl": round(net_pnl, 2),
    }


def simulate_exit(entry_ts: pd.Timestamp, entry_px: float, strike: float,
                  sigma: float, r: float, dbars: pd.DataFrame,
                  time_stop_ts: pd.Timestamp, spot_entry: float) -> dict:
    """Walk 5-min bars after entry_ts, applying TP/SL/time barriers."""
    tp_px = entry_px * TP_MULT
    sl_px = entry_px * SL_MULT

    walk = dbars[(dbars.index > entry_ts) & (dbars.index <= time_stop_ts)]
    last_px = entry_px
    exit_spot = spot_entry

    for ts, bar in walk.iterrows():
        T = t_years(ts)
        # Put moves inverse to spot: low spot → high put price
        px_hi = bs_put(float(bar["low"]), strike, T, r, sigma)   # best put price
        px_lo = bs_put(float(bar["high"]), strike, T, r, sigma)  # worst put price
        px_cl = bs_put(float(bar["close"]), strike, T, r, sigma)
        last_px = px_cl
        exit_spot = float(bar["close"])

        # SL checked first (conservative — matches scanner_v2_pnl_backtest)
        if px_lo <= sl_px:
            res = _mk_exit("SL", ts, sl_px, entry_ts, entry_px)
            res["spy_move_pct"] = round((exit_spot / spot_entry - 1.0) * 100, 3)
            return res
        if px_hi >= tp_px:
            res = _mk_exit("TP", ts, tp_px, entry_ts, entry_px)
            res["spy_move_pct"] = round((exit_spot / spot_entry - 1.0) * 100, 3)
            return res

    # Time stop
    exit_ts = walk.index[-1] if len(walk) > 0 else entry_ts
    res = _mk_exit("TIME", exit_ts, last_px, entry_ts, entry_px)
    res["spy_move_pct"] = round((exit_spot / spot_entry - 1.0) * 100, 3)
    return res


# ---------------------------------------------------------------------------
# Summary + Wilson CI
# ---------------------------------------------------------------------------

def wilson_ci(wins: int, trials: int, z: float = 1.96) -> tuple:
    if trials == 0:
        return (0.0, 0.0)
    p = wins / trials
    denom = 1 + z ** 2 / trials
    center = (p + z ** 2 / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z ** 2 / (4 * trials ** 2)) / denom
    return (round(max(center - half, 0), 3), round(min(center + half, 1), 3))


def summarize(trades: list) -> dict:
    n = len(trades)
    if n == 0:
        return {"n_trades": 0}
    tp = sum(1 for t in trades if t["outcome"] == "TP")
    sl = sum(1 for t in trades if t["outcome"] == "SL")
    tm = sum(1 for t in trades if t["outcome"] == "TIME")
    pnls = [t["pnl_pct"] for t in trades]
    nets = [t["net_pnl"] for t in trades]
    cum = np.cumsum(nets)
    peak = np.maximum.accumulate(cum)
    max_dd = float((peak - cum).max())

    # By window
    for w in ("A", "B"):
        wt = [t for t in trades if t["window"] == w]
        wtp = sum(1 for t in wt if t["outcome"] == "TP")

    # By vol regime
    for regime in ("HIGH", "LOW", "NA"):
        rt = [t for t in trades if t.get("vol_regime") == regime]

    return {
        "n_trades": n,
        "n_window_a": sum(1 for t in trades if t["window"] == "A"),
        "n_window_b": sum(1 for t in trades if t["window"] == "B"),
        "doubling_rate": round(tp / n, 3),
        "sl_rate": round(sl / n, 3),
        "time_rate": round(tm / n, 3),
        "mean_pnl_pct": round(float(np.mean(pnls)), 2),
        "median_pnl_pct": round(float(np.median(pnls)), 2),
        "total_pnl_usd": round(float(sum(nets)), 2),
        "max_drawdown_usd": round(max_dd, 2),
        "max_drawdown_pct_corpus": round(max_dd / CORPUS * 100, 1),
        "wilson_ci_doubling": wilson_ci(tp, n),
    }


def print_summary(trades: list, summary: dict) -> None:
    print("\n" + "=" * 60)
    print("DOUBLE BACKTEST — SUMMARY")
    print("=" * 60)
    n = summary["n_trades"]
    if n == 0:
        print("No trades generated.")
        return
    print(f"  Trades total  : {n}  (Window A: {summary['n_window_a']}, B: {summary['n_window_b']})")
    print(f"  Doubling rate : {summary['doubling_rate']:.1%}  (95% CI: {summary['wilson_ci_doubling']})")
    print(f"  SL rate       : {summary['sl_rate']:.1%}")
    print(f"  Time-stop rate: {summary['time_rate']:.1%}")
    print(f"  Mean P&L      : {summary['mean_pnl_pct']:+.1f}%")
    print(f"  Median P&L    : {summary['median_pnl_pct']:+.1f}%")
    print(f"  Total P&L     : ${summary['total_pnl_usd']:+.2f}")
    print(f"  Max drawdown  : ${summary['max_drawdown_usd']:.2f} ({summary['max_drawdown_pct_corpus']:.1f}% of corpus)")

    # By window
    print("\n  --- By window ---")
    for w in ("A", "B"):
        wt = [t for t in trades if t["window"] == w]
        if not wt:
            continue
        wtp = sum(1 for t in wt if t["outcome"] == "TP")
        wn = len(wt)
        print(f"  Window {w}: n={wn}, doubling={wtp/wn:.1%}, mean={np.mean([t['pnl_pct'] for t in wt]):+.1f}%")

    # By vol regime
    print("\n  --- By vol regime ---")
    for regime in ("HIGH", "LOW", "NA"):
        rt = [t for t in trades if t.get("vol_regime") == regime]
        if not rt:
            continue
        rtp = sum(1 for t in rt if t["outcome"] == "TP")
        rn = len(rt)
        print(f"  {regime:4s}: n={rn}, doubling={rtp/rn:.1%}, mean={np.mean([t['pnl_pct'] for t in rt]):+.1f}%")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Monthly kicker (deep-OTM put)
# ---------------------------------------------------------------------------

def pick_kicker_strike(S: float, T: float, r: float, sigma: float,
                       target: float = KICKER_DELTA_TARGET) -> float:
    """Strike for a deep-OTM put at target |delta|.

    Analytically approximates the target strike from BS delta inversion,
    then searches ±8 around it. Much wider than pick_put_strike which
    only covers S±15 (suitable for ATM puts, not 7-delta OTM puts).
    """
    from scipy.stats import norm as _snorm
    sigma_t = max(sigma * math.sqrt(max(T, 1e-6)), 1e-6)
    drift = (r + 0.5 * sigma ** 2) * max(T, 1e-6)
    d1_target = float(_snorm.ppf(1.0 - target))
    K_approx = S * math.exp(drift - d1_target * sigma_t)
    lo = max(int(K_approx) - 8, 1)
    hi = int(K_approx) + 9
    best, best_dist = round(K_approx), float("inf")
    for K in range(lo, hi):
        d = abs(abs(bs_put_delta(S, float(K), T, r, sigma)) - target)
        if d < best_dist:
            best_dist = d
            best = float(K)
    return best

def _kicker_sigma(daily_vix: Optional[pd.Series], entry_day: pd.Timestamp,
                  daily_close: pd.Series, r_iv: float) -> float:
    """Return sigma for kicker pricing: VIX/100 if available, else realized vol."""
    if daily_vix is not None and len(daily_vix) > 0:
        past = daily_vix[daily_vix.index.normalize() <= entry_day]
        if len(past) > 0:
            return float(past.iloc[-1]) / 100.0
    return realized_iv(daily_close, entry_day) or 0.18


def run_monthly_kicker(
    sessions: list,
    day_bars: dict,
    daily_close: pd.Series,
    r: float = 0.04,
    sigma_override: Optional[float] = None,
    schwab: Optional[object] = None,
) -> list:
    """One 7-delta OTM put per calendar month; hold up to KICKER_HOLD_SESSIONS.

    Exit conditions (checked on each daily close after entry):
      - TP: intraday low repriced at 10x entry price
      - Expire: T_rem == 0 (intrinsic value only)
    Returns list of kicker trade dicts.
    """
    daily_vix: Optional[pd.Series] = None
    if schwab is not None and sigma_override is None:
        try:
            vix_df = schwab.fetch_price_history_ohlcv("$VIX", len(sessions) + 90)
            if vix_df is not None and not vix_df.empty:
                if vix_df.index.tz is None:
                    vix_df = vix_df.tz_localize("UTC")
                vix_df = vix_df.tz_convert(ET).sort_index()
                vix_df = vix_df[~vix_df.index.duplicated(keep="last")]
                daily_vix = vix_df["close"].astype(float)
                print(f"[kicker] loaded VIX: {len(daily_vix)} bars, range {float(daily_vix.min()):.1f}–{float(daily_vix.max()):.1f}")
        except Exception as e:
            print(f"[kicker] VIX unavailable ({e}), falling back to realized vol")

    kicker_trades = []
    seen_months: set = set()

    for i, entry_day in enumerate(sessions):
        month_key = (entry_day.year, entry_day.month)
        if month_key in seen_months:
            continue
        seen_months.add(month_key)

        dbars = day_bars.get(entry_day)
        if dbars is None or dbars.empty:
            continue

        spot = float(dbars["open"].iloc[0]) if len(dbars) > 0 else float(dbars["close"].iloc[0])

        sigma = sigma_override or _kicker_sigma(daily_vix, entry_day, daily_close, r)
        T_entry = KICKER_HOLD_SESSIONS / 252.0

        strike = pick_kicker_strike(spot, T_entry, r, sigma)
        entry_px = bs_put(spot, strike, T_entry, r, sigma)
        if entry_px < 0.01:
            continue

        n_contracts = max(1, int(KICKER_BUDGET / (entry_px * 100.0)))
        actual_risk = n_contracts * entry_px * 100.0

        # Walk subsequent sessions
        exit_px = 0.0
        exit_day = entry_day
        exit_outcome = "EXPIRE"
        days_held = 0

        for j in range(i + 1, min(i + KICKER_HOLD_SESSIONS + 1, len(sessions))):
            sess = sessions[j]
            days_held += 1
            T_rem = max((KICKER_HOLD_SESSIONS - days_held) / 252.0, 0.0)

            sigma_now = sigma_override or _kicker_sigma(daily_vix, sess, daily_close, r)
            dbars_j = day_bars.get(sess)
            if dbars_j is None or dbars_j.empty:
                continue

            spot_low   = float(dbars_j["low"].min())
            spot_close = float(dbars_j["close"].iloc[-1])

            # Best intraday value (using session low as most favorable spot for put)
            px_hi = bs_put(spot_low, strike, T_rem, r, sigma_now)
            # Conservative close-of-day value
            px_lo = bs_put(spot_close, strike, T_rem, r, sigma_now)

            exit_day = sess
            exit_px = px_lo

            if px_hi >= entry_px * KICKER_TP_MULT:
                exit_px = entry_px * KICKER_TP_MULT
                exit_outcome = "TP_10x"
                break

            if T_rem <= 1e-9:
                exit_px = max(strike - spot_close, 0.0)
                exit_outcome = "EXPIRE"
                break

        gross_pnl = (exit_px - entry_px) * 100.0 * n_contracts
        fees = n_contracts * 2.0 * FEES_PER_SIDE
        net_pnl = gross_pnl - fees
        pnl_mult = exit_px / entry_px if entry_px > 0 else 0.0

        kicker_trades.append({
            "kicker_entry_date": entry_day.date().isoformat(),
            "kicker_month": f"{entry_day.year}-{entry_day.month:02d}",
            "kicker_strike": strike,
            "kicker_iv": round(sigma, 4),
            "kicker_entry_px": round(entry_px, 4),
            "kicker_exit_px": round(exit_px, 4),
            "kicker_n_contracts": n_contracts,
            "kicker_risk_usd": round(actual_risk, 2),
            "kicker_outcome": exit_outcome,
            "kicker_days_held": days_held,
            "kicker_pnl_mult": round(pnl_mult, 2),
            "kicker_net_pnl": round(net_pnl, 2),
        })

    return kicker_trades


def summarize_kicker(kicker_trades: list) -> dict:
    n = len(kicker_trades)
    if n == 0:
        return {"n_kicker": 0}
    tp = sum(1 for t in kicker_trades if t["kicker_outcome"] == "TP_10x")
    nets = [t["kicker_net_pnl"] for t in kicker_trades]
    mults = [t["kicker_pnl_mult"] for t in kicker_trades]
    return {
        "n_kicker": n,
        "n_tp_10x": tp,
        "tp_rate": round(tp / n, 3),
        "mean_pnl_mult": round(float(np.mean(mults)), 2),
        "total_kicker_pnl": round(float(sum(nets)), 2),
        "avg_risk_usd": round(float(np.mean([t["kicker_risk_usd"] for t in kicker_trades])), 2),
    }


def print_kicker_summary(kicker_trades: list, summary: dict) -> None:
    print("\n--- MONTHLY KICKER ---")
    n = summary["n_kicker"]
    if n == 0:
        print("  No kicker trades.")
        return
    print(f"  Monthly kickers : {n}  |  10x hits: {summary['n_tp_10x']} ({summary['tp_rate']:.1%})")
    print(f"  Mean mult       : {summary['mean_pnl_mult']:.2f}x")
    print(f"  Total kicker P&L: ${summary['total_kicker_pnl']:+.2f}")
    print(f"  Avg risk/month  : ${summary['avg_risk_usd']:.2f}")
    if summary["n_tp_10x"] > 0:
        hits = [t for t in kicker_trades if t["kicker_outcome"] == "TP_10x"]
        print(f"\n  10x hit dates:")
        for h in hits:
            print(f"    {h['kicker_entry_date']}  strike={h['kicker_strike']}  "
                  f"iv={h['kicker_iv']:.2f}  risk=${h['kicker_risk_usd']:.0f}  "
                  f"pnl=${h['kicker_net_pnl']:+.2f}  ({h['kicker_pnl_mult']:.1f}x)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SPY 0DTE put double backtest")
    ap.add_argument("--days", type=int, default=180,
                    help="backtest lookback in calendar days (default 180)")
    ap.add_argument("--iv-override", type=float, default=None,
                    help="fixed IV/sigma, e.g. 0.18; default = 20d realized vol")
    ap.add_argument("--rate", type=float, default=0.04,
                    help="risk-free rate (default 0.04)")
    ap.add_argument("--k", type=int, default=VEL_K,
                    help="velocity window in bars (default 6)")
    ap.add_argument("--vel-thresh", type=float, default=VEL_THRESH,
                    help="velocity threshold in ATRs (default -1.0)")
    ap.add_argument("--rvol-min", type=float, default=RVOL_MIN,
                    help="min RVOL for Window A (default 1.2)")
    ap.add_argument("--target-delta", type=float, default=TARGET_DELTA,
                    help="target |delta| for strike (default 0.475)")
    ap.add_argument("--no-cache", action="store_true",
                    help="bypass bar cache (always fetch fresh)")
    ap.add_argument("--kicker", action="store_true",
                    help="add monthly deep-OTM put kicker ($50/month, 7-delta, 21-session hold)")
    ap.add_argument("--output", type=Path,
                    default=Path(f"output/backtest/double_{datetime.now():%Y%m%d_%H%M}.csv"))
    args = ap.parse_args(argv)

    schwab = SchwabSource()
    bars = load_spy_bars(schwab, args.days, use_cache=not args.no_cache)

    # Build per-session structures
    sessions = sorted(bars.index.normalize().unique())
    day_bars: dict = {}
    for day in sessions:
        day_bars[day] = bars[bars.index.normalize() == day]

    # Daily close series for IV computation
    daily_close = pd.Series(
        {day: float(day_bars[day]["close"].iloc[-1]) for day in sessions},
        name="close",
    )
    daily_close.index = pd.DatetimeIndex([pd.Timestamp(d) for d in daily_close.index])

    # Precompute ATR% at 10:00 ET for vol-regime
    print("[setup] precomputing vol-regime ATR by session...")
    atr10_by_day: dict = {}
    for day in sessions:
        atr10_by_day[day] = atr_pct_at_10(bars, day)

    # Warm-up: skip sessions without enough context (IV needs 20 prior closes)
    warmup = IV_LOOKBACK_SESS + 2

    trades: list = []
    skipped_iv = 0
    skipped_px = 0
    no_signal = 0

    print(f"[scan] scanning {len(sessions) - warmup} sessions for signals...")

    for i, day in enumerate(sessions[warmup:], start=warmup):
        dbars = day_bars[day]

        # Skip early-close sessions (last bar before 15:55)
        if dbars.index[-1].time() < time(15, 55):
            continue

        prior_close = None
        if i > 0:
            prior_day = sessions[i - 1]
            prior_close = float(day_bars[prior_day]["close"].iloc[-1])

        sig = find_signal(
            day_date=day.date(),
            dbars=dbars,
            all_bars=bars,
            prior_close=prior_close,
            rvol_min=args.rvol_min,
            vel_k=args.k,
            vel_thresh=args.vel_thresh,
        )

        if sig is None:
            no_signal += 1
            continue

        # IV
        sigma = args.iv_override
        if sigma is None:
            sigma = realized_iv(daily_close, day)
        if sigma is None:
            skipped_iv += 1
            continue

        # Strike
        T_entry = t_years(sig["entry_ts"])
        strike = pick_put_strike(sig["spot"], T_entry, args.rate, sigma,
                                 target=args.target_delta)

        # Entry price
        entry_px = bs_put(sig["spot"], strike, T_entry, args.rate, sigma)
        if entry_px < 0.05:
            skipped_px += 1
            continue

        # Exit simulation
        res = simulate_exit(
            entry_ts=sig["entry_ts"],
            entry_px=entry_px,
            strike=strike,
            sigma=sigma,
            r=args.rate,
            dbars=dbars,
            time_stop_ts=sig["time_stop_ts"],
            spot_entry=sig["spot"],
        )

        # Vol regime
        atr10 = atr10_by_day.get(day)
        trailing_atrs = [atr10_by_day[d] for d in sessions[max(0, i - VOLREG_LOOKBACK_SESS):i]
                         if atr10_by_day.get(d) is not None]
        if len(trailing_atrs) >= 20 and atr10 is not None:
            med = statistics.median(trailing_atrs)
            vol_regime = "HIGH" if atr10 >= med else "LOW"
        else:
            vol_regime = "NA"

        trades.append({
            "date": day.date().isoformat(),
            "window": sig["window"],
            "entry_time": sig["entry_ts"].strftime("%H:%M"),
            "strike": strike,
            "iv_used": round(sigma, 4),
            "entry_price": round(entry_px, 4),
            "exit_price": res["exit_price"],
            "outcome": res["outcome"],
            "hold_min": res["hold_min"],
            "pnl_pct": res["pnl_pct"],
            "net_pnl": res["net_pnl"],
            "spy_move_pct": res["spy_move_pct"],
            "velocity_val": sig["velocity"],
            "rvol_val": sig["rvol"] if sig["rvol"] else "",
            "vol_regime": vol_regime,
        })

    print(f"[scan] done — {len(trades)} trades, {no_signal} no-signal, "
          f"{skipped_iv} skipped-IV, {skipped_px} skipped-px")

    summary = summarize(trades)
    print_summary(trades, summary)

    # Kicker
    if args.kicker:
        print("\n[kicker] running monthly kicker backtest...")
        kicker_trades = run_monthly_kicker(
            sessions=sessions,
            day_bars=day_bars,
            daily_close=daily_close,
            r=args.rate,
            sigma_override=args.iv_override,
            schwab=schwab,
        )
        k_summary = summarize_kicker(kicker_trades)
        print_kicker_summary(kicker_trades, k_summary)
        summary["kicker"] = k_summary

        if kicker_trades:
            kicker_path = args.output.with_name(args.output.stem + "_kicker.csv")
            kicker_path.parent.mkdir(parents=True, exist_ok=True)
            with open(kicker_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(kicker_trades[0].keys()))
                writer.writeheader()
                writer.writerows(kicker_trades)
            print(f"[output] kicker trades → {kicker_path}")

    # Write CSV
    if trades:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trades[0].keys()))
            writer.writeheader()
            writer.writerows(trades)
        print(f"\n[output] trades → {args.output}")

        # JSON summary alongside
        import json
        json_path = args.output.with_suffix(".json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[output] summary → {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
