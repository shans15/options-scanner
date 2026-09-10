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
from data.sources.schwab_source import SchwabSource
from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
from data.fallback import fetch_with_fallback
from domain.trades.fills import normalize
from domain.trades.roundtrip import match, realize_expired
from domain.trades.attribution import summarize, slice_by
from domain.trades.discipline import evaluate
from domain.trades.counterfactual import analyze
from domain.trades.edge_map import (
    alignment as _edge_alignment,
    build_edge_map,
    rsi_bucket as _rsi_bucket,
    time_bucket as _time_bucket,
    trend_at as _trend_at,
)


# Index option roots aren't valid price-history symbols; map them to the index level.
_PRICE_TICKER = {"SPX": "$SPX", "SPXW": "$SPX", "NDX": "$NDX", "NDXP": "$NDX",
                 "RUT": "$RUT", "VIX": "$VIX"}


def _underlying_close(sources, underlying: str):
    """Return a close Series with a tz-naive DatetimeIndex, or None on failure."""
    try:
        df = fetch_with_fallback(sources, "fetch_price_history_ohlcv", underlying, 120)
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


def _session_close(schwab, ticker: str, session_date, cache: dict):
    """Return the 5-minute intraday close Series for *ticker* on *session_date*, or None.

    Results are cached by (ticker, session_date) so a symbol that appears as
    both WORST and BEST (or repeatedly in the per-trade loop) only triggers one
    network fetch per CLI run.
    """
    key = (ticker, session_date)
    if key not in cache:
        df = fetch_intraday_history_5m_with_fallback(schwab, ticker, days=90)
        if df is None or len(df) == 0:
            cache[key] = None
        else:
            idx = df.index
            # tz-aware UTC -> compare calendar date (RTH sessions fall on one UTC date)
            dates = idx.tz_convert(None).normalize() if idx.tz is not None else idx.normalize()
            col = "close" if "close" in df.columns else df.columns[-1]
            sub = df[dates == pd.Timestamp(session_date)][col]
            cache[key] = sub if len(sub) >= 2 else None
    return cache[key]


# Index roots carry no share volume; the momentum lens uses SPY volume as a proxy.
_INDEX_ROOTS = {"$SPX", "$NDX", "$RUT", "$VIX"}


def _session_ohlcv(schwab, ticker: str, session_date, cache: dict):
    """Full OHLCV 5m bars for *ticker* on *session_date* (DatetimeIndex), or None.

    Separate from _session_close (which is close-only and has other consumers).
    """
    key = ("ohlcv", ticker, session_date)
    if key not in cache:
        df = fetch_intraday_history_5m_with_fallback(schwab, ticker, days=90)
        if df is None or len(df) == 0:
            cache[key] = None
        else:
            idx = df.index
            dates = idx.tz_convert(None).normalize() if idx.tz is not None else idx.normalize()
            sub = df[dates == pd.Timestamp(session_date)]
            cache[key] = sub if len(sub) else None
    return cache[key]


def _is_real_time(ts: str) -> bool:
    """Return True if *ts* is a real intraday execution time (not a date-rounded stub).

    Schwab date-rounded stubs look like "2026-07-27T04:00:00+0000" (04:00 UTC =
    midnight ET).  Real US regular-session fills are ~13:30–20:00 UTC.  We accept
    any UTC hour in [13, 20] as a real execution time.
    """
    try:
        hh = int(ts[11:13])
        return 13 <= hh <= 20
    except (ValueError, IndexError):
        return False


def _resolve_path(rt, sources, schwab, intraday_cache: dict):
    """Return (underlying_close_Series, entry_relative) for *rt*, or (None, False).

    0DTE trades:
      - Fetch the full-session 5m close Series.
      - If both entry_time / exit_time look like real intraday fills, slice the
        Series to the actual hold window (entry → exit).  If the slice has < 2
        bars, fall back to the full session and mark entry_relative=False.
      - When entry_time is date-rounded, return the full session with
        entry_relative=False so callers can flag the verdict as approximate.
    Multiday trades: daily OHLCV slice; always entry_relative=False.
    """
    price_ticker = _PRICE_TICKER.get(rt.underlying, rt.underlying)
    if rt.hold_days == 0:
        session = _session_close(schwab, price_ticker, rt.exit_date, intraday_cache)
        if session is None:
            return None, False

        if _is_real_time(rt.entry_time):
            entry_ts = pd.Timestamp(rt.entry_time)
            sliced = session[session.index >= entry_ts]
            if _is_real_time(rt.exit_time):
                exit_ts = pd.Timestamp(rt.exit_time)
                sliced = sliced[sliced.index <= exit_ts]
            if len(sliced) >= 2:
                return sliced, True
            # Slice too short — fall back to full session
        return session, False

    closes = _underlying_close(sources, price_ticker)
    if closes is None:
        return None, False
    life = _slice_life(closes, rt.entry_date, rt.exit_date, rt.hold_days)
    return (life if len(life) >= 2 else None), False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument("--edge-map", action="store_true", default=False,
                    help="Show edge-map: win/loss rate by entry context (trend/time/RSI)")
    ap.add_argument("--score", action="store_true", default=False,
                    help="Score each trade on sentiment/advisability/process/outcome; "
                         "emit output/trades/scored_90d.json + report_90d.md")
    args = ap.parse_args()

    acc = SchwabAccounts()
    end = datetime.now(timezone.utc)
    # Fetch a buffer beyond the analysis window so multiday round-trips whose
    # entry precedes the window still match against their closing fill.
    fetch_days = max(args.days, 30) + 14
    txns = acc.transactions(end - timedelta(days=fetch_days), end)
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
    schwab = SchwabSource()
    intraday_cache: dict = {}

    # Daily SPX/VIX closes for market-backdrop sentiment (fetched once, reused).
    spx_daily = _underlying_close(sources, "$SPX") if args.score else None
    vix_daily = _underlying_close(sources, "$VIX") if args.score else None

    # ── helpers ─────────────────────────────────────────────────────────────
    def _structure_short(structure: str) -> str:
        """Return 'C', 'P', or 'EQ' from an rt.structure string."""
        s = (structure or "").upper()
        if "CALL" in s:
            return "C"
        if "PUT" in s:
            return "P"
        return "EQ"

    def _entry_marker(entry_relative: bool, hold_days: int) -> str:
        if hold_days != 0:
            return " [daily]"
        if not entry_relative:
            return " [entry time unknown — session view]"
        return ""

    # ── WORST / BEST detail blocks ──────────────────────────────────────────
    cf_out = []
    for tag, rt in [("WORST", window[0] if window else None),
                    ("BEST", window[-1] if window else None)]:
        if rt is None:
            continue
        path, entry_relative = _resolve_path(rt, sources, schwab, intraday_cache)
        if path is None:
            print(f"\n{tag}: {rt.symbol} — path unavailable for counterfactual")
            cf_out.append({"tag": tag, "symbol": rt.symbol,
                           "realized_pnl": rt.realized_pnl, "available": False,
                           "entry_relative": False, "note": "path unavailable"})
            continue
        cf = analyze(rt, is_long_call=rt.structure.endswith("CALL"), underlying_path=path)
        bar_res = "5m intraday" if rt.hold_days == 0 else "daily"
        marker = _entry_marker(entry_relative, rt.hold_days)
        print(f"\n{tag}: {rt.symbol}  realized ${rt.realized_pnl:.0f}  [{bar_res}]{marker}")
        print(f"  direction {'RIGHT' if cf.direction_correct else 'WRONG'} "
              f"| underlying moved {cf.underlying_move_pct}% (MFE {cf.mfe_pct}% / MAE {cf.mae_pct}%)")
        print(f"  {cf.better_exit_note}")
        print(f"  {cf.structure_note}")
        cf_out.append({"tag": tag, "available": True, "entry_relative": entry_relative,
                       **asdict(cf)})

    # ── PER-TRADE COUNTERFACTUAL ─────────────────────────────────────────────
    print("\nPER-TRADE COUNTERFACTUAL (0DTE = intraday 5m from entry; multiday = daily)")
    per_trade_out = []
    for rt in window:
        sym = rt.symbol
        pnl = rt.realized_pnl
        path, entry_relative = _resolve_path(rt, sources, schwab, intraday_cache)
        if path is None:
            print(f"  {sym:<28}  pnl=${pnl:>7.0f}  path unavailable")
            per_trade_out.append({"symbol": sym, "pnl": pnl, "available": False,
                                   "entry_relative": False})
            continue
        cf = analyze(rt, is_long_call=rt.structure.endswith("CALL"), underlying_path=path)
        dir_label = "RIGHT" if cf.direction_correct else "WRONG"
        struct_s = _structure_short(rt.structure)
        marker = _entry_marker(entry_relative, rt.hold_days)
        print(f"  {sym:<28}  {struct_s}  pnl=${pnl:>7.0f}"
              f"  dir={dir_label}  move {cf.underlying_move_pct:+.2f}%"
              f"  (MFE {cf.mfe_pct:+.2f}% / MAE {cf.mae_pct:+.2f}%){marker}")
        per_trade_out.append({"symbol": sym, "pnl": pnl, "available": True,
                               "entry_relative": entry_relative,
                               "direction_correct": cf.direction_correct,
                               "underlying_move_pct": cf.underlying_move_pct,
                               "mfe_pct": cf.mfe_pct, "mae_pct": cf.mae_pct})

    # ── EDGE MAP ─────────────────────────────────────────────────────────────
    # Computed when --edge-map (to print) OR --score (advisability's edge-rubric
    # consumes edge_map_out). Printing is gated on --edge-map only.
    edge_map_out: dict = {}
    if args.edge_map or args.score:
        if args.edge_map:
            print("\nEDGE MAP — entry context vs outcome")
        annotated_trades = []
        for rt in window:
            price_ticker = _PRICE_TICKER.get(rt.underlying, rt.underlying)
            series = _session_close(schwab, price_ticker, rt.exit_date, intraday_cache)
            if series is not None:
                trend = _trend_at(rt.entry_time, series)
                rsib = _rsi_bucket(rt.entry_time, series)
            else:
                trend = "UNKNOWN"
                rsib = "UNKNOWN"
            ann = {
                "pnl": rt.realized_pnl,
                "structure": rt.structure,
                "alignment": _edge_alignment(rt.structure, trend),
                "time_bucket": _time_bucket(rt.entry_time),
                "rsi_bucket": rsib,
            }
            annotated_trades.append(ann)

        for dim_key, dim_label in [
            ("alignment",           "BY TREND ALIGNMENT"),
            ("structure_alignment", "BY STRUCTURE x ALIGNMENT"),
            ("time_bucket",         "BY TIME OF DAY"),
            ("rsi_bucket",          "BY RSI BUCKET"),
        ]:
            em = build_edge_map(annotated_trades, dim_key)
            edge_map_out[dim_key] = em
            if not args.edge_map:
                continue
            print(f"\n  {dim_label}")
            unknown_count = em.get("UNKNOWN", {}).get("n", 0)
            for bucket, stats in sorted(em.items()):
                wr_pct = stats["win_rate"] * 100
                print(f"    {bucket:<20} n={stats['n']:<4} "
                      f"W/L={stats['wins']}/{stats['losses']}  "
                      f"win%={wr_pct:5.1f}  "
                      f"net=${stats['net_pnl']:>9.2f}  "
                      f"avg=${stats['avg_pnl']:>8.2f}")
            if unknown_count:
                print(f"    ({unknown_count} trade(s) fell in UNKNOWN — "
                      f"date-rounded timestamps or multiday holds)")

    # ── SCORING ──────────────────────────────────────────────────────────────
    scored: list = []
    if args.score:
        from domain.trades.sentiment import market_backdrop, daily_posture
        from domain.trades.advisability import edge_rubric, mr_lite, blend
        from domain.trades.scoring import (
            letter, exit_discipline, process_grade, outcome_grade,
        )
        from domain.mr.vwap import vwap_factor
        from domain.mr.rsi import rsi_factor
        from domain.trades.momentum import momentum_read

        _empty_bars = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        disc = {str(f.day): f for f in evaluate(window)}
        for rt in window:
            price_ticker = _PRICE_TICKER.get(rt.underlying, rt.underlying)
            path, entry_relative = _resolve_path(rt, sources, schwab, intraday_cache)
            is_long_call = rt.structure.endswith("CALL") or rt.structure == "EQUITY"

            # ── sentiment ──
            if spx_daily is not None and vix_daily is not None:
                backdrop = market_backdrop(spx_daily, vix_daily, rt.entry_date)
            else:
                backdrop = {"regime": "UNKNOWN", "vix_level": "UNKNOWN"}
            session = _session_close(schwab, price_ticker, rt.exit_date, intraday_cache)
            # Intraday context (trend/RSI/MR) needs only bars UP TO entry, so gate on
            # whether the entry timestamp is real — not on hold-window length.
            has_intraday_entry = _is_real_time(rt.entry_time) and session is not None
            if has_intraday_entry:
                trend = _trend_at(rt.entry_time, session)
                rsib = _rsi_bucket(rt.entry_time, session)
                resolution = "intraday"
            else:
                und = _underlying_close(sources, price_ticker)
                dp = (daily_posture(und, rt.entry_date) if und is not None
                      else {"trend": "UNKNOWN", "rsi_bucket": "UNKNOWN"})
                trend, rsib, resolution = dp["trend"], dp["rsi_bucket"], "daily"

            # ── advisability ──
            annotation = {"alignment": _edge_alignment(rt.structure, trend),
                          "rsi_bucket": rsib, "time_bucket": _time_bucket(rt.entry_time)}
            E = edge_rubric(annotation, edge_map_out) if edge_map_out else None
            M = None
            if has_intraday_entry:
                entry_ts = pd.Timestamp(rt.entry_time)
                upto = session[session.index <= entry_ts]
                if len(upto):
                    bars = pd.DataFrame({"open": upto, "high": upto, "low": upto,
                                         "close": upto, "volume": 0.0})
                    vf = vwap_factor(bars, float(upto.iloc[-1]), window=30)
                    rf = rsi_factor(bars)
                else:
                    vf = vwap_factor(_empty_bars, 0.0)
                    rf = rsi_factor(_empty_bars)
                vwap_ok = vf.direction != "NONE"
                M = mr_lite(vf, rf, rt.structure, vwap_ok)["score"]
            advis = blend(E, M)

            # ── momentum lens (intraday only; SPY volume proxy for index) ──
            momentum = None
            if has_intraday_entry:
                ohlcv = _session_ohlcv(schwab, price_ticker, rt.exit_date, intraday_cache)
                if ohlcv is not None:
                    upto_o = ohlcv[ohlcv.index <= pd.Timestamp(rt.entry_time)]
                    if len(upto_o) >= 21:
                        vol_source = "native"
                        m_bars = upto_o
                        if price_ticker in _INDEX_ROOTS or float(upto_o["volume"].sum()) <= 0.0:
                            spy = _session_ohlcv(schwab, "SPY", rt.exit_date, intraday_cache)
                            if spy is not None:
                                aligned = spy.reindex(upto_o.index, method="nearest")["volume"]
                                m_bars = upto_o.copy()
                                m_bars["volume"] = aligned.values
                                vol_source = "SPY_proxy"
                            else:
                                vol_source = "none"
                        mr = momentum_read(m_bars, float(upto_o["close"].iloc[-1]),
                                           rt.structure, volume_source=vol_source)
                        if mr is not None:
                            momentum = {"label": mr.label, "score": mr.score,
                                        "direction": mr.direction, "location": mr.location,
                                        "volume_state": mr.volume_state,
                                        "volume_source": mr.volume_source,
                                        "with_trade": mr.with_trade,
                                        "atr_dist": mr.atr_dist, "vwap_z": mr.vwap_z}

            # ── grades ──
            if path is not None:
                cf = analyze(rt, is_long_call=is_long_call, underlying_path=path)
                disc_score = exit_discipline(cf, is_long_call)
                capture = disc_score
            else:
                disc_score, capture = 50.0, 50.0
            day_flag = disc.get(str(rt.exit_date))
            revenge = bool(day_flag and day_flag.traded_after_loss)
            proc = process_grade(advis, disc_score, revenge, rt.added_to_loser)
            mult = 100.0 if rt.structure != "EQUITY" else 1.0
            premium = abs(rt.entry_price * rt.qty * mult)
            out = outcome_grade(rt.realized_pnl, premium, capture)

            scored.append({
                "symbol": rt.symbol, "pnl": rt.realized_pnl,
                "sentiment": {"regime": backdrop["regime"],
                              "vix_level": backdrop["vix_level"],
                              "instrument_trend": trend, "instrument_rsi": rsib,
                              "resolution": resolution},
                "advisability": None if advis is None else round(advis, 1),
                "process": {"score": None if proc is None else round(proc, 1),
                            "letter": "n/a" if proc is None else letter(proc)},
                "outcome": {"score": out, "letter": letter(out)},
                "flags": {"revenge": revenge, "added_to_loser": rt.added_to_loser},
                "momentum": momentum,
            })

    if args.json:
        outp = Path(args.json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps({
            "summary": asdict(s),
            "by_ticker": {k: asdict(v) for k, v in slice_by(window, "underlying").items()},
            "discipline": [asdict(f) for f in evaluate(window)],
            "counterfactuals": cf_out,
            "per_trade": per_trade_out,
            "open_positions": [asdict(o) for o in opens],
            "edge_map": edge_map_out,
        }, indent=2, default=str))
        print(f"\nsaved -> {outp}")

    if args.score:
        from domain.trades.report import render_report

        # ── momentum label vs outcome + filtered account model ──
        def _mom_agg(items):
            n = len(items)
            if not n:
                return None
            w = sum(1 for t in items if t["pnl"] > 0)
            return {"n": n, "win": round(w / n, 3), "net": round(sum(t["pnl"] for t in items), 2)}

        mom = [t for t in scored if t.get("momentum")]
        by_label: dict = {}
        for t in mom:
            by_label.setdefault(t["momentum"]["label"], []).append(t)
        mom_summary = {lbl: _mom_agg(v) for lbl, v in by_label.items()}
        keep = [t for t in mom if t["momentum"]["label"] in ("GO_WITH_TREND", "OK_PULLBACK")]
        print("\nMOMENTUM LABEL vs OUTCOME")
        for lbl, a in sorted(mom_summary.items()):
            print(f"  {lbl:<16} n={a['n']:<4} win={a['win']*100:4.0f}%  net=${a['net']:>8.0f}")
        k = _mom_agg(keep)
        if k:
            print(f"\n  FILTER (GO_WITH_TREND/OK_PULLBACK only): "
                  f"n={k['n']} win={k['win']*100:.0f}% net=${k['net']:.0f}")

        sjson = Path("output/trades/scored_90d.json")
        sjson.parent.mkdir(parents=True, exist_ok=True)
        sjson.write_text(json.dumps({"summary": asdict(s), "scored": scored,
                                     "momentum_summary": mom_summary}, indent=2, default=str))
        Path("output/trades/report_90d.md").write_text(
            render_report(asdict(s), scored, n_deep=15))
        print(f"\nscored -> {sjson} ({len(scored)} trades)")
        print("report -> output/trades/report_90d.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
