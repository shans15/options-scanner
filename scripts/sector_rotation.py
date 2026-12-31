"""Sector Rotation Card — swing-horizon (days-to-weeks) orchestrator.

Wires the five domain.sector.* modules + GEX/earnings/data-source infrastructure
into a console card and JSON output.

Usage:
    python3 -m scripts.sector_rotation
    python3 -m scripts.sector_rotation --json-only
    python3 -m scripts.sector_rotation --sector XLK --full
    python3 -m scripts.sector_rotation --n-long 3 --n-short 3 --swing-capital 500 --max-risk 100

NOTE: This is a SWING-HORIZON signal (days-to-weeks). It is NOT a 0DTE/EOD entry signal.
NOT INVESTMENT ADVICE.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import types
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

import pandas as pd

from domain.sector.constituents import SECTORS, BENCHMARK
from domain.sector.metrics import pct_changes, volume_change, relative_strength
from domain.sector.rrg import rs_ratio, rs_momentum, quadrant, rotation_score
from domain.sector.rank import rank_sectors, pick_long_sectors, pick_short_sectors, correlation_flag
from domain.sector.filters import approx_atm_option_cost, is_affordable, cap_candidates
from domain.gex.compute import build_context
from pipeline.earnings import has_earnings_within
from data.sources.factory import default_sources
from data.fallback import fetch_with_fallback, DataFetchError

log = logging.getLogger(__name__)

_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output" / "sector"

_SWING_CAVEAT = (
    "SWING-HORIZON SIGNAL: days-to-weeks rotation view. "
    "NOT a 0DTE/EOD intraday entry signal."
)
_ADVICE_DISCLAIMER = (
    "NOT INVESTMENT ADVICE. For informational and educational purposes only. "
    "Options involve substantial risk and are not suitable for all investors."
)


# ---------------------------------------------------------------------------
# History helpers
# ---------------------------------------------------------------------------

def _ohlcv(sources, ticker: str, lookback_days: int) -> pd.DataFrame:
    """Fetch price+volume history; normalize column names to lowercase."""
    df = fetch_with_fallback(sources, "fetch_price_history_ohlcv", ticker, lookback_days)
    if isinstance(df, pd.DataFrame):
        df.columns = [c.lower() for c in df.columns]
        return df
    return pd.DataFrame(columns=["close", "volume"])


def _default_history_fn():
    sources = default_sources()

    def fn(ticker: str, lookback_days: int) -> pd.DataFrame:
        try:
            return _ohlcv(sources, ticker, lookback_days)
        except Exception as exc:
            log.debug("history fetch failed for %s: %s", ticker, exc)
            return pd.DataFrame(columns=["close", "volume"])

    return fn


# ---------------------------------------------------------------------------
# GEX helpers
# ---------------------------------------------------------------------------

def _gex_tag(gex_fn, ticker: str) -> dict | None:
    """Call gex_fn(ticker) -> GexContext (or SimpleNamespace wrapper) or None; distil into a small dict.

    When the gex_fn is the default chain-based one it returns a SimpleNamespace
    that wraps GexContext fields and adds ``atm_iv`` / ``atm_dte`` extracted from
    the raw chain.  Custom / injected gex_fns may return a plain GexContext; both
    are handled.
    """
    try:
        ctx = gex_fn(ticker)
    except Exception as exc:
        log.debug("gex_fn failed for %s: %s", ticker, exc)
        return None
    if ctx is None:
        return None
    try:
        regime = "trend" if ctx.total_gex_dollars < 0 else "pin"
        flip = ctx.gamma_flip_level
        nearest_supply = ctx.supply_zones[0].strike if ctx.supply_zones else None
        nearest_demand = ctx.demand_zones[0].strike if ctx.demand_zones else None
        tag = {
            "regime": regime,
            "total_gex_dollars": ctx.total_gex_dollars,
            "gamma_flip_level": flip,
            "nearest_supply": nearest_supply,
            "nearest_demand": nearest_demand,
            "spot": ctx.spot,
        }
        # Carry atm_iv / atm_dte if the gex_fn attached them (chain-based path).
        atm_iv = getattr(ctx, "atm_iv", None)
        atm_dte = getattr(ctx, "atm_dte", None)
        if atm_iv is not None:
            tag["atm_iv"] = atm_iv
        if atm_dte is not None:
            tag["atm_dte"] = atm_dte
        return tag
    except Exception as exc:
        log.debug("gex_tag parse failed for %s: %s", ticker, exc)
        return None


def _pick_atm_iv(chain, spot: float):
    """Return (atm_iv, dte) for the near-ATM contract in the chain.

    Preference: a contract with DTE roughly in the 20-40 range (not 0DTE);
    fallback: the nearest-ATM contract regardless of DTE.
    Contracts with IV None / <=0, or missing strike, are skipped.
    Uses getattr() so a contract missing any attribute is safely skipped
    rather than raising AttributeError.

    Returns (None, None) when no valid contract is found.
    """
    valid = []
    for c in chain:
        iv = getattr(c, "implied_volatility", None)
        strike = getattr(c, "strike", None)
        if iv is None or iv <= 0 or strike is None:
            continue
        valid.append(c)

    if not valid:
        return None, None

    # Prefer contracts in the 20-40 DTE window; treat missing dte as out-of-window.
    preferred = [c for c in valid if 20 <= (getattr(c, "dte", None) or -1) <= 40]
    pool = preferred if preferred else valid

    best = min(pool, key=lambda c: abs(getattr(c, "strike", 0) - spot))
    return getattr(best, "implied_volatility", None), getattr(best, "dte", None)


def _default_gex_fn(sources):
    """Return a callable that fetches chain+spot and builds GexContext.

    The returned callable yields a ``types.SimpleNamespace`` that exposes all
    ``GexContext`` fields **plus** ``atm_iv`` and ``atm_dte`` derived from the
    near-ATM contract in the raw chain.  ``_gex_tag`` reads those extra fields
    so that the affordability filter receives a real IV instead of None.
    """

    def fn(ticker: str):
        try:
            chain = fetch_with_fallback(sources, "fetch_option_chain", ticker)
        except (DataFetchError, Exception) as exc:
            log.debug("chain fetch failed for %s: %s", ticker, exc)
            return None

        try:
            spot = fetch_with_fallback(sources, "fetch_spot", ticker)
        except (DataFetchError, Exception):
            if chain:
                spot = chain[0].spot_price
            else:
                return None

        if not chain:
            return None

        # Extract ATM IV before building GexContext (chain is available here).
        atm_iv, atm_dte = _pick_atm_iv(chain, spot)

        try:
            ctx = build_context(ticker=ticker, chain=chain, spot=spot, max_dte=35)
        except Exception as exc:
            log.debug("build_context failed for %s: %s", ticker, exc)
            return None

        # Wrap GexContext in a SimpleNamespace so we can attach atm_iv/atm_dte
        # without mutating the frozen dataclass.
        wrapper = types.SimpleNamespace(
            ticker=ctx.ticker,
            spot=ctx.spot,
            total_gex_dollars=ctx.total_gex_dollars,
            gamma_flip_level=ctx.gamma_flip_level,
            supply_zones=ctx.supply_zones,
            demand_zones=ctx.demand_zones,
            chain_size=ctx.chain_size,
            atm_iv=atm_iv,
            atm_dte=atm_dte,
        )
        return wrapper

    return fn


# ---------------------------------------------------------------------------
# Build sector panel
# ---------------------------------------------------------------------------

def build_sector_panel(history_fn) -> list[dict]:
    """Compute one row per sector with RRG metrics.

    Returns a list of 11 dicts (one per SECTOR), each with:
        key, label, available, pct_changes, volume_change,
        rs_ratio, rs_momentum, quadrant, rotation_score.
    """
    try:
        spy_df = history_fn(BENCHMARK, 400)
        spy_close = spy_df["close"] if not spy_df.empty else None
    except Exception:
        spy_close = None

    rows = []
    for sector in SECTORS:
        key = sector["key"]
        label = sector["label"]
        try:
            df = history_fn(key, 400)
            if df is None or df.empty or "close" not in df.columns:
                raise ValueError("empty or missing close column")

            sec_close = df["close"]
            sec_vol = df.get("volume") if "volume" in df.columns else None

            pct_ch = pct_changes(sec_close)
            vol_ch = volume_change(sec_vol) if sec_vol is not None else None

            rr = rs_ratio(sec_close, spy_close) if spy_close is not None else None
            rm = rs_momentum(sec_close, spy_close) if spy_close is not None else None
            quad = quadrant(rr, rm)
            rscore = rotation_score(rr, rm)

            rows.append({
                "key": key,
                "label": label,
                "available": True,
                "pct_changes": pct_ch,
                "volume_change": vol_ch,
                "rs_ratio": rr,
                "rs_momentum": rm,
                "quadrant": quad,
                "rotation_score": rscore,
            })
        except Exception as exc:
            log.debug("sector panel failed for %s: %s", key, exc)
            rows.append({
                "key": key,
                "label": label,
                "available": False,
                "pct_changes": {},
                "volume_change": None,
                "rs_ratio": None,
                "rs_momentum": None,
                "quadrant": "UNKNOWN",
                "rotation_score": None,
            })
    return rows


# ---------------------------------------------------------------------------
# Drill candidates
# ---------------------------------------------------------------------------

def _drill_candidates(
    sector: dict,
    history_fn,
    gex_fn,
    earnings_fn,
    spy_close,
    max_risk: float,
    n: int,
    side: str,  # "long" or "short"
) -> list[dict]:
    """For a picked sector, rank constituent stocks and filter to candidates."""
    tickers = sector.get("tickers", [])
    # find the full sector definition to get tickers
    sec_def = next((s for s in SECTORS if s["key"] == sector["key"]), None)
    if sec_def:
        tickers = sec_def["tickers"]

    stock_rows = []
    for t in tickers:
        try:
            df = history_fn(t, 400)
            if df is None or df.empty or "close" not in df.columns:
                continue
            sc = df["close"]
            sv = df.get("volume") if "volume" in df.columns else None
            pct_ch = pct_changes(sc)
            vol_ch = volume_change(sv) if sv is not None else None
            rs_1m = relative_strength(sc, spy_close, 21) if spy_close is not None else None
            one_m = pct_ch.get("1M")
            stock_rows.append({
                "ticker": t,
                "pct_changes": pct_ch,
                "volume_change": vol_ch,
                "rs_1m": rs_1m,
                "sort_key": one_m,
            })
        except Exception as exc:
            log.debug("drill failed for %s: %s", t, exc)

    # rank: for long side desc (best performers), for short side asc (worst performers)
    reverse = (side == "long")
    stock_rows.sort(
        key=lambda r: (r["sort_key"] is None, -(r["sort_key"] or 0.0) if reverse else (r["sort_key"] or 0.0)),
    )

    # take top candidates (before GEX filter, up to 2*n)
    candidates_raw = stock_rows[:max(n * 2, 6)]

    candidates = []
    for row in candidates_raw:
        t = row["ticker"]

        # earnings flag
        try:
            has_earn = earnings_fn(t, 30)
        except Exception:
            has_earn = False

        # GEX tag + affordability
        gtag = _gex_tag(gex_fn, t)

        spot = gtag["spot"] if gtag is not None else None
        atm_iv = gtag.get("atm_iv") if gtag is not None else None
        atm_dte = gtag.get("atm_dte", 25) if gtag is not None else 25

        # When GEX not available: candidate is excluded (cannot price it)
        if gtag is None:
            # mark as N/A — excluded per controller ruling
            continue

        cost = approx_atm_option_cost(spot, atm_iv, dte=atm_dte)
        affordable = is_affordable(cost, max_risk)
        if not affordable:
            continue

        if has_earn:
            row["earnings_flag"] = True
            continue  # skip names with near-term earnings

        candidates.append({
            "ticker": t,
            "sector": sector["key"],
            "pct_changes": row["pct_changes"],
            "volume_change": row["volume_change"],
            "rs_1m": row["rs_1m"],
            "gex": gtag,
            "earnings_within_30d": has_earn,
            "approx_option_cost": cost,
        })

    return cap_candidates(candidates, n)


# ---------------------------------------------------------------------------
# build_rotation
# ---------------------------------------------------------------------------

def build_rotation(
    history_fn=None,
    gex_fn=None,
    earnings_fn=None,
    swing_capital: float = 400.0,
    max_risk: float = 80.0,
    n_long: int = 2,
    n_short: int = 2,
) -> dict:
    """Build the sector rotation signal.

    Returns a dict with:
        sectors, ranked, longs, shorts, correlation_flag, params.
    """
    # Construct default_sources() at most once even when both defaults are needed.
    if history_fn is None or gex_fn is None:
        _sources = default_sources()
    else:
        _sources = None

    if history_fn is None:
        sources = _sources

        def history_fn(ticker: str, lookback_days: int) -> pd.DataFrame:
            try:
                return _ohlcv(sources, ticker, lookback_days)
            except Exception as exc:
                log.debug("history fetch failed for %s: %s", ticker, exc)
                return pd.DataFrame(columns=["close", "volume"])

    if gex_fn is None:
        gex_fn = _default_gex_fn(_sources)

    earnings_fn = earnings_fn or has_earnings_within

    panel = build_sector_panel(history_fn)
    ranked = rank_sectors(panel)
    long_secs = pick_long_sectors(ranked, n_long)
    short_secs = pick_short_sectors(ranked, n_short)

    # SPY closes for relative strength
    try:
        spy_df = history_fn(BENCHMARK, 400)
        spy_close = spy_df["close"] if not spy_df.empty else None
    except Exception:
        spy_close = None

    longs = []
    for sec in long_secs:
        candidates = _drill_candidates(
            sector=sec,
            history_fn=history_fn,
            gex_fn=gex_fn,
            earnings_fn=earnings_fn,
            spy_close=spy_close,
            max_risk=max_risk,
            n=n_long,
            side="long",
        )
        longs.extend(candidates)

    shorts = []
    for sec in short_secs:
        candidates = _drill_candidates(
            sector=sec,
            history_fn=history_fn,
            gex_fn=gex_fn,
            earnings_fn=earnings_fn,
            spy_close=spy_close,
            max_risk=max_risk,
            n=n_short,
            side="short",
        )
        shorts.extend(candidates)

    corr = correlation_flag([s["key"] for s in long_secs])

    return {
        "sectors": panel,
        "ranked": [r["key"] for r in ranked],
        "long_sectors": [s["key"] for s in long_secs],
        "short_sectors": [s["key"] for s in short_secs],
        "longs": longs,
        "shorts": shorts,
        "correlation_flag": corr,
        "params": {
            "swing_capital": swing_capital,
            "max_risk": max_risk,
            "n_long": n_long,
            "n_short": n_short,
        },
    }


# ---------------------------------------------------------------------------
# Card rendering
# ---------------------------------------------------------------------------

def _fmt_pct(v) -> str:
    if v is None:
        return "  N/A  "
    return f"{v:+6.1f}%"


def _fmt_float(v, decimals=2) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{decimals}f}"


def _render_sector_table(panel: list[dict], ranked: list[str]) -> None:
    rank_map = {key: i + 1 for i, key in enumerate(ranked)}
    header = (
        f"{'#':>2}  {'ETF':<5}  {'Quadrant':<10}  "
        f"{'1D':>7}  {'1W':>7}  {'1M':>7}  {'3M':>7}  "
        f"{'RS-Ratio':>9}  {'RS-Mom':>7}  {'Vol%':>7}"
    )
    print(header)
    print("-" * len(header))
    sorted_panel = sorted(panel, key=lambda r: rank_map.get(r["key"], 99))
    for row in sorted_panel:
        rk = rank_map.get(row["key"], "-")
        pc = row.get("pct_changes") or {}
        print(
            f"{rk:>2}  {row['key']:<5}  {row['quadrant']:<10}  "
            f"{_fmt_pct(pc.get('1D')):>7}  {_fmt_pct(pc.get('1W')):>7}  "
            f"{_fmt_pct(pc.get('1M')):>7}  {_fmt_pct(pc.get('3M')):>7}  "
            f"{_fmt_float(row.get('rs_ratio')):>9}  "
            f"{_fmt_float(row.get('rs_momentum')):>7}  "
            # volume_change returns a ratio (e.g. 0.05 = +5%); multiply by 100 for percent display.
            f"{_fmt_pct(row.get('volume_change') * 100 if row.get('volume_change') is not None else None):>7}"
        )


def _gex_label(gex: dict | None) -> str:
    if gex is None:
        return ""
    regime = gex.get("regime", "?")
    sign = "+" if regime == "pin" else "-"
    flip = gex.get("gamma_flip_level")
    flip_str = f"  flip=${flip:,.2f}" if flip else ""
    return f"  [{sign}gamma={regime}{flip_str}]"


def _render_candidate_block(candidates: list[dict], side: str) -> None:
    label = "LONG candidates" if side == "long" else "SHORT candidates"
    print(f"\n  {label}:")
    if not candidates:
        print("    (none — all filtered by GEX/affordability/earnings)")
        return
    for c in candidates:
        t = c["ticker"]
        pc = c.get("pct_changes") or {}
        gex_lbl = _gex_label(c.get("gex"))
        cost = c.get("approx_option_cost")
        cost_str = f"~${cost:.0f}/contract" if cost else ""
        gex = c.get("gex") or {}
        sup = gex.get("nearest_supply")
        dem = gex.get("nearest_demand")
        spot = gex.get("spot")
        levels_parts = []
        if spot:
            levels_parts.append(f"spot=${spot:,.2f}")
        if dem:
            levels_parts.append(f"support=${dem:,.2f}")
        if sup:
            levels_parts.append(f"resistance=${sup:,.2f}")
        levels_str = "  |  " + "  ".join(levels_parts) if levels_parts else ""
        print(
            f"    {t:<6}  1M={_fmt_pct(pc.get('1M'))}  "
            f"RS={_fmt_float(c.get('rs_1m'))}{gex_lbl}  {cost_str}{levels_str}"
        )


def _render_card(result: dict, full: bool = False, sector_filter: str | None = None) -> None:
    print()
    print("=" * 72)
    print("  SECTOR ROTATION  —  swing-horizon (days-to-weeks)")
    print("=" * 72)

    panel = result["sectors"]
    ranked = result["ranked"]

    if sector_filter:
        panel_show = [r for r in panel if r["key"] == sector_filter.upper()]
    else:
        panel_show = panel

    _render_sector_table(panel_show, ranked)

    long_keys = result.get("long_sectors", [])
    short_keys = result.get("short_sectors", [])

    print(f"\n  Top LONG sectors : {', '.join(long_keys) if long_keys else '(none)'}")
    print(f"  Top SHORT sectors: {', '.join(short_keys) if short_keys else '(none)'}")

    _render_candidate_block(result["longs"], "long")
    _render_candidate_block(result["shorts"], "short")

    corr = result.get("correlation_flag")
    if corr:
        print(f"\n  [CORRELATION WARNING] {corr}")

    print()
    print(f"  NOTE: {_SWING_CAVEAT}")
    print(f"  DISCLAIMER: {_ADVICE_DISCLAIMER}")
    print("=" * 72)
    print()


# ---------------------------------------------------------------------------
# run / main
# ---------------------------------------------------------------------------

def run(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(
        description="Sector Rotation card — swing-horizon (days-to-weeks)."
    )
    parser.add_argument("--swing-capital", type=float, default=400.0,
                        help="Total swing capital (default 400)")
    parser.add_argument("--max-risk", type=float, default=80.0,
                        help="Max risk per trade in dollars (default 80)")
    parser.add_argument("--n-long", type=int, default=2,
                        help="Number of long sectors to pick (default 2)")
    parser.add_argument("--n-short", type=int, default=2,
                        help="Number of short sectors to pick (default 2)")
    parser.add_argument("--full", action="store_true",
                        help="Show full sector table (default: all 11)")
    parser.add_argument("--sector", type=str, default=None,
                        help="Filter card to a single sector ETF (e.g. XLK)")
    parser.add_argument("--json-only", action="store_true",
                        help="Print JSON output only, no card")
    args = parser.parse_args(argv)

    result = build_rotation(
        swing_capital=args.swing_capital,
        max_risk=args.max_risk,
        n_long=args.n_long,
        n_short=args.n_short,
    )

    # Write JSON
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _OUTPUT_DIR / "latest.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    if args.json_only:
        print(json.dumps(result, indent=2, default=str))
    else:
        _render_card(result, full=args.full, sector_filter=args.sector)
        print(f"  [JSON written to {out_path}]")

    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING)
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
