"""
Market Regime Assessor — orchestrator.

Wires FredSource, fetch_cape/fetch_price_to_sales, and domain.macro.regime +
INDICATORS into a console card + JSON output.

Usage:
    python3 -m scripts.macro_regime          # full card
    python3 -m scripts.macro_regime --json-only
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from data.sources.fred_source import FredSource
from data.sources.multpl_source import fetch_cape, fetch_price_to_sales
from domain.macro import regime as R
from domain.macro.indicators import INDICATORS

log = logging.getLogger(__name__)

_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output" / "macro"

# ── Caveats (verbatim from spec) ──────────────────────────────────────────────
_CAVEATS = [
    "months-to-years backdrop; NOT a 0DTE/EOD entry signal",
    "delinquencies are quarterly/lagged ~2mo — read the trend",
    "suggested posture is a mechanical summary, not investment advice",
]


# ── Per-indicator assessment ──────────────────────────────────────────────────

def assess_indicator(spec: dict, fred, cape_series, ps_series) -> dict:
    """
    Resolve series and compute signal for one INDICATORS entry.
    Returns a dict with at minimum: key, label, family, available.
    On any error, returns available=False.
    """
    key = spec["key"]
    label = spec["label"]
    family = spec["family"]
    unavailable = {"key": key, "label": label, "family": family, "available": False}

    try:
        source = spec["source"]
        signal_kind = spec["signal_kind"]
        polarity = spec["polarity"]

        # ── Resolve series ────────────────────────────────────────────────────
        if source == "derived:buffett":
            # NCBEILQ027S: Fed Z.1 "Nonfinancial Corporate Business; Corporate
            # Equities; Liability, Level" — quarterly market-cap proxy.
            # Units: millions of USD.  GDP is billions of USD (SAAR).
            # Divide numerator by 1000 so the ratio is ~2.1 (≈210% of GDP).
            mktcap = fred.series("NCBEILQ027S")
            gdp_raw = fred.series("GDP")
            if mktcap is None or len(mktcap) == 0:
                return unavailable
            if gdp_raw is None or len(gdp_raw) == 0:
                return unavailable
            # Reindex mktcap onto GDP index with forward-fill, then divide
            gdp_reindexed = gdp_raw.reindex(mktcap.index, method="ffill")
            if gdp_reindexed.isna().all():
                return unavailable
            series = (mktcap / 1000.0) / gdp_reindexed
            # Drop NaN positions
            series = series.dropna()
            if len(series) == 0:
                return unavailable

        elif source == "multpl:cape":
            if cape_series is None:
                return unavailable
            series = cape_series

        elif source == "multpl:ps":
            if ps_series is None:
                return unavailable
            series = ps_series

        elif source.startswith("fred:"):
            sid = source[len("fred:"):]
            series = fred.series(sid)
            # GDP growth: convert to YoY pct change before trend signal
            if sid == "GDP" and signal_kind == "trend":
                series = series.pct_change(4).dropna()

        else:
            log.warning("Unknown source %s for %s", source, key)
            return unavailable

        if series is None or len(series) == 0:
            return unavailable

        # Drop trailing (or any) NaNs from every source path in one place.
        # Prevents bare NaN in latest.json and spurious RISK_ON from level_pct.
        series = series.dropna()
        if len(series) == 0:
            return unavailable

        latest_value = float(series.iloc[-1])

        # ── Compute metric and signal ─────────────────────────────────────────
        if signal_kind == "level_pct":
            metric = R.level_percentile(series)
            signal = R.indicator_signal("level_pct", metric, polarity)
        else:  # trend
            metric = R.trend_signal(series)
            signal = R.indicator_signal("trend", metric, polarity)

        return {
            "key": key,
            "label": label,
            "family": family,
            "available": True,
            "value": latest_value,
            "metric": metric,
            "signal": signal,
        }

    except Exception as exc:  # noqa: BLE001
        log.debug("assess_indicator %s failed: %s", key, exc)
        return unavailable


# ── Regime builder ────────────────────────────────────────────────────────────

def build_regime(fred=None, cape_series=None, ps_series=None) -> dict:
    """
    Assess all INDICATORS, score by family, and combine into a regime dict.

    Returns:
        valuation_score: float | None
        cycle_score: float | None
        combine: dict (valuation_band, cycle_band, headline, posture)
        indicators: list of per-indicator dicts
        unavailable_count: int
    """
    fred = fred or FredSource()

    # Fetch multpl series if not supplied
    if cape_series is None:
        try:
            cape_series = fetch_cape()
        except Exception:  # noqa: BLE001
            cape_series = None

    if ps_series is None:
        try:
            ps_series = fetch_price_to_sales()
        except Exception:  # noqa: BLE001
            ps_series = None

    # Assess every indicator
    rows = [assess_indicator(spec, fred, cape_series, ps_series) for spec in INDICATORS]

    # Split available signals by family
    val_signals = [r["signal"] for r in rows if r["available"] and r["family"] == "VALUATION"]
    cyc_signals = [r["signal"] for r in rows if r["available"] and r["family"] == "CYCLE"]

    val_score = R.family_score(val_signals)
    cyc_score = R.family_score(cyc_signals)
    combined = R.combine(val_score, cyc_score)

    unavailable_count = sum(1 for r in rows if not r["available"])

    return {
        "valuation_score": val_score,
        "cycle_score": cyc_score,
        "combine": combined,
        "indicators": rows,
        "unavailable_count": unavailable_count,
    }


# ── Rendering ─────────────────────────────────────────────────────────────────

def _fmt_signal(row: dict) -> str:
    if not row["available"]:
        return "UNAVAILABLE"
    metric = row["metric"]
    if isinstance(metric, float):
        metric_str = f"{metric:.1f}th pct"
    else:
        metric_str = str(metric)
    return f"{row['signal']:<10}  ({metric_str})"


def _render_card(result: dict) -> str:
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("  MARKET REGIME ASSESSOR")
    lines.append("=" * 60)

    # Group indicators by family
    for family in ("VALUATION", "CYCLE"):
        lines.append(f"\n── {family} ─────────────────────────────────────")
        for row in result["indicators"]:
            if row["family"] != family:
                continue
            sig_str = _fmt_signal(row)
            lines.append(f"  {row['label']:<28} {sig_str}")

        # Family band
        if family == "VALUATION":
            score = result["valuation_score"]
            bnd = R.band(score)
            score_str = f"{score:.1f}" if score is not None else "n/a"
            lines.append(f"  → Valuation band: {bnd}  (score {score_str})")
        else:
            score = result["cycle_score"]
            bnd = R.band(score)
            score_str = f"{score:.1f}" if score is not None else "n/a"
            lines.append(f"  → Cycle band:     {bnd}  (score {score_str})")

    # Headline + posture
    comb = result["combine"]
    lines.append("\n" + "─" * 60)
    lines.append(f"  Regime:  {comb['headline']}")
    lines.append(f"  Posture: {comb['posture']}")

    # Unavailable count
    if result["unavailable_count"]:
        lines.append(f"\n  [!] {result['unavailable_count']} indicator(s) unavailable — "
                     "scores computed from available data only")

    # Caveats
    lines.append("\n  CAVEATS:")
    for c in _CAVEATS:
        lines.append(f"    • {c}")

    lines.append("=" * 60)
    return "\n".join(lines)


# ── Entry points ──────────────────────────────────────────────────────────────

def run(argv=None) -> None:
    argv = argv or []
    json_only = "--json-only" in argv

    result = build_regime()

    # Write JSON output
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _OUTPUT_DIR / "latest.json"
    out_path.write_text(json.dumps(result, indent=2, default=str))

    if json_only:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(_render_card(result))
        print(f"\n  JSON written to {out_path}")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    run(sys.argv[1:])


if __name__ == "__main__":
    main()
