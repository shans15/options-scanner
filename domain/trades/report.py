"""Render a markdown trade-scoring report: portfolio summary, full scored list,
per-trade one-liners, and deep-dive write-ups for the most notable trades."""
from __future__ import annotations

from typing import Dict, List, Optional


def _fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.0f}"


def _narrative(t: Dict) -> str:
    s = t["sentiment"]
    proc = t["process"]["score"]
    return (f"{t['symbol']}: P&L ${t['pnl']:.0f} | regime {s['regime']} "
            f"(VIX {s['vix_level']}), {s['instrument_trend']}/{s['instrument_rsi']} "
            f"[{s['resolution']}] | advisability {_fmt(t['advisability'])} | "
            f"process {_fmt(proc)}{t['process']['letter']} | "
            f"outcome {_fmt(t['outcome']['score'])}{t['outcome']['letter']}")


def _deep(t: Dict) -> str:
    s, f = t["sentiment"], t["flags"]
    flags = [k for k, v in f.items() if v]
    return (f"### {t['symbol']}  (P&L ${t['pnl']:.0f})\n"
            f"- Sentiment: market **{s['regime']}** (VIX {s['vix_level']}); "
            f"instrument {s['instrument_trend']} / RSI {s['instrument_rsi']} "
            f"({s['resolution']} resolution)\n"
            f"- Advisability (model): **{_fmt(t['advisability'])}/100**\n"
            f"- Process grade (no P&L): **{_fmt(t['process']['score'])} "
            f"({t['process']['letter']})**\n"
            f"- Outcome grade (P&L): **{_fmt(t['outcome']['score'])} "
            f"({t['outcome']['letter']})**\n"
            + (f"- Discipline flags: {', '.join(flags)}\n" if flags else ""))


def render_report(summary: Dict, scored: List[Dict], n_deep: int = 12) -> str:
    lines = ["# Trade Scoring Report", ""]
    lines.append(f"**{summary['n']} trades** | {summary['wins']}W/"
                 f"{summary['losses']}L ({summary['win_rate']:.0%}) | "
                 f"net ${summary['gross_pnl']:,.0f} | "
                 f"expectancy ${summary['expectancy']}/trade | "
                 f"PF {summary['profit_factor']}")
    lines += ["", "## Per-trade (all)", ""]
    for t in scored:
        lines.append(f"- {_narrative(t)}")

    # Deep dives: largest |P&L| distinct symbols.
    by_abs_pnl = sorted(scored, key=lambda t: abs(t["pnl"]), reverse=True)
    notable, seen = [], set()
    for t in by_abs_pnl:
        if t["symbol"] not in seen:
            notable.append(t)
            seen.add(t["symbol"])
        if len(notable) >= n_deep:
            break
    lines += ["", "## Deep dives", ""]
    for t in notable:
        lines.append(_deep(t))
    return "\n".join(lines)
