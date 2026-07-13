"""Assemble swing signals into a SwingReport and serialize to JSON.

Mirrors domain.mr.report pattern exactly.
"""
from __future__ import annotations

import dataclasses
import json

from domain.mr_daily.types import SwingReport, SwingSignal


def build_swing_report(
    universe: str,
    universe_size: int,
    signals: list,
    skipped: list,
    now_iso: str,
) -> SwingReport:
    """Assemble a SwingReport from scan results."""
    return SwingReport(
        run_timestamp_utc=now_iso,
        universe=universe,
        universe_size=universe_size,
        signals=list(signals),
        skipped=list(skipped),
    )


def _dc_to_dict(obj):
    """Recursive dataclass-to-dict (JSON-safe)."""
    if dataclasses.is_dataclass(obj):
        return {f.name: _dc_to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, list):
        return [_dc_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _dc_to_dict(v) for k, v in obj.items()}
    return obj


def swing_report_to_json(report: SwingReport, *, indent: int = 2) -> str:
    """Serialize a SwingReport to a JSON string."""
    return json.dumps(_dc_to_dict(report), indent=indent, default=str)
