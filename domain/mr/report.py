"""Assemble MR signals into an MrReport and serialize to JSON."""
from __future__ import annotations
import dataclasses
import json

from domain.mr.types import MrReport, MrSignal


def build_report(
    universe: str,
    universe_size: int,
    signals: list,
    skipped: list,
    now_iso: str,
) -> MrReport:
    return MrReport(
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


def report_to_json(report: MrReport, *, indent=2) -> str:
    return json.dumps(_dc_to_dict(report), indent=indent, default=str)
