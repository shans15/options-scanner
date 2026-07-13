"""Tests for domain.mr_daily.report."""
from __future__ import annotations

import json
import pytest

from domain.mr_daily.report import build_swing_report, swing_report_to_json
from domain.mr_daily.types import SwingReport


def test_build_swing_report_fields():
    r = build_swing_report(
        universe='mr_universe',
        universe_size=30,
        signals=['fake'],
        skipped=[{'ticker': 'XYZ', 'reason': 'no_bars'}],
        now_iso='2026-07-12T00:00:00Z',
    )
    assert isinstance(r, SwingReport)
    assert r.universe == 'mr_universe'
    assert r.universe_size == 30
    assert r.run_timestamp_utc == '2026-07-12T00:00:00Z'
    assert len(r.signals) == 1
    assert len(r.skipped) == 1


def test_build_swing_report_empty_lists():
    r = build_swing_report('u', 5, [], [], '2026-01-01T00:00:00Z')
    assert r.signals == []
    assert r.skipped == []


def test_swing_report_to_json_is_valid_json():
    r = build_swing_report('u', 5, [], [], '2026-07-12T00:00:00Z')
    payload = swing_report_to_json(r)
    parsed = json.loads(payload)
    assert parsed['universe'] == 'u'
    assert parsed['universe_size'] == 5
    assert parsed['run_timestamp_utc'] == '2026-07-12T00:00:00Z'


def test_swing_report_to_json_indent():
    r = build_swing_report('u', 1, [], [], '2026-07-12T00:00:00Z')
    payload = swing_report_to_json(r, indent=4)
    assert '    ' in payload    # 4-space indent


def test_swing_report_to_json_signals_included():
    from domain.mr_daily.types import (
        SwingSignal, SwingComposite, BollingerFactor, DailyRsiFactor,
        TrendGuardFactor,
    )
    from domain.mr.types import GexRegimeFactor

    comp = SwingComposite(
        bb_score=10.0, rsi_score=10.0, gex_score=6.0,
        raw_composite=86.0, trend_penalty=0.0, composite=86.0,
    )
    sig = SwingSignal(
        ticker='SPY', spot=450.0,
        grade='HIGH_SWING', direction='FADE_UP',
        composite=comp,
        bb_factor=BollingerFactor(
            ma_20=100.0, stddev_20=2.0, bb_z=2.5, score=10.0, direction='FADE_UP',
        ),
        rsi_factor=DailyRsiFactor(rsi=80.0, score=10.0, direction='FADE_UP'),
        trend_factor=TrendGuardFactor(
            slope_pct_per_day=0.1, is_blocking=False, penalty=0.0,
        ),
        gex_factor=GexRegimeFactor(
            regime='POSITIVE', wall_proximity_pct=None, score=6.0,
        ),
        target_price=448.0,
        stop_price=452.0,
    )

    r = build_swing_report('mr_universe', 30, [sig], [], '2026-07-12T00:00:00Z')
    payload = swing_report_to_json(r)
    parsed = json.loads(payload)
    assert len(parsed['signals']) == 1
    assert parsed['signals'][0]['ticker'] == 'SPY'
    assert parsed['signals'][0]['grade'] == 'HIGH_SWING'


def test_swing_report_to_json_skipped_included():
    skipped = [{'ticker': 'ABC', 'reason': 'insufficient_history'}]
    r = build_swing_report('u', 5, [], skipped, '2026-07-12T00:00:00Z')
    parsed = json.loads(swing_report_to_json(r))
    assert len(parsed['skipped']) == 1
    assert parsed['skipped'][0]['ticker'] == 'ABC'
