"""Tests for domain.mr_daily.types dataclasses."""
from __future__ import annotations

import pytest

from domain.mr_daily.types import (
    BollingerFactor, DailyRsiFactor, TrendGuardFactor,
    SwingComposite, SwingSignal, SwingReport,
)
from domain.mr.types import GexRegimeFactor


def _make_bb(**kw) -> BollingerFactor:
    defaults = dict(ma_20=100.0, stddev_20=2.0, bb_z=2.5, score=10.0, direction='FADE_UP')
    return BollingerFactor(**{**defaults, **kw})


def _make_rsi(**kw) -> DailyRsiFactor:
    defaults = dict(rsi=80.0, score=10.0, direction='FADE_UP')
    return DailyRsiFactor(**{**defaults, **kw})


def _make_trend(**kw) -> TrendGuardFactor:
    defaults = dict(slope_pct_per_day=0.1, is_blocking=False, penalty=0.0)
    return TrendGuardFactor(**{**defaults, **kw})


def _make_comp(**kw) -> SwingComposite:
    defaults = dict(
        bb_score=10.0, rsi_score=10.0, gex_score=6.0,
        raw_composite=86.0, trend_penalty=0.0, composite=86.0,
    )
    return SwingComposite(**{**defaults, **kw})


def test_bollinger_factor_is_frozen():
    bb = _make_bb()
    with pytest.raises((AttributeError, TypeError)):
        bb.score = 5.0  # type: ignore


def test_daily_rsi_factor_is_frozen():
    r = _make_rsi()
    with pytest.raises((AttributeError, TypeError)):
        r.rsi = 50.0  # type: ignore


def test_trend_guard_factor_is_frozen():
    t = _make_trend()
    with pytest.raises((AttributeError, TypeError)):
        t.penalty = 100.0  # type: ignore


def test_swing_composite_is_frozen():
    c = _make_comp()
    with pytest.raises((AttributeError, TypeError)):
        c.composite = 0.0  # type: ignore


def test_swing_signal_fields():
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=None, score=6.0)
    sig = SwingSignal(
        ticker='SPY', spot=450.0,
        grade='HIGH_SWING', direction='FADE_UP',
        composite=_make_comp(),
        bb_factor=_make_bb(),
        rsi_factor=_make_rsi(),
        trend_factor=_make_trend(),
        gex_factor=gex,
        target_price=448.0,
        stop_price=452.0,
    )
    assert sig.ticker == 'SPY'
    assert sig.grade == 'HIGH_SWING'
    assert sig.direction == 'FADE_UP'
    assert sig.gex_factor.regime == 'POSITIVE'


def test_swing_signal_is_frozen():
    gex = GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)
    sig = SwingSignal(
        ticker='SPY', spot=450.0,
        grade='NO_SWING', direction='NONE',
        composite=_make_comp(composite=0.0),
        bb_factor=_make_bb(),
        rsi_factor=_make_rsi(),
        trend_factor=_make_trend(),
        gex_factor=gex,
        target_price=None,
        stop_price=None,
    )
    with pytest.raises((AttributeError, TypeError)):
        sig.ticker = 'QQQ'  # type: ignore


def test_swing_report_default_lists():
    r = SwingReport(
        run_timestamp_utc='2026-07-12T00:00:00Z',
        universe='mr_universe',
        universe_size=30,
    )
    assert r.signals == []
    assert r.skipped == []


def test_swing_report_with_data():
    r = SwingReport(
        run_timestamp_utc='2026-07-12T00:00:00Z',
        universe='mr_universe',
        universe_size=30,
        signals=['fake_signal'],
        skipped=[{'ticker': 'XYZ', 'reason': 'no_bars'}],
    )
    assert len(r.signals) == 1
    assert r.skipped[0]['ticker'] == 'XYZ'
