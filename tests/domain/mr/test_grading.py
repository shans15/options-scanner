"""Grading tests — score bucket + direction reconciliation."""
import pytest

from domain.mr.grading import grade_signal, resolve_direction
from domain.mr.types import VwapFactor, RsiFactor, GexRegimeFactor


def test_grade_at_75_is_high_mr():
    assert grade_signal(75.0) == 'HIGH_MR'


def test_grade_at_74_is_medium_mr():
    assert grade_signal(74.0) == 'MEDIUM_MR'


def test_grade_at_60_is_medium_mr():
    assert grade_signal(60.0) == 'MEDIUM_MR'


def test_grade_below_60_is_no_mr():
    assert grade_signal(59.9) == 'NO_MR'


def test_grade_at_100_is_high_mr():
    assert grade_signal(100.0) == 'HIGH_MR'


def test_grade_at_zero_is_no_mr():
    assert grade_signal(0.0) == 'NO_MR'


def test_resolve_direction_when_vwap_and_rsi_agree():
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'FADE_UP'


def test_resolve_direction_none_when_vwap_and_rsi_disagree():
    """If VWAP and RSI point opposite ways, no signal direction."""
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=25.0, score=8.0, direction='FADE_DOWN')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'NONE'


def test_resolve_direction_uses_vwap_when_rsi_neutral():
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=55.0, score=0.0, direction='NONE')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'FADE_UP'


def test_resolve_direction_uses_rsi_when_vwap_neutral():
    vwap = VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    rsi = RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'FADE_UP'


def test_resolve_direction_none_when_both_neutral():
    vwap = VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    rsi = RsiFactor(rsi=55.0, score=0.0, direction='NONE')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'NONE'
