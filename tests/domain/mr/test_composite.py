"""Composite score tests — 3-factor weighted combination."""
import pytest

from domain.mr.composite import composite_score
from domain.mr.types import VwapFactor, RsiFactor, GexRegimeFactor


def test_composite_uses_correct_weights():
    """0.30 * 10 + 0.30 * 10 + 0.40 * 10 = 10, scaled to 100 → 100."""
    vwap = VwapFactor(z_score=3.0, score=10.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=82.0, score=10.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    c = composite_score(vwap, rsi, gex)
    assert c.composite == pytest.approx(100.0, abs=0.01)


def test_composite_partial_scores():
    """0.30 * 8 + 0.30 * 6 + 0.40 * 10 = 2.4+1.8+4.0=8.2 → 82."""
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=72.0, score=6.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    c = composite_score(vwap, rsi, gex)
    assert c.composite == pytest.approx(82.0, abs=0.01)
    assert c.vwap_score == 8.0
    assert c.rsi_score == 6.0
    assert c.gex_score == 10.0


def test_composite_all_zero_is_zero():
    vwap = VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    rsi = RsiFactor(rsi=50.0, score=0.0, direction='NONE')
    gex = GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)
    c = composite_score(vwap, rsi, gex)
    assert c.composite == 0.0
