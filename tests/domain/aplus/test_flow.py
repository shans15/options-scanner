import pytest
from domain.aplus.flow import score_flow_slope


def test_rising_flow_bullish_scores_high():
    s = score_flow_slope([1, 2, 3, 4, 5, 6], "bullish")
    assert s >= 9.0


def test_falling_flow_bullish_scores_low():
    s = score_flow_slope([6, 5, 4, 3, 2, 1], "bullish")
    assert s <= 1.0


def test_flat_flow_is_neutral():
    assert score_flow_slope([3, 3, 3, 3, 3, 3], "bullish") == pytest.approx(5.0, abs=0.5)


def test_bearish_flips_direction():
    # falling flow CONFIRMS a bearish setup -> high
    assert score_flow_slope([6, 5, 4, 3, 2, 1], "bearish") >= 9.0
    # rising flow CONFLICTS with a bearish setup -> low
    assert score_flow_slope([1, 2, 3, 4, 5, 6], "bearish") <= 1.0


def test_insufficient_data_is_neutral():
    assert score_flow_slope([5, 5], "bullish") == 5.0
    assert score_flow_slope([], "bullish") == 5.0
    assert score_flow_slope(None, "bullish") == 5.0


def test_all_zero_scale_is_neutral():
    assert score_flow_slope([0, 0, 0, 0, 0, 0], "bullish") == 5.0


def test_nones_are_dropped():
    # three usable values, rising -> above neutral
    assert score_flow_slope([None, None, None, 1, 2, 3], "bullish") > 5.0


def test_score_is_clamped():
    s = score_flow_slope([1, 10, 100, 1000, 10000, 100000], "bullish")
    assert 0.0 <= s <= 10.0


def test_non_numeric_items_do_not_raise():
    # bad items skipped; remaining rising values still score above neutral
    assert score_flow_slope(["x", 1, 2, 3, 4, 5], "bullish") >= 5.0


def test_nan_series_is_neutral():
    import math as _m
    assert score_flow_slope([_m.nan] * 6, "bullish") == 5.0
