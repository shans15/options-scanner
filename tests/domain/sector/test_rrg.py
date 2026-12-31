import pandas as pd
import pytest
from domain.sector.rrg import rs_series, rs_ratio, rs_momentum, quadrant, rotation_score


def test_rs_series_is_price_relative():
    sec = pd.Series([100.0, 110, 120])
    spy = pd.Series([100.0, 100, 100])
    rs = rs_series(sec, spy)
    assert rs.iloc[0] == pytest.approx(100.0)   # 100/100*100
    assert rs.iloc[-1] == pytest.approx(120.0)  # 120/100*100


def test_rs_ratio_above_and_below_100():
    # sector accelerating vs SPY at the end -> RS latest above its lookback mean
    sec = pd.Series([100.0] * 60 + [105, 112, 120])
    spy = pd.Series([100.0] * 63)
    assert rs_ratio(sec, spy, lookback=40) > 100.0
    # sector fading at the end -> RS latest below its mean
    sec2 = pd.Series([100.0] * 60 + [98, 95, 90])
    assert rs_ratio(sec2, spy, lookback=40) < 100.0
    assert rs_ratio(pd.Series([1.0]), spy, lookback=40) is None  # too short


def test_rs_momentum_sign():
    sec = pd.Series([100.0] * 20 + [105, 110, 115])   # RS rising
    spy = pd.Series([100.0] * 23)
    assert rs_momentum(sec, spy, mom_window=10) > 0
    sec2 = pd.Series([100.0] * 20 + [95, 90, 85])      # RS falling
    assert rs_momentum(sec2, spy, mom_window=10) < 0


def test_quadrant_all_four_corners():
    assert quadrant(105, 2) == "LEADING"
    assert quadrant(105, -2) == "WEAKENING"
    assert quadrant(95, -2) == "LAGGING"
    assert quadrant(95, 2) == "IMPROVING"
    assert quadrant(None, 2) == "UNKNOWN"
    assert quadrant(105, None) == "UNKNOWN"


def test_rotation_score_orders_leading_above_lagging():
    assert rotation_score(110, 5) > rotation_score(90, -5)
    assert rotation_score(None, 5) is None
