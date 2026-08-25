import pandas as pd
import pytest
from domain.sector.metrics import (
    HORIZONS, pct_change_over, pct_changes, volume_change, relative_strength,
)


def test_pct_change_over():
    s = pd.Series([100.0, 101, 102, 103, 104, 110])  # last vs 5 back = +10%
    assert pct_change_over(s, 5) == pytest.approx(10.0)
    assert pct_change_over(s, 1) == pytest.approx((110/104 - 1) * 100)
    assert pct_change_over(pd.Series([100.0, 110]), 5) is None  # too short


def test_pct_changes_keys_and_none():
    s = pd.Series([100.0 + i for i in range(300)])  # long enough for all
    out = pct_changes(s)
    assert set(out.keys()) == set(HORIZONS.keys())
    assert out["1D"] is not None and out["1Y"] is not None
    short = pct_changes(pd.Series([100.0, 101, 102]))  # only 1D computable
    assert short["1D"] is not None and short["1M"] is None


def test_volume_change():
    v = pd.Series([100.0] * 20 + [150.0])  # latest 50% above the 20-day avg
    assert volume_change(v, window=20) == pytest.approx(0.5)
    assert volume_change(pd.Series([100.0]), window=20) is None  # too short


def test_relative_strength():
    sec = pd.Series([100.0, 101, 102, 103, 104, 110])   # +10% over 5
    spy = pd.Series([100.0, 100, 100, 100, 100, 104])   # +4% over 5
    assert relative_strength(sec, spy, 5) == pytest.approx(6.0)  # 10 - 4
    assert relative_strength(pd.Series([1.0]), spy, 5) is None
