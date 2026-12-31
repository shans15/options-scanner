import numpy as np
import pandas as pd
import pytest
from domain.scan.velocity import velocity


def _bars(closes, rng=0.2):
    idx = pd.date_range("2026-08-17 13:30", periods=len(closes), freq="5min", tz="UTC")
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"open": c, "high": c + rng, "low": c - rng,
                         "close": c, "volume": 1.0}, index=idx)


def test_velocity_none_insufficient_bars():
    assert velocity(_bars([100, 101, 102])) is None


def test_velocity_positive_on_climb():
    v = velocity(_bars([100 + i * 0.5 for i in range(30)]))
    assert v is not None and v > 0


def test_velocity_sign_flips_on_drop():
    up = velocity(_bars([100 + i * 0.5 for i in range(30)]))
    down = velocity(_bars([100 - i * 0.5 for i in range(30)]))
    assert up > 0 and down < 0


def test_velocity_flat_near_zero():
    v = velocity(_bars([100.0] * 30))
    assert abs(v) < 1e-6


def test_velocity_magnitude_scales_with_speed():
    slow = velocity(_bars([100 + i * 0.2 for i in range(30)]))
    fast = velocity(_bars([100 + i * 1.0 for i in range(30)]))
    assert abs(fast) > abs(slow)
