import pytest
import pandas as pd
from scripts.sector_rotation_backtest import forward_return, evaluate_quadrants


def test_forward_return():
    c = pd.Series([100.0, 101, 102, 103, 104, 110])
    assert forward_return(c, 0, 5) == pytest.approx(10.0)  # idx0 -> idx5 = +10%
    assert forward_return(c, 3, 10) is None                # runs past the end


def test_evaluate_quadrants_shape():
    n = 400
    spy = pd.Series([100.0] * n)
    strong = pd.Series([100.0 + i * 0.3 for i in range(n)])   # persistent leader
    out = evaluate_quadrants({"XLK": strong}, spy, step=20, horizons=(5, 20))
    assert "LEADING" in out or "IMPROVING" in out
    for quad, stats in out.items():
        for h, row in stats.items():
            assert {"n", "mean_fwd_return", "hit_rate_vs_spy"} <= set(row.keys())
