import pandas as pd
import pytest
from domain.scan.forward_return import forward_move_pct


def _bars(closes, day="2026-08-17"):
    idx = pd.date_range(f"{day} 13:30", periods=len(closes), freq="5min", tz="UTC")
    return pd.DataFrame({"open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": [1.0]*len(closes)}, index=idx)


def test_forward_move_positive():
    closes = [100.0 + i * 0.1 for i in range(30)]
    b = _bars(closes)
    entry = b.index[6]
    assert forward_move_pct(b, entry, 60) == pytest.approx((101.8 - 100.6) / 100.6 * 100, abs=1e-6)


def test_forward_move_clamps_to_close():
    closes = [100.0 + i for i in range(10)]
    b = _bars(closes)
    entry = b.index[7]
    assert forward_move_pct(b, entry, 60) == pytest.approx((109 - 107) / 107 * 100, abs=1e-6)


def test_forward_move_none_no_entry_bar():
    b = _bars([100.0, 101.0, 102.0])
    late = pd.Timestamp("2026-08-17 19:00", tz="UTC")
    assert forward_move_pct(b, late, 60) is None
