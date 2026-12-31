import pandas as pd
import pytest
from domain.scan.rvol import rvol_at, rvol_curve


def _session(day, vols):
    idx = pd.date_range(f"{day} 13:30", periods=len(vols), freq="5min", tz="UTC")
    n = len(vols)
    return pd.DataFrame({"open": [100.0]*n, "high": [100.1]*n, "low": [99.9]*n,
                         "close": [100.0]*n, "volume": list(vols)}, index=idx)


def _multi(days, per_day_vols):
    return pd.concat([_session(d, v) for d, v in zip(days, per_day_vols)])


def test_rvol_double_normal():
    days = [f"2026-08-{d:02d}" for d in range(3, 15)] + ["2026-08-17"]
    prior = [[100.0]*24 for _ in range(12)]
    today = [200.0]*24
    bars = _multi(days, prior + [today])
    as_of = pd.Timestamp("2026-08-17 15:30", tz="UTC")
    assert rvol_at(bars, as_of) == pytest.approx(2.0, abs=0.05)


def test_rvol_none_insufficient_history():
    days = ["2026-08-03", "2026-08-04", "2026-08-17"]
    bars = _multi(days, [[100.0]*24, [100.0]*24, [100.0]*24])
    assert rvol_at(bars, pd.Timestamp("2026-08-17 15:30", tz="UTC")) is None


def test_rvol_none_zero_volume_today():
    days = [f"2026-08-{d:02d}" for d in range(3, 15)] + ["2026-08-17"]
    prior = [[100.0]*24 for _ in range(12)]
    today = [0.0]*24
    bars = _multi(days, prior + [today])
    assert rvol_at(bars, pd.Timestamp("2026-08-17 15:30", tz="UTC")) is None


def test_rvol_curve_double_normal():
    # 12 prior sessions @100/bar, today @200/bar; curve ratio ~2.0 each slot
    days = [f"2026-08-{d:02d}" for d in range(3, 15)] + ["2026-08-17"]
    prior = [[100.0]*24 for _ in range(12)]
    bars = _multi(days, prior + [[200.0]*24])
    as_of = pd.Timestamp("2026-08-17 15:30", tz="UTC")   # ~bar 24
    curve = rvol_curve(bars, as_of)
    assert len(curve) >= 2
    last = curve[-1]
    assert set(["time", "today_cum", "median_cum", "p25", "p75", "ratio"]) <= set(last)
    assert last["ratio"] == pytest.approx(2.0, abs=0.05)
    assert last["today_cum"] == pytest.approx(2.0 * last["median_cum"], abs=1.0)
    # monotonic cumulative
    assert curve[-1]["today_cum"] >= curve[0]["today_cum"]


def test_rvol_curve_empty_on_insufficient_history():
    days = ["2026-08-03", "2026-08-04", "2026-08-17"]
    bars = _multi(days, [[100.0]*24]*3)
    assert rvol_curve(bars, pd.Timestamp("2026-08-17 15:30", tz="UTC")) == []
