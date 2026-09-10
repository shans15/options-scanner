import numpy as np
import pandas as pd
from scripts.velocity_backtest import evaluate_velocity, _bucket


def test_bucket_boundaries():
    assert _bucket(0.4) == "<0.5"
    assert _bucket(1.0) == "0.5-1.5"
    assert _bucket(2.0) == "1.5-3"
    assert _bucket(5.0) == "3+"


def _day(day, closes):
    idx = pd.date_range(f"{day} 13:30", periods=len(closes), freq="5min", tz="UTC")
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame({"open": c, "high": c + 0.2, "low": c - 0.2, "close": c,
                         "volume": 1.0}, index=idx)


def test_fast_movers_continue_beats_baseline():
    closes = [100 + (0.05 * i if i < 20 else 0.05 * 20 + 0.8 * (i - 20)) for i in range(78)]
    bars = _day("2026-08-17", closes)
    out = evaluate_velocity({"X": bars},
                            sample_times_utc=[f"{h:02d}:{m:02d}" for h in range(14, 19)
                                              for m in (0, 15, 30, 45)],
                            k=6, horizon_min=30, T=0.5)
    fast = out["by_bucket"].get("1.5-3") or out["by_bucket"].get("3+")
    slow = out["by_bucket"].get("<0.5")
    assert fast and fast["n"] >= 1
    if slow and slow["n"]:
        assert fast["mean_fwd_atr"] >= slow["mean_fwd_atr"]
