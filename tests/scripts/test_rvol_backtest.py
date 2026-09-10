import pandas as pd
from scripts.rvol_backtest import evaluate_signals


def _uptrend_day(day, base, vol):
    # Gentle uptrend with a realistic intraday range (wide high/low) so ATR is
    # meaningful and the entry isn't flagged EXTENDED by a fixture artifact.
    idx = pd.date_range(f"{day} 13:30", periods=30, freq="5min", tz="UTC")
    closes = [base + i * 0.3 for i in range(30)]     # steady climb -> UP
    return pd.DataFrame({"open": closes, "high": [c + 2.0 for c in closes],
                         "low": [c - 2.0 for c in closes], "close": closes,
                         "volume": [float(vol)] * 30}, index=idx)


def test_evaluate_flags_high_rvol_uptrend_signal():
    days = [f"2026-08-{d:02d}" for d in range(3, 15)] + ["2026-08-17"]
    frames = [_uptrend_day(d, 100.0, 100) for d in days[:-1]]
    frames.append(_uptrend_day(days[-1], 100.0, 300))    # 3x volume today
    bars = pd.concat(frames)
    out = evaluate_signals({"MU": bars}, sample_utc="15:30",
                           rvol_threshold=1.5, horizon_min=60)
    assert out["signal_stats"]["n"] >= 1
    sig = [s for s in out["signals"] if s["date"] == "2026-08-17"]
    assert sig and sig[0]["rvol"] >= 1.5 and sig[0]["direction"] == "UP"
    assert sig[0]["fwd_dir_move"] > 0
