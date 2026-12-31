import numpy as np
import pandas as pd
import pytest
from domain.trades.momentum import momentum_read, MomentumRead


def _bars(closes, vol=100000):
    idx = pd.date_range("2026-08-03 13:30", periods=len(closes), freq="5min", tz="UTC")
    c = np.asarray(closes, dtype=float)   # ndarray: no index to misalign against idx
    return pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1,
                         "close": c, "volume": float(vol)}, index=idx)


def test_insufficient_bars_returns_none():
    assert momentum_read(_bars([100, 101, 102]), 102, "OPTION CALL") is None


def test_extended_uptrend_call_is_late():
    r = momentum_read(_bars([100 + i for i in range(40)]), 139.0, "OPTION CALL")
    assert r.direction == "UP"
    assert r.with_trade is True
    assert r.location == "EXTENDED"
    assert r.label == "LATE_EXTENDED"


def test_pullback_uptrend_call_is_go():
    closes = [100 + i * 0.8 for i in range(35)] + [128, 126, 124.5, 123.5, 123.0]
    r = momentum_read(_bars(closes), 123.0, "OPTION CALL")
    assert r.direction == "UP"
    assert r.location in ("PULLBACK", "TRENDING")
    assert r.label in ("OK_PULLBACK", "GO_WITH_TREND")
    assert r.score > 60


def test_counter_trend_put_in_uptrend():
    r = momentum_read(_bars([100 + i for i in range(40)]), 139.0, "OPTION PUT")
    assert r.with_trade is False
    assert r.label == "COUNTER_TREND"
    assert r.score < 40


def test_flat_is_chop():
    r = momentum_read(_bars([100.0] * 40), 100.0, "OPTION CALL")
    assert r.direction == "FLAT"
    assert r.label == "CHOP_NO_EDGE"


def test_extended_beats_pullback_score():
    ext = momentum_read(_bars([100 + i for i in range(40)]), 139.0, "OPTION CALL")
    closes = [100 + i * 0.8 for i in range(35)] + [128, 126, 124.5, 123.5, 123.0]
    pb = momentum_read(_bars(closes), 123.0, "OPTION CALL")
    assert pb.score > ext.score


def test_volume_states():
    up = [100 + i for i in range(39)] + [138.5]
    b = _bars(up); b.iloc[-1, b.columns.get_loc("volume")] = 1000.0
    thin = momentum_read(b, 138.5, "OPTION CALL")
    assert thin.volume_state == "THIN"
    b2 = _bars(up); b2.iloc[-1, b2.columns.get_loc("volume")] = 500000.0
    exp = momentum_read(b2, 138.5, "OPTION CALL")
    assert exp.volume_state in ("EXPANDING", "CLIMAX")


def test_index_no_native_volume():
    r = momentum_read(_bars([100 + i for i in range(40)], vol=0), 139.0,
                      "OPTION CALL", volume_source="none")
    assert r.volume_state == "NA"
    assert r.vwap_z is None
    assert r.volume_source == "none"
