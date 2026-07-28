"""Tests for domain/trades/edge_map.py."""
from __future__ import annotations

import pandas as pd
import pytest

from domain.trades.edge_map import (
    alignment,
    build_edge_map,
    rsi_bucket,
    time_bucket,
    trend_at,
    _rsi,
)


# ---------------------------------------------------------------------------
# time_bucket
# ---------------------------------------------------------------------------

class TestTimeBucket:
    def test_morning_hour_13(self):
        assert time_bucket("2026-07-27T13:00:00+0000") == "MORNING"

    def test_morning_hour_14(self):
        assert time_bucket("2026-07-27T14:59:00+0000") == "MORNING"

    def test_midday_hour_15(self):
        assert time_bucket("2026-07-27T15:00:00+0000") == "MIDDAY"

    def test_midday_hour_17(self):
        assert time_bucket("2026-07-27T17:48:00+0000") == "MIDDAY"

    def test_afternoon_hour_18(self):
        assert time_bucket("2026-07-27T18:00:00+0000") == "AFTERNOON"

    def test_afternoon_hour_20(self):
        assert time_bucket("2026-07-27T20:00:00+0000") == "AFTERNOON"

    def test_unknown_date_rounded_stub(self):
        # 04:00 UTC = midnight ET — the date-rounded Schwab stub
        assert time_bucket("2026-07-27T04:00:00+0000") == "UNKNOWN"

    def test_unknown_hour_12(self):
        assert time_bucket("2026-07-27T12:59:00+0000") == "UNKNOWN"

    def test_unknown_hour_21(self):
        assert time_bucket("2026-07-27T21:00:00+0000") == "UNKNOWN"

    def test_malformed_returns_unknown(self):
        assert time_bucket("bad-ts") == "UNKNOWN"


# ---------------------------------------------------------------------------
# Helper: build a tz-aware 5-minute UTC Series
# ---------------------------------------------------------------------------

def _make_5m_series(prices, start="2026-07-27 13:30:00", freq="5min"):
    """Return a pd.Series with tz-aware UTC DatetimeIndex."""
    idx = pd.date_range(start=start, periods=len(prices), freq=freq, tz="UTC")
    return pd.Series(prices, index=idx, dtype=float)


# ---------------------------------------------------------------------------
# trend_at
# ---------------------------------------------------------------------------

class TestTrendAt:
    def test_up_trend(self):
        # 8 bars: price rises significantly over last 6
        prices = [100.0, 100.1, 100.2, 100.5, 100.8, 101.0, 101.2, 101.5]
        s = _make_5m_series(prices)
        # entry at bar index 7 (20:05 would be OOB, use 14:05 which is well within session)
        entry = "2026-07-27T14:05:00+0000"
        assert trend_at(entry, s) == "UP"

    def test_down_trend(self):
        prices = [101.5, 101.2, 101.0, 100.8, 100.5, 100.2, 100.1, 100.0]
        s = _make_5m_series(prices)
        entry = "2026-07-27T14:05:00+0000"
        assert trend_at(entry, s) == "DOWN"

    def test_flat_trend(self):
        # Prices move by less than 0.05%
        prices = [100.0] * 8
        s = _make_5m_series(prices)
        entry = "2026-07-27T14:05:00+0000"
        assert trend_at(entry, s) == "FLAT"

    def test_unknown_if_hour_out_of_session(self):
        prices = [100.0] * 8
        s = _make_5m_series(prices)
        # 04:00 UTC = date-rounded stub
        entry = "2026-07-27T04:00:00+0000"
        assert trend_at(entry, s) == "UNKNOWN"

    def test_unknown_if_insufficient_bars(self):
        # Only 5 bars, need lookback+1=7 bars at/before entry
        prices = [100.0, 101.0, 102.0, 103.0, 104.0]
        s = _make_5m_series(prices)
        entry = "2026-07-27T13:50:00+0000"
        assert trend_at(entry, s) == "UNKNOWN"

    def test_bars_before_entry_not_total_bars(self):
        """Even with 8 total bars, if entry is early only 3 bars precede it -> UNKNOWN."""
        prices = [100.0, 100.1, 100.2, 100.5, 100.8, 101.0, 101.2, 101.5]
        s = _make_5m_series(prices)
        # Entry at 13:40 = only 3 bars (13:30, 13:35, 13:40)
        entry = "2026-07-27T13:40:00+0000"
        assert trend_at(entry, s) == "UNKNOWN"

    def test_up_by_exactly_boundary(self):
        # 0.05% of 100.0 = 0.05; make it 0.06 -> UP
        prices = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.06]
        s = _make_5m_series(prices)
        entry = "2026-07-27T14:05:00+0000"
        assert trend_at(entry, s) == "UP"

    def test_not_up_at_exactly_0_05_pct(self):
        # Exactly 0.05% change -> FLAT (threshold is >0.05)
        prices = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.05]
        s = _make_5m_series(prices)
        entry = "2026-07-27T14:05:00+0000"
        assert trend_at(entry, s) == "FLAT"


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------

class TestAlignment:
    def test_call_with_up(self):
        assert alignment("OPTION CALL", "UP") == "WITH"

    def test_call_counter_down(self):
        assert alignment("OPTION CALL", "DOWN") == "COUNTER"

    def test_put_with_down(self):
        assert alignment("OPTION PUT", "DOWN") == "WITH"

    def test_put_counter_up(self):
        assert alignment("OPTION PUT", "UP") == "COUNTER"

    def test_call_unknown_trend(self):
        assert alignment("OPTION CALL", "UNKNOWN") == "UNKNOWN"

    def test_call_flat_trend(self):
        assert alignment("OPTION CALL", "FLAT") == "UNKNOWN"

    def test_put_unknown_trend(self):
        assert alignment("OPTION PUT", "UNKNOWN") == "UNKNOWN"

    def test_equity_structure_unknown(self):
        assert alignment("EQUITY", "UP") == "UNKNOWN"

    def test_empty_structure_unknown(self):
        assert alignment("", "UP") == "UNKNOWN"

    def test_case_insensitive_structure(self):
        assert alignment("option call", "UP") == "WITH"


# ---------------------------------------------------------------------------
# rsi_bucket
# ---------------------------------------------------------------------------

class TestRsiBucket:
    def test_unknown_for_date_rounded_stub(self):
        s = _make_5m_series([100.0] * 20)
        assert rsi_bucket("2026-07-27T04:00:00+0000", s) == "UNKNOWN"

    def test_unknown_when_insufficient_bars(self):
        # Only 10 bars, need period+1=15
        s = _make_5m_series([100.0] * 10)
        entry = "2026-07-27T14:15:00+0000"
        assert rsi_bucket(entry, s, period=14) == "UNKNOWN"

    def test_neutral_on_flat_series(self):
        # Flat series -> no gains or losses -> RSI calculation edge case
        # With our rolling-mean RSI: avg_gain=0, avg_loss=0 -> RSI=50 (neutral)
        prices = [100.0] * 20
        s = _make_5m_series(prices)
        # 14:40 UTC = 15 bars from 13:30 (13:30..14:40 inclusive) = period+1 satisfied
        entry = "2026-07-27T14:40:00+0000"
        result = rsi_bucket(entry, s, period=14)
        # Flat: both gains and losses are 0, should be NEUTRAL or UNKNOWN
        assert result in ("NEUTRAL", "UNKNOWN")

    def test_overbought_on_all_up_series(self):
        # Pure up-trend: RSI should be very high (>70)
        # Need period+1=15 bars: 13:30..14:40 = 15 bars
        prices = [100.0 + i * 0.5 for i in range(20)]
        s = _make_5m_series(prices)
        entry = "2026-07-27T14:40:00+0000"
        assert rsi_bucket(entry, s, period=14) == "OVERBOUGHT"

    def test_oversold_on_all_down_series(self):
        # Pure down-trend: RSI should be very low (<30)
        # Need period+1=15 bars: 13:30..14:40 = 15 bars
        prices = [110.0 - i * 0.5 for i in range(20)]
        s = _make_5m_series(prices)
        entry = "2026-07-27T14:40:00+0000"
        assert rsi_bucket(entry, s, period=14) == "OVERSOLD"


# ---------------------------------------------------------------------------
# build_edge_map
# ---------------------------------------------------------------------------

class TestBuildEdgeMap:
    def _make_annotated(self, items):
        """items: list of (pnl, structure, align, tb, rb)"""
        return [
            {"pnl": p, "structure": s, "alignment": a,
             "time_bucket": tb, "rsi_bucket": rb}
            for p, s, a, tb, rb in items
        ]

    def test_alignment_aggregation(self):
        data = self._make_annotated([
            (100.0, "OPTION CALL", "WITH",    "MORNING",   "NEUTRAL"),
            (200.0, "OPTION CALL", "WITH",    "MIDDAY",    "NEUTRAL"),
            (-50.0, "OPTION PUT",  "COUNTER", "AFTERNOON", "NEUTRAL"),
        ])
        result = build_edge_map(data, "alignment")
        assert "WITH" in result
        assert "COUNTER" in result
        with_stats = result["WITH"]
        assert with_stats["n"] == 2
        assert with_stats["wins"] == 2
        assert with_stats["losses"] == 0
        assert with_stats["win_rate"] == 1.0
        assert with_stats["net_pnl"] == 300.0
        assert with_stats["avg_pnl"] == 150.0
        counter_stats = result["COUNTER"]
        assert counter_stats["n"] == 1
        assert counter_stats["wins"] == 0
        assert counter_stats["losses"] == 1
        assert counter_stats["win_rate"] == 0.0
        assert counter_stats["net_pnl"] == -50.0

    def test_structure_alignment_special_key(self):
        data = self._make_annotated([
            (100.0, "OPTION CALL", "WITH",    "MORNING", "NEUTRAL"),
            (-30.0, "OPTION CALL", "COUNTER", "MIDDAY",  "NEUTRAL"),
            (80.0,  "OPTION PUT",  "WITH",    "MORNING", "OVERSOLD"),
        ])
        result = build_edge_map(data, "structure_alignment")
        assert "C:WITH" in result
        assert "C:COUNTER" in result
        assert "P:WITH" in result
        assert result["C:WITH"]["wins"] == 1
        assert result["C:WITH"]["net_pnl"] == 100.0
        assert result["P:WITH"]["wins"] == 1
        assert result["P:WITH"]["net_pnl"] == 80.0

    def test_time_bucket_dimension(self):
        data = self._make_annotated([
            (50.0,  "OPTION CALL", "WITH", "MORNING",   "NEUTRAL"),
            (-20.0, "OPTION PUT",  "WITH", "MORNING",   "NEUTRAL"),
            (90.0,  "OPTION CALL", "WITH", "AFTERNOON", "NEUTRAL"),
        ])
        result = build_edge_map(data, "time_bucket")
        assert "MORNING" in result
        assert result["MORNING"]["n"] == 2
        assert result["MORNING"]["wins"] == 1
        assert result["MORNING"]["losses"] == 1
        assert result["MORNING"]["win_rate"] == 0.5
        assert result["MORNING"]["net_pnl"] == 30.0
        assert result["MORNING"]["avg_pnl"] == 15.0

    def test_win_rate_rounded_to_4dp(self):
        # 1 win out of 3 = 0.3333...
        data = self._make_annotated([
            (10.0,  "OPTION CALL", "WITH", "MIDDAY", "NEUTRAL"),
            (-5.0,  "OPTION CALL", "WITH", "MIDDAY", "NEUTRAL"),
            (-5.0,  "OPTION CALL", "WITH", "MIDDAY", "NEUTRAL"),
        ])
        result = build_edge_map(data, "time_bucket")
        assert result["MIDDAY"]["win_rate"] == 0.3333

    def test_rsi_bucket_dimension(self):
        data = self._make_annotated([
            (100.0, "OPTION PUT", "WITH", "MORNING", "OVERSOLD"),
            (50.0,  "OPTION PUT", "WITH", "MORNING", "OVERSOLD"),
            (-20.0, "OPTION PUT", "WITH", "MORNING", "NEUTRAL"),
        ])
        result = build_edge_map(data, "rsi_bucket")
        assert result["OVERSOLD"]["n"] == 2
        assert result["OVERSOLD"]["net_pnl"] == 150.0
        assert result["NEUTRAL"]["n"] == 1
        assert result["NEUTRAL"]["net_pnl"] == -20.0

    def test_empty_input_returns_empty_dict(self):
        assert build_edge_map([], "alignment") == {}

    def test_net_pnl_rounded_to_2dp(self):
        data = self._make_annotated([
            (0.001, "OPTION CALL", "WITH", "MIDDAY", "NEUTRAL"),
            (0.002, "OPTION CALL", "WITH", "MIDDAY", "NEUTRAL"),
        ])
        result = build_edge_map(data, "alignment")
        assert result["WITH"]["net_pnl"] == round(0.003, 2)
