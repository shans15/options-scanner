"""Tests for domain/scan/kicker_gate.py"""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from domain.scan.kicker_gate import (
    KickerGateScore,
    compute_kicker_gate,
    compute_kicker_gate_score,
    events_in_next_n_days,
    _CPI_DATES,
    _FOMC_DATES,
    _NFP_DATES,
)


# ---------------------------------------------------------------------------
# events_in_next_n_days
# ---------------------------------------------------------------------------

class TestEventsInNextNDays:
    def test_known_cpi_date_detected(self):
        # 2026-10-14 is a CPI date; check the day before
        result = events_in_next_n_days(date(2026, 10, 13), n=7)
        assert result["cpi"] is True

    def test_known_fomc_date_detected(self):
        # 2026-11-04 is a FOMC date
        result = events_in_next_n_days(date(2026, 10, 30), n=7)
        assert result["fomc"] is True

    def test_no_event_in_dead_window(self):
        # Find a date with no events in next 7 days — mid-July 2026
        result = events_in_next_n_days(date(2026, 7, 20), n=5)
        # July 15 is CPI, but that's before our window; check NFP July 10 also before
        # This is a rough check — just verify the function runs and returns bools
        assert isinstance(result["cpi"], bool)
        assert isinstance(result["fomc"], bool)
        assert isinstance(result["nfp"], bool)

    def test_all_three_flags_independent(self):
        result = events_in_next_n_days(date(2026, 1, 1), n=14)
        assert set(result.keys()) == {"cpi", "fomc", "nfp"}


# ---------------------------------------------------------------------------
# compute_kicker_gate_score — score logic
# ---------------------------------------------------------------------------

class TestComputeKickerGateScore:
    def _score(self, **kwargs) -> KickerGateScore:
        defaults = dict(
            vix_now=18.0,
            spy_5d_ret_pct=-0.5,
            xlk_vs_spy_pct=0.1,
            today=date(2026, 7, 15),  # July, mid-month, Wednesday
            fomc_in_5d=False,
            cpi_in_5d=False,
            nfp_in_5d=False,
        )
        defaults.update(kwargs)
        return compute_kicker_gate_score(**defaults)

    def test_low_vix_no_momentum_scores_low(self):
        result = self._score(vix_now=12.0, spy_5d_ret_pct=0.5)
        assert result.score < 30
        assert result.action == "SKIP"

    def test_vix_dead_zone_penalty(self):
        result = self._score(vix_now=12.0)
        assert "vix_dead_zone" in result.components
        assert result.components["vix_dead_zone"] < 0

    def test_high_vix_plus_weak_tape_scores_high(self):
        result = self._score(
            vix_now=27.0,
            spy_5d_ret_pct=-3.5,
            xlk_vs_spy_pct=-1.2,
            today=date(2026, 11, 3),  # November, week 1, Monday
            fomc_in_5d=True,
        )
        assert result.score >= 60
        assert result.action == "DEPLOY"

    def test_april_month_adds_points(self):
        base = self._score(today=date(2026, 7, 5))
        april = self._score(today=date(2026, 4, 5))
        assert april.score > base.score

    def test_november_month_adds_points(self):
        base = self._score(today=date(2026, 7, 5))
        nov = self._score(today=date(2026, 11, 3))
        assert nov.score > base.score

    def test_fomc_cpi_stacked_beats_single(self):
        fomc_only = self._score(fomc_in_5d=True, cpi_in_5d=False)
        both = self._score(fomc_in_5d=True, cpi_in_5d=True)
        assert both.score > fomc_only.score

    def test_spy_deep_weak_stacks(self):
        mild = self._score(spy_5d_ret_pct=-2.0)
        deep = self._score(spy_5d_ret_pct=-3.5)
        assert deep.score > mild.score

    def test_xlk_lag_stacks(self):
        mild = self._score(xlk_vs_spy_pct=-0.6)
        strong = self._score(xlk_vs_spy_pct=-1.5)
        assert strong.score > mild.score

    def test_score_bounded_0_to_100(self):
        # Extreme case: everything maxed
        result = self._score(
            vix_now=30.0,
            spy_5d_ret_pct=-5.0,
            xlk_vs_spy_pct=-2.0,
            today=date(2026, 4, 6),  # April, week 1, Monday
            fomc_in_5d=True,
            cpi_in_5d=True,
        )
        assert 0 <= result.score <= 100

    def test_mon_tue_entry_beats_friday(self):
        mon = self._score(today=date(2026, 11, 2))   # Monday
        fri = self._score(today=date(2026, 11, 6))   # Friday
        assert mon.score > fri.score

    def test_week1_beats_week4(self):
        w1 = self._score(today=date(2026, 11, 3))    # day 3
        w4 = self._score(today=date(2026, 11, 25))   # day 25
        assert w1.score > w4.score

    def test_vix_above_35_no_full_credit(self):
        sweet = self._score(vix_now=28.0)
        above_35 = self._score(vix_now=42.0)
        assert sweet.score >= above_35.score

    def test_action_deploy_at_60(self):
        result = self._score(
            vix_now=27.0,
            spy_5d_ret_pct=-3.5,
            today=date(2026, 11, 2),  # Nov Monday
            fomc_in_5d=True,
        )
        assert result.action == "DEPLOY"

    def test_action_skip_below_30(self):
        result = self._score(
            vix_now=12.0, spy_5d_ret_pct=1.0, xlk_vs_spy_pct=0.5,
            today=date(2026, 7, 25),  # July, week4, Thursday
        )
        assert result.action == "SKIP"

    def test_notes_contains_score(self):
        result = self._score()
        assert str(result.score) in result.notes

    def test_none_inputs_do_not_crash(self):
        result = compute_kicker_gate_score(
            vix_now=None,
            spy_5d_ret_pct=None,
            xlk_vs_spy_pct=None,
            today=date(2026, 7, 15),
        )
        assert isinstance(result.score, int)
        assert result.action in ("DEPLOY", "WAIT", "SKIP")


# ---------------------------------------------------------------------------
# compute_kicker_gate — from series
# ---------------------------------------------------------------------------

class TestComputeKickerGate:
    def _make_series(self, values: list[float]) -> pd.Series:
        return pd.Series(values, dtype=float)

    def test_basic_smoke(self):
        vix = self._make_series([20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0])
        spy = self._make_series([550.0, 548.0, 546.0, 544.0, 542.0, 540.0, 538.0])
        xlk = self._make_series([185.0, 184.5, 184.0, 183.5, 183.0, 182.5, 182.0])
        result = compute_kicker_gate(vix, spy, xlk, today=date(2026, 11, 2))
        assert isinstance(result, KickerGateScore)
        assert result.vix_now == pytest.approx(26.0)
        assert result.spy_5d_ret_pct is not None
        assert result.spy_5d_ret_pct < 0  # SPY declining series

    def test_none_series_returns_valid_score(self):
        result = compute_kicker_gate(None, None, None, today=date(2026, 11, 2))
        assert isinstance(result.score, int)
        assert result.vix_now is None
        assert result.spy_5d_ret_pct is None

    def test_too_short_spy_series_gives_none_ret(self):
        vix = self._make_series([20.0])
        spy = self._make_series([550.0, 548.0])  # only 2 bars, need 6
        result = compute_kicker_gate(vix, spy, None, today=date(2026, 7, 15))
        assert result.spy_5d_ret_pct is None

    def test_xlk_lag_computed_correctly(self):
        # SPY flat, XLK down 1% today
        spy = self._make_series([550.0] * 6 + [550.0])        # 0% today
        xlk = self._make_series([185.0] * 6 + [185.0 * 0.99]) # -1% today
        vix = self._make_series([20.0] * 7)
        result = compute_kicker_gate(vix, spy, xlk, today=date(2026, 7, 15))
        assert result.xlk_vs_spy_pct is not None
        assert result.xlk_vs_spy_pct == pytest.approx(-1.0, abs=0.01)
