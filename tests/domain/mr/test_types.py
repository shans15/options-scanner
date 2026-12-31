"""Verify types.py exposes the dataclasses used across the MR module."""
from domain.mr.types import (
    MrGrade, Direction,
    VwapFactor, RsiFactor, GexRegimeFactor,
    CompositeScore, ContractCandidate,
    MrSignal, MrReport,
)


def test_mr_grade_literal_values():
    assert MrGrade.__args__ == ('HIGH_MR', 'MEDIUM_MR', 'NO_MR')


def test_direction_literal_values():
    assert Direction.__args__ == ('FADE_UP', 'FADE_DOWN', 'NONE')


def test_vwap_factor_holds_z_score_and_score():
    f = VwapFactor(z_score=2.4, score=8.0, direction='FADE_UP')
    assert f.z_score == 2.4
    assert f.score == 8.0
    assert f.direction == 'FADE_UP'


def test_composite_score_records_component_breakdown():
    c = CompositeScore(
        vwap_score=8.0, rsi_score=7.0, gex_score=10.0,
        composite=83.0,
    )
    assert c.composite == 83.0


def test_contract_candidate_holds_pricing():
    c = ContractCandidate(
        symbol='SPY_071226C450', strike=450.0, option_type='call',
        expiration='2026-07-12', dte=0, mid=1.25, bid=1.20, ask=1.30,
        delta=0.42, iv=0.18, open_interest=15_000, break_even=451.25,
    )
    assert c.strike == 450.0
    assert c.option_type == 'call'


def test_mr_signal_holds_grade_and_optional_contract():
    signal = MrSignal(
        ticker='SPY', spot=450.0, grade='HIGH_MR', direction='FADE_UP',
        composite=CompositeScore(vwap_score=8.0, rsi_score=7.0, gex_score=10.0, composite=83.0),
        vwap_factor=VwapFactor(z_score=2.4, score=8.0, direction='FADE_UP'),
        rsi_factor=RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP'),
        gex_factor=GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0),
        contract=None,
        target_price=449.0, stop_price=451.5,
    )
    assert signal.grade == 'HIGH_MR'
    assert signal.contract is None


def test_mr_report_holds_signals_and_metadata():
    r = MrReport(
        run_timestamp_utc='2026-07-12T14:30:00Z',
        universe='mr_universe',
        universe_size=30, signals=[], skipped=[],
    )
    assert r.universe == 'mr_universe'
    assert r.signals == []
