"""Report assembly & JSON serialization tests."""
from __future__ import annotations
import json

from domain.mr.report import build_report, report_to_json
from domain.mr.types import (
    MrSignal, CompositeScore, VwapFactor, RsiFactor, GexRegimeFactor,
    ContractCandidate, MrReport,
)


def _sample_signal():
    return MrSignal(
        ticker='SPY', spot=450.0, grade='HIGH_MR', direction='FADE_UP',
        composite=CompositeScore(vwap_score=8.0, rsi_score=7.0, gex_score=10.0, composite=83.0),
        vwap_factor=VwapFactor(z_score=2.4, score=8.0, direction='FADE_UP'),
        rsi_factor=RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP'),
        gex_factor=GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0),
        contract=ContractCandidate(
            symbol='SPY_071226P450', strike=450.0, option_type='put',
            expiration='2026-07-12', dte=0, mid=1.15, bid=1.10, ask=1.20,
            delta=0.42, iv=0.18, open_interest=15_000, break_even=448.85,
        ),
        target_price=449.5, stop_price=451.5,
    )


def test_build_report_wraps_signals_and_metadata():
    r = build_report(
        universe='mr_universe', universe_size=30,
        signals=[_sample_signal()], skipped=[{'ticker': 'TSLA', 'reason': 'no_bars'}],
        now_iso='2026-07-12T14:30:00Z',
    )
    assert isinstance(r, MrReport)
    assert r.universe_size == 30
    assert r.run_timestamp_utc == '2026-07-12T14:30:00Z'
    assert len(r.signals) == 1
    assert r.skipped[0]['reason'] == 'no_bars'


def test_report_to_json_is_valid_json_with_expected_shape():
    r = build_report(
        universe='mr_universe', universe_size=30,
        signals=[_sample_signal()], skipped=[],
        now_iso='2026-07-12T14:30:00Z',
    )
    payload = report_to_json(r)
    parsed = json.loads(payload)
    assert parsed['universe'] == 'mr_universe'
    assert parsed['universe_size'] == 30
    assert len(parsed['signals']) == 1
    sig = parsed['signals'][0]
    assert sig['ticker'] == 'SPY'
    assert sig['grade'] == 'HIGH_MR'
    assert sig['composite']['composite'] == 83.0
    assert sig['contract']['strike'] == 450.0


def test_report_to_json_handles_signal_without_contract():
    sig = _sample_signal()
    sig_no_contract = MrSignal(
        ticker=sig.ticker, spot=sig.spot, grade=sig.grade, direction=sig.direction,
        composite=sig.composite, vwap_factor=sig.vwap_factor,
        rsi_factor=sig.rsi_factor, gex_factor=sig.gex_factor,
        contract=None,
        target_price=sig.target_price, stop_price=sig.stop_price,
    )
    r = build_report(
        universe='mr_universe', universe_size=30,
        signals=[sig_no_contract], skipped=[],
        now_iso='2026-07-12T14:30:00Z',
    )
    parsed = json.loads(report_to_json(r))
    assert parsed['signals'][0]['contract'] is None
