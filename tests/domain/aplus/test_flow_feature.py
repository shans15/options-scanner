import pytest

from domain.aplus.features import extract_features
from domain.aplus.scoring import score_categories, _CATEGORY_FEATURES
from domain.aplus.market_context import MarketContext


def _mc():
    return MarketContext(
        spx_trend_score=7.0, sector_rotation_rank={"XLK": 1},
        dxy_trend_score=5.0, yield_10y_score=5.0, vvix_score=7.0,
        days_to_macro_event=10,
    )


def _cand(direction, series):
    return {
        "contract": {"ticker": "AAPL", "spot_price": 200.0, "bid": 0.99, "ask": 1.01,
                     "implied_volatility": 0.25, "volume": 1000, "open_interest": 2000},
        "strategy": "long_call" if direction == "bullish" else "long_put",
        "setup_name": "compression_breakout", "setup_direction": direction,
        "setup_strength": 0.9, "weekly_ribbon_agreement": True,
        "pct_change_1w": 0.02, "pct_change_4w": 0.05,
        "vix_regime": "neutral", "vix_pct_vs_7d": 0.0,
        "flow_net_prem_series": series,
    }


def test_flow_feature_is_in_technical_category():
    assert "tech_flow_slope" in _CATEGORY_FEATURES["technical"]


def test_aligned_flow_scores_higher_than_conflicting():
    up = [1, 2, 3, 4, 5, 6]
    down = [6, 5, 4, 3, 2, 1]
    fs_aligned = extract_features(_cand("bullish", up), _mc())
    fs_conflict = extract_features(_cand("bullish", down), _mc())
    assert fs_aligned.values["tech_flow_slope"] > fs_conflict.values["tech_flow_slope"]
    cs_aligned = score_categories(fs_aligned)
    cs_conflict = score_categories(fs_conflict)
    assert cs_aligned.technical > cs_conflict.technical


def test_conflicting_flow_can_pull_technical_below_floor():
    fs = extract_features(_cand("bullish", [6, 5, 4, 3, 2, 1]), _mc())
    # strong conflict (0) averaged into an otherwise strong technical set drags it down
    assert score_categories(fs).technical < 8.0


def test_missing_flow_series_is_neutral_and_nonbreaking():
    cand = _cand("bullish", None)
    del cand["flow_net_prem_series"]
    fs = extract_features(cand, _mc())
    assert fs.values["tech_flow_slope"] == 5.0
