import pytest
from domain.mr.types import VwapFactor, RsiFactor
from domain.trades.advisability import edge_rubric, mr_lite, blend


def _em(win_rate, n=10):
    return {"n": n, "wins": int(n * win_rate), "losses": n - int(n * win_rate),
            "win_rate": win_rate, "net_pnl": 0.0, "avg_pnl": 0.0}


def test_edge_rubric_averages_available_dims():
    ann = {"alignment": "WITH", "rsi_bucket": "OVERSOLD", "time_bucket": "MORNING"}
    maps = {
        "alignment": {"WITH": _em(0.60)},
        "rsi_bucket": {"OVERSOLD": _em(0.80)},
        "time_bucket": {"MORNING": _em(0.40)},
    }
    assert edge_rubric(ann, maps) == pytest.approx((60 + 80 + 40) / 3)


def test_edge_rubric_skips_unknown_and_thin_buckets():
    ann = {"alignment": "UNKNOWN", "rsi_bucket": "NEUTRAL", "time_bucket": "MIDDAY"}
    maps = {
        "rsi_bucket": {"NEUTRAL": _em(0.50, n=10)},
        "time_bucket": {"MIDDAY": _em(0.90, n=2)},   # too thin -> skipped
    }
    assert edge_rubric(ann, maps, min_n=5) == pytest.approx(50.0)


def test_edge_rubric_none_when_no_data():
    ann = {"alignment": "UNKNOWN", "rsi_bucket": "UNKNOWN", "time_bucket": "UNKNOWN"}
    assert edge_rubric(ann, {}) is None


def test_mr_lite_penalizes_direction_conflict():
    # RSI overbought -> FADE_UP -> favors PUT. A CALL trade conflicts -> halved.
    vwap = VwapFactor(z_score=2.0, score=7.0, direction="FADE_UP")
    rsi = RsiFactor(rsi=78.0, score=7.0, direction="FADE_UP")
    call = mr_lite(vwap, rsi, "OPTION CALL", vwap_ok=True)
    put = mr_lite(vwap, rsi, "OPTION PUT", vwap_ok=True)
    assert call["favored"] == "PUT"
    assert call["score"] == pytest.approx(put["score"] * 0.5)


def test_mr_lite_rsi_only_when_vwap_unavailable():
    vwap = VwapFactor(z_score=0.0, score=0.0, direction="NONE")
    rsi = RsiFactor(rsi=15.0, score=10.0, direction="FADE_DOWN")
    out = mr_lite(vwap, rsi, "OPTION CALL", vwap_ok=False)
    assert out["score"] == pytest.approx(100.0)   # rsi.score(10) * 10, aligned CALL
    assert out["favored"] == "CALL"


def test_blend_rules():
    assert blend(60.0, 80.0) == pytest.approx(70.0)
    assert blend(60.0, None) == 60.0
    assert blend(None, 80.0) == 80.0
    assert blend(None, None) is None
