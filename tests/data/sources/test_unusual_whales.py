import json
from pathlib import Path

import pytest

from data.sources.unusual_whales import (
    NetPremiumSnapshot,
    UnusualWhalesError,
    parse_net_premium,
)

_FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((_FIXTURES / name).read_text())


def test_parse_net_premium_uses_last_tick_and_computes_net():
    payload = _load("unusual_whales_net_premium.json")
    snap = parse_net_premium(payload, "SPY")
    assert isinstance(snap, NetPremiumSnapshot)
    assert snap.ticker == "SPY"
    assert snap.net_call_premium == 1250000.5
    assert snap.net_put_premium == 800000.5
    assert snap.net_premium == pytest.approx(450000.0)
    assert snap.tilt == "bullish"
    assert snap.as_of == "2026-08-14T20:00:00Z"


def test_parse_net_premium_bearish_when_puts_dominate():
    payload = {"data": [{"tape_time": "t", "net_call_premium": "10", "net_put_premium": "40"}]}
    assert parse_net_premium(payload, "QQQ").tilt == "bearish"


def test_parse_net_premium_neutral_when_equal():
    payload = {"data": [{"tape_time": "t", "net_call_premium": "25", "net_put_premium": "25"}]}
    assert parse_net_premium(payload, "IWM").tilt == "neutral"


def test_parse_net_premium_raises_on_empty_data():
    with pytest.raises(UnusualWhalesError):
        parse_net_premium({"data": []}, "SPY")
    with pytest.raises(UnusualWhalesError):
        parse_net_premium({}, "SPY")
