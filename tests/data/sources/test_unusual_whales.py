import json
from pathlib import Path
from unittest.mock import patch

import pytest

from data.sources.unusual_whales import (
    NetPremiumSnapshot,
    UnusualWhalesAuthError,
    UnusualWhalesClient,
    UnusualWhalesError,
    UnusualWhalesRateLimitError,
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


class _FakeResponse:
    def __init__(self, status_code, json_data=None):
        self.status_code = status_code
        self._json_data = json_data if json_data is not None else {}

    def json(self):
        return self._json_data


class _FakeSession:
    """Returns queued responses in order; records calls."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        return self._responses.pop(0)


def _client(session, **kw):
    kw.setdefault("api_key", "test-key")
    kw.setdefault("clock", lambda: 1000.0)
    return UnusualWhalesClient(session=session, **kw)


def test_get_sets_bearer_and_accept_headers():
    session = _FakeSession([_FakeResponse(200, {"ok": True})])
    client = _client(session)
    client._get("/api/ping", {})
    headers = session.calls[0]["headers"]
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["Accept"] == "application/json"


def test_get_missing_key_raises_auth_error():
    client = UnusualWhalesClient(api_key="", session=_FakeSession([]))
    with pytest.raises(UnusualWhalesAuthError):
        client._get("/api/ping", {})


@pytest.mark.parametrize("status", [401, 403])
def test_get_auth_status_raises_auth_error_without_retry(status):
    session = _FakeSession([_FakeResponse(status)])
    with pytest.raises(UnusualWhalesAuthError):
        _client(session)._get("/api/ping", {})
    assert len(session.calls) == 1  # no retry


def test_get_rate_limit_retries_then_raises():
    session = _FakeSession([_FakeResponse(429), _FakeResponse(429),
                            _FakeResponse(429), _FakeResponse(429)])
    with patch("data.sources.unusual_whales.time.sleep") as sleep:
        with pytest.raises(UnusualWhalesRateLimitError):
            _client(session)._get("/api/ping", {})
    assert len(session.calls) == 4      # initial + 3 retries
    assert sleep.call_count == 3


def test_get_server_error_retries_then_succeeds():
    session = _FakeSession([_FakeResponse(500), _FakeResponse(200, {"ok": True})])
    with patch("data.sources.unusual_whales.time.sleep"):
        assert _client(session)._get("/api/ping", {}) == {"ok": True}
    assert len(session.calls) == 2
