import json
import os as _os
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from data.sources.unusual_whales import (
    NetPremiumSnapshot,
    UnusualWhalesAuthError,
    UnusualWhalesClient,
    UnusualWhalesError,
    UnusualWhalesRateLimitError,
    parse_gex_per_strike,
    parse_gex_regime,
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
    """Returns queued responses in order; records calls.

    If a queued item is an Exception instance it is raised instead of returned,
    allowing tests to simulate transport-level failures (e.g. ConnectionError).
    """

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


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


def _net_prem_payload():
    return {"data": [{"tape_time": "t", "net_call_premium": "300", "net_put_premium": "100"}]}


def test_net_premium_returns_snapshot(tmp_path):
    session = _FakeSession([_FakeResponse(200, _net_prem_payload())])
    client = _client(session, cache_dir=tmp_path)
    snap = client.net_premium("SPY")
    assert snap.ticker == "SPY"
    assert snap.net_premium == pytest.approx(200.0)
    assert snap.tilt == "bullish"
    assert session.calls[0]["url"].endswith("/api/stock/SPY/net-prem-ticks")


def test_net_premium_cache_hit_skips_second_http_call(tmp_path):
    session = _FakeSession([_FakeResponse(200, _net_prem_payload())])
    client = _client(session, cache_dir=tmp_path)
    client.net_premium("SPY")
    client.net_premium("SPY")            # second call must not hit transport
    assert len(session.calls) == 1


def test_net_premium_refetches_after_ttl_expiry(tmp_path):
    now = {"t": 1000.0}
    session = _FakeSession([
        _FakeResponse(200, _net_prem_payload()),
        _FakeResponse(200, _net_prem_payload()),
    ])
    client = UnusualWhalesClient(
        api_key="test-key", session=session, cache_dir=tmp_path,
        cache_ttl_seconds=60, clock=lambda: now["t"],
    )
    client.net_premium("SPY")
    now["t"] += 61                       # advance past TTL
    client.net_premium("SPY")
    assert len(session.calls) == 2


def test_get_network_error_retries_then_succeeds():
    """A transient ConnectionError on the first attempt should be retried; success on second."""
    session = _FakeSession([
        requests.ConnectionError("simulated connection drop"),
        _FakeResponse(200, {"ok": True}),
    ])
    with patch("data.sources.unusual_whales.time.sleep") as sleep:
        result = _client(session)._get("/api/ping", {})
    assert result == {"ok": True}
    assert len(session.calls) == 2       # one retry
    assert sleep.call_count == 1


def test_get_network_error_exhausts_retries_raises_unusual_whales_error():
    """ConnectionError on every attempt should raise UnusualWhalesError after all retries."""
    session = _FakeSession([
        requests.ConnectionError("drop 1"),
        requests.ConnectionError("drop 2"),
        requests.ConnectionError("drop 3"),
        requests.ConnectionError("drop 4"),
    ])
    with patch("data.sources.unusual_whales.time.sleep") as sleep:
        with pytest.raises(UnusualWhalesError, match="request failed"):
            _client(session)._get("/api/ping", {})
    assert len(session.calls) == 4       # initial + 3 retries
    assert sleep.call_count == 3


@pytest.mark.skipif(
    _os.getenv("UW_LIVE") != "1" or not _os.getenv("UNUSUAL_WHALES_API"),
    reason="live UnusualWhales test; set UW_LIVE=1 and UNUSUAL_WHALES_API to run",
)
def test_net_premium_live_smoke(tmp_path):
    client = UnusualWhalesClient(cache_dir=tmp_path)
    snap = client.net_premium("SPY")
    assert snap.ticker == "SPY"
    assert snap.tilt in {"bullish", "bearish", "neutral"}
    assert isinstance(snap.net_premium, float)


from data.sources.unusual_whales import daily_net_prem


def test_daily_net_prem_sums_signed_premiums():
    ticks = [
        {"net_call_premium": "500000", "net_put_premium": "200000"},
        {"net_call_premium": "100000", "net_put_premium": "-50000"},
    ]
    # calls 600000 - puts 150000 = 450000
    assert daily_net_prem(ticks) == pytest.approx(450000.0)


def test_daily_net_prem_empty_is_zero():
    assert daily_net_prem([]) == 0.0


def _ticks_payload(call, put):
    return {"data": [{"net_call_premium": str(call), "net_put_premium": str(put),
                      "tape_time": "t"}]}


def test_net_premium_daily_aggregates(tmp_path):
    session = _FakeSession([_FakeResponse(200, _ticks_payload(300, 100))])
    client = _client(session, cache_dir=tmp_path)
    assert client.net_premium_daily("SPY", "2026-08-14") == pytest.approx(200.0)
    assert session.calls[0]["url"].endswith("/api/stock/SPY/net-prem-ticks")
    assert session.calls[0]["params"] == {"date": "2026-08-14"}


def test_net_premium_daily_is_cached(tmp_path):
    session = _FakeSession([_FakeResponse(200, _ticks_payload(300, 100))])
    client = _client(session, cache_dir=tmp_path)
    client.net_premium_daily("SPY", "2026-08-14")
    client.net_premium_daily("SPY", "2026-08-14")
    assert len(session.calls) == 1  # second call served from cache


def test_net_premium_series_one_call_per_date(tmp_path):
    session = _FakeSession([
        _FakeResponse(200, _ticks_payload(300, 100)),
        _FakeResponse(200, _ticks_payload(500, 100)),
    ])
    client = _client(session, cache_dir=tmp_path)
    out = client.net_premium_series("SPY", ["2026-08-13", "2026-08-14"])
    assert out == [pytest.approx(200.0), pytest.approx(400.0)]
    assert len(session.calls) == 2


def test_parse_gex_per_strike_sums_call_and_put():
    payload = {"data": [
        {"strike": "500", "call_gex": "3.0", "put_gex": "-1.0"},
        {"strike": "510", "call_gex": "2.0", "put_gex": "-5.0"},
    ]}
    out = parse_gex_per_strike(payload)
    assert out[500.0] == pytest.approx(2.0)
    assert out[510.0] == pytest.approx(-3.0)


def test_parse_gex_per_strike_skips_malformed():
    payload = {"data": [{"strike": "x", "call_gex": "1"}, {"strike": "500", "call_gex": "1", "put_gex": "0"}]}
    assert parse_gex_per_strike(payload) == {500.0: pytest.approx(1.0)}


def test_parse_gex_per_strike_accumulates_duplicate_strikes():
    payload = {"data": [
        {"strike": "500", "call_gex": "3.0", "put_gex": "-1.0"},  # net 2.0
        {"strike": "500", "call_gex": "1.0", "put_gex": "-2.0"},  # net -1.0
    ]}
    assert parse_gex_per_strike(payload) == {500.0: pytest.approx(1.0)}


def test_parse_gex_regime_finds_date():
    payload = {"data": [
        {"date": "2026-08-13", "call_gamma": "10", "put_gamma": "-4"},
        {"date": "2026-08-14", "call_gamma": "3", "put_gamma": "-9"},
    ]}
    assert parse_gex_regime(payload, "2026-08-13") == pytest.approx(6.0)
    assert parse_gex_regime(payload, "2026-08-14") == pytest.approx(-6.0)


def test_parse_gex_regime_missing_date_raises():
    with pytest.raises(UnusualWhalesError):
        parse_gex_regime({"data": [{"date": "2026-08-13", "call_gamma": "1", "put_gamma": "0"}]}, "2026-08-14")
    with pytest.raises(UnusualWhalesError):
        parse_gex_regime({"data": []}, "2026-08-14")


def test_gex_per_strike_native_calls_endpoint(tmp_path):
    payload = {"data": [{"strike": "500", "call_gex": "3", "put_gex": "-1"}]}
    session = _FakeSession([_FakeResponse(200, payload)])
    client = _client(session, cache_dir=tmp_path)
    out = client.gex_per_strike_native("SPY", "2026-08-14")
    assert out == {500.0: pytest.approx(2.0)}
    assert session.calls[0]["url"].endswith("/api/stock/SPY/greek-exposure/strike")
    assert session.calls[0]["params"] == {"date": "2026-08-14"}


def test_gex_per_strike_native_no_date_sends_empty_params(tmp_path):
    payload = {"data": [{"strike": "500", "call_gex": "3", "put_gex": "-1"}]}
    session = _FakeSession([_FakeResponse(200, payload)])
    client = _client(session, cache_dir=tmp_path)
    out = client.gex_per_strike_native("SPY")
    assert out == {500.0: pytest.approx(2.0)}
    assert session.calls[0]["url"].endswith("/api/stock/SPY/greek-exposure/strike")
    assert session.calls[0]["params"] == {}


def test_gex_regime_daily_one_cached_call_per_ticker(tmp_path):
    payload = {"data": [
        {"date": "2026-08-13", "call_gamma": "10", "put_gamma": "-4"},
        {"date": "2026-08-14", "call_gamma": "3", "put_gamma": "-9"},
    ]}
    session = _FakeSession([_FakeResponse(200, payload)])
    client = _client(session, cache_dir=tmp_path)
    assert client.gex_regime_daily("SPY", "2026-08-13") == pytest.approx(6.0)
    assert client.gex_regime_daily("SPY", "2026-08-14") == pytest.approx(-6.0)  # served from cache
    assert len(session.calls) == 1
    assert session.calls[0]["url"].endswith("/api/stock/SPY/greek-exposure")
