from unittest.mock import MagicMock
from domain.gex.compute import GexContext
from scripts.mr_scan import make_gex_fetcher


def _ctx(tag):
    return GexContext(tag, 500.0, 1.0, None, [], [], 1)


def test_uw_mode_uses_uw_when_client_succeeds(monkeypatch):
    uw = MagicMock()
    uw.gex_per_strike_native.return_value = {500.0: 3.0}
    import scripts.mr_scan as mod
    monkeypatch.setattr(mod, "build_context_uw", lambda ticker, spot, per_strike: _ctx("UW"))
    fetch = make_gex_fetcher("uw", uw_client=uw, sources=[MagicMock()])
    # spot fetch is via sources; stub fetch_with_fallback used inside — patch it
    monkeypatch.setattr(mod, "fetch_with_fallback", lambda *a, **k: 500.0)
    ctx = fetch("SPY")
    assert ctx.ticker == "UW"
    assert uw.gex_per_strike_native.called


def test_uw_mode_falls_back_to_chain_on_error(monkeypatch):
    uw = MagicMock()
    uw.gex_per_strike_native.side_effect = RuntimeError("boom")
    import scripts.mr_scan as mod
    monkeypatch.setattr(mod, "build_context", lambda **k: _ctx("CHAIN"))
    monkeypatch.setattr(mod, "fetch_with_fallback", lambda *a, **k: ([] if a[1] == "fetch_option_chain" else 500.0))
    fetch = make_gex_fetcher("uw", uw_client=uw, sources=[MagicMock()])
    assert fetch("SPY").ticker == "CHAIN"


def test_chain_mode_never_touches_uw(monkeypatch):
    uw = MagicMock()
    import scripts.mr_scan as mod
    monkeypatch.setattr(mod, "build_context", lambda **k: _ctx("CHAIN"))
    monkeypatch.setattr(mod, "fetch_with_fallback", lambda *a, **k: ([] if a[1] == "fetch_option_chain" else 500.0))
    fetch = make_gex_fetcher("chain", uw_client=uw, sources=[MagicMock()])
    assert fetch("SPY").ticker == "CHAIN"
    assert not uw.gex_per_strike_native.called


def test_uw_mode_falls_back_to_chain_on_empty_payload(monkeypatch):
    """Empty dict from UW (not an exception) must trigger chain fallback, not build a zeroed context."""
    uw = MagicMock()
    uw.gex_per_strike_native.return_value = {}  # empty — not an exception
    import scripts.mr_scan as mod
    build_context_uw_mock = MagicMock(return_value=_ctx("UW"))
    monkeypatch.setattr(mod, "build_context_uw", build_context_uw_mock)
    monkeypatch.setattr(mod, "build_context", lambda **k: _ctx("CHAIN"))
    monkeypatch.setattr(mod, "fetch_with_fallback",
                        lambda *a, **k: ([] if a[1] == "fetch_option_chain" else 500.0))
    fetch = make_gex_fetcher("uw", uw_client=uw, sources=[MagicMock()])
    ctx = fetch("SPY")
    # Must have fallen back to chain, NOT built a UW context
    assert ctx.ticker == "CHAIN"
    build_context_uw_mock.assert_not_called()
