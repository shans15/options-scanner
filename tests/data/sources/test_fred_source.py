import pytest
from data.sources.fred_source import FredSource, FredError, parse_fred_observations


def _payload():
    return {"observations": [
        {"date": "2026-01-01", "value": "4.0"},
        {"date": "2026-02-01", "value": "."},      # missing -> dropped
        {"date": "2026-03-01", "value": "4.2"},
    ]}


class _FakeSession:
    def __init__(self, payloads): self._p = list(payloads); self.calls = []
    def get(self, url): self.calls.append(url); return self._p.pop(0)


def test_parse_drops_missing_and_sorts():
    s = parse_fred_observations(_payload())
    assert list(s.values) == [4.0, 4.2]
    assert str(s.index[0].date()) == "2026-01-01"


def test_series_calls_api_and_parses(tmp_path):
    sess = _FakeSession([_payload()])
    fs = FredSource(api_key="k", cache_dir=tmp_path, clock=lambda: 1000.0, session=sess)
    s = fs.series("UNRATE")
    assert list(s.values) == [4.0, 4.2]
    assert "series_id=UNRATE" in sess.calls[0] and "api_key=k" in sess.calls[0]


def test_series_cached(tmp_path):
    sess = _FakeSession([_payload()])
    fs = FredSource(api_key="k", cache_dir=tmp_path, clock=lambda: 1000.0, session=sess)
    fs.series("UNRATE"); fs.series("UNRATE")
    assert len(sess.calls) == 1  # second served from cache


def test_latest_returns_last(tmp_path):
    fs = FredSource(api_key="k", cache_dir=tmp_path, clock=lambda: 1000.0,
                    session=_FakeSession([_payload()]))
    d, v = fs.latest("UNRATE")
    assert v == 4.2


def test_missing_key_raises(tmp_path):
    with pytest.raises(FredError):
        FredSource(api_key="", cache_dir=tmp_path).series("UNRATE")
