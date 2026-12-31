import pandas as pd
from unittest.mock import patch
from data.sources.multpl_source import MultplError
from scripts.macro_regime import build_regime


class _FakeFred:
    def __init__(self, data, fail=()):
        self._data = data; self._fail = set(fail)
    def series(self, sid, limit=None):
        if sid in self._fail:
            raise RuntimeError("boom")
        return self._data[sid]


def _rising(n=12, base=2.0): return pd.Series([base + i*0.05 for i in range(n)])
def _falling(n=12, base=5.0): return pd.Series([base - i*0.05 for i in range(n)])


def test_build_regime_assembles_families():
    fred = _FakeFred({
        "GDP": _rising(), "UNRATE": _falling(), "ICSA": _falling(),
        "DRCCLACBS": _rising(), "DRBLACBS": _rising(),
        "BAMLH0A0HYM2": pd.Series([2.0]*11 + [8.0]),   # latest high -> wide -> risk-off
        "NCBEILQ027S": pd.Series([100, 110, 120]), "GDP_LEVEL": pd.Series([90, 95, 100]),
    })
    cape = pd.Series([20]*11 + [40])   # latest high -> expensive
    ps = pd.Series([1.0]*11 + [3.0])
    r = build_regime(fred=fred, cape_series=cape, ps_series=ps)
    assert "valuation_score" in r and "cycle_score" in r
    assert r["combine"]["posture"] in (
        "Risk-On", "Risk-On but fragile", "Neutral", "Neutral-Cautious", "Cautious", "Defensive")
    assert any(row["key"] == "cape" and row["available"] for row in r["indicators"])


def test_failed_indicator_marked_unavailable_not_crash():
    fred = _FakeFred({"GDP": _rising(), "UNRATE": _falling(), "ICSA": _falling(),
                      "DRCCLACBS": _rising(), "DRBLACBS": _rising(),
                      "BAMLH0A0HYM2": pd.Series([2.0, 2.1]),
                      "NCBEILQ027S": pd.Series([100, 110]), },
                     fail=("DRCCLACBS",))
    # Patch multpl fetchers to simulate network/scrape failure (multpl down).
    # Without this, build_regime makes live network calls when cape_series=None.
    _raise = MultplError("down")
    with patch("scripts.macro_regime.fetch_cape", side_effect=_raise), \
         patch("scripts.macro_regime.fetch_price_to_sales", side_effect=_raise):
        r = build_regime(fred=fred, cape_series=None, ps_series=None)
    unavailable = [row for row in r["indicators"] if not row["available"]]
    assert any(row["key"] == "cc_delinq" for row in unavailable)
    assert any(row["key"] == "cape" for row in unavailable)
    assert r["unavailable_count"] >= 2   # card still built


def test_trailing_nan_in_level_pct_no_nan_value():
    """FIX 1 regression: fred level_pct series with a trailing NaN must not
    produce value=NaN in the result row (and must not report spurious RISK_ON
    due to all-False percentile comparisons)."""
    import math
    nan_spread = pd.Series([2.0, 2.1, 2.2, float("nan")])
    fred = _FakeFred({
        "GDP": _rising(), "UNRATE": _falling(), "ICSA": _falling(),
        "DRCCLACBS": _rising(), "DRBLACBS": _rising(),
        "BAMLH0A0HYM2": nan_spread,
        "NCBEILQ027S": pd.Series([100, 110, 120]),
    })
    r = build_regime(fred=fred, cape_series=pd.Series([20.0]*12),
                     ps_series=pd.Series([1.5]*12))
    hy_row = next(row for row in r["indicators"] if row["key"] == "hy_spread")
    if hy_row["available"]:
        # Must carry a finite value — no bare NaN
        assert math.isfinite(hy_row["value"]), (
            f"hy_spread value is NaN — trailing NaN was not dropped: {hy_row}"
        )
    # else: available=False is also acceptable (empty series after dropna)
