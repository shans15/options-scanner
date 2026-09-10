from domain.scan.universe import RVOL_UNIVERSE


def test_universe_reasonable_and_clean():
    assert 40 <= len(RVOL_UNIVERSE) <= 80
    assert len(RVOL_UNIVERSE) == len(set(RVOL_UNIVERSE))     # deduped
    for bad in ("$SPX", "SPXW", "XSP", "$NDX", "$VIX"):
        assert bad not in RVOL_UNIVERSE                       # no index/no-volume
    for good in ("MU", "HOOD", "NVDA", "SPY", "QQQ"):
        assert good in RVOL_UNIVERSE
