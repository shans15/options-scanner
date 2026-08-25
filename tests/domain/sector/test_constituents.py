from domain.sector.constituents import (
    BENCHMARK, SECTORS, sector_for, all_drill_tickers, etf_tickers,
)


def test_registry_shape():
    assert BENCHMARK == "SPY"
    assert len(SECTORS) == 11
    keys = {s["key"] for s in SECTORS}
    assert {"XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLB", "XLU", "XLRE", "XLC"} == keys
    for s in SECTORS:
        assert s["label"] and isinstance(s["tickers"], list)
        assert 10 <= len(s["tickers"]) <= 15
        assert len(set(s["tickers"])) == len(s["tickers"])   # no dupes within a sector


def test_sector_for_reverse_lookup():
    assert sector_for("NVDA") == "XLK"
    assert sector_for("nvda") == "XLK"       # case-insensitive
    assert sector_for("XOM") == "XLE"
    assert sector_for("ZZZZ") is None


def test_etf_and_drill_tickers():
    assert set(etf_tickers()) == {s["key"] for s in SECTORS}
    drill = all_drill_tickers()
    assert "NVDA" in drill and "XOM" in drill
    assert len(drill) == len(set(drill))     # deduped across sectors
