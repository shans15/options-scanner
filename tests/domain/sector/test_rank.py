from domain.sector.rank import (
    rank_sectors, pick_long_sectors, pick_short_sectors, correlation_flag,
)


def _row(key, quad, score):
    return {"key": key, "quadrant": quad, "rotation_score": score}


def test_rank_sorts_desc_none_last():
    rows = [_row("A", "LAGGING", -5), _row("B", "LEADING", 12), _row("C", "IMPROVING", None)]
    ranked = rank_sectors(rows)
    assert [r["key"] for r in ranked] == ["B", "A", "C"]  # None last


def test_pick_long_and_short():
    rows = [
        _row("XLK", "LEADING", 15), _row("XLE", "IMPROVING", 6),
        _row("XLU", "LAGGING", -12), _row("XLP", "WEAKENING", -3),
        _row("XLV", "LAGGING", None),
    ]
    ranked = rank_sectors(rows)
    longs = pick_long_sectors(ranked, n=2)
    assert [r["key"] for r in longs] == ["XLK", "XLE"]
    shorts = pick_short_sectors(ranked, n=2)
    assert [r["key"] for r in shorts] == ["XLU", "XLP"]  # most negative first


def test_correlation_flag():
    assert correlation_flag(["XLK", "XLK"]) is not None       # same sector twice
    assert correlation_flag(["XLK", "XLC"]) is not None        # both tech-ish theme
    assert correlation_flag(["XLK", "XLE"]) is None            # distinct themes
    assert correlation_flag(["XLK"]) is None                   # single
