from __future__ import annotations

_LONG_QUADS = {"LEADING", "IMPROVING"}
_SHORT_QUADS = {"LAGGING", "WEAKENING"}

# Broad theme groups: sectors in the same group are correlated enough that
# holding two of them is effectively one directional bet.
_THEME = {
    "XLK": "tech", "XLC": "tech", "XLY": "tech",       # growth/tech-beta cluster
    "XLF": "cyclical", "XLI": "cyclical", "XLB": "cyclical", "XLE": "energy",
    "XLP": "defensive", "XLV": "defensive", "XLU": "defensive", "XLRE": "rates",
}


def rank_sectors(rows) -> list:
    def key(r):
        s = r.get("rotation_score")
        return (0, -s) if s is not None else (1, 0.0)  # None sorts last
    return sorted(rows, key=key)


def pick_long_sectors(ranked, n: int = 2) -> list:
    longs = [r for r in ranked if r.get("quadrant") in _LONG_QUADS
             and r.get("rotation_score") is not None]
    return longs[:n]


def pick_short_sectors(ranked, n: int = 2) -> list:
    shorts = [r for r in ranked if r.get("quadrant") in _SHORT_QUADS
              and r.get("rotation_score") is not None]
    shorts.sort(key=lambda r: r["rotation_score"])   # most negative first
    return shorts[:n]


def correlation_flag(long_keys) -> str | None:
    if len(long_keys) < 2:
        return None
    if len(set(long_keys)) == 1:
        return f"both longs are {long_keys[0]} — that's one position, not two"
    themes = {_THEME.get(k) for k in long_keys}
    if len(themes) == 1 and None not in themes:
        theme = next(iter(themes))
        return f"longs cluster in the '{theme}' theme — correlated, size as one bet"
    return None
