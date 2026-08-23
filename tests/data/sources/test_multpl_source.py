import pytest
from data.sources.multpl_source import parse_multpl_table, fetch_cape, MultplError

_HTML = """
<table id="datatable"><tbody>
<tr><td>Aug 1, 2026</td><td>34.12</td></tr>
<tr><td>Jul 1, 2026</td><td>33.80</td></tr>
<tr><td class="left">Jun 1, 2026</td><td>1,234.5</td></tr>
</tbody></table>
"""


def test_parse_multpl_sorts_ascending_and_cleans():
    s = parse_multpl_table(_HTML)
    assert len(s) == 3
    assert str(s.index[0].date()) == "2026-06-01"   # ascending
    assert s.iloc[-1] == pytest.approx(34.12)        # latest = Aug
    assert s.iloc[0] == pytest.approx(1234.5)        # comma stripped


def test_parse_empty_returns_empty_series():
    assert len(parse_multpl_table("<html>no rows</html>")) == 0


class _S:
    def __init__(self, html): self._h = html
    def get(self, url): return self._h


def test_fetch_cape_via_session():
    s = fetch_cape(session=_S(_HTML))
    assert s.iloc[-1] == pytest.approx(34.12)


def test_fetch_raises_on_empty():
    with pytest.raises(MultplError):
        fetch_cape(session=_S("<html>nothing</html>"))


_HTML_ENTITY = """
<table id="datatable"><tbody>
<tr class="odd"> <td>Aug 21, 2026</td> <td> &#x2002; 41.96 </td> </tr>
<tr class="even"> <td>Jul 1, 2026</td> <td>&nbsp;39.50</td> </tr>
<tr> <td>Jun 1, 2026</td><td>1,234.5</td></tr>
</tbody></table>
"""


def test_parse_multpl_skips_html_entities_before_value():
    """Value cell with leading HTML entities (&#x2002;, &nbsp;) must parse correctly."""
    s = parse_multpl_table(_HTML_ENTITY)
    assert len(s) == 3
    assert str(s.index[-1].date()) == "2026-08-21"    # latest row (ascending sort)
    assert s.iloc[-1] == pytest.approx(41.96)          # &#x2002; entity stripped
    assert s.iloc[1] == pytest.approx(39.50)           # &nbsp; entity stripped
    assert s.iloc[0] == pytest.approx(1234.5)          # plain cell still works
