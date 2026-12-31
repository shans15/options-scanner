from __future__ import annotations
import re, urllib.request, urllib.error
import pandas as pd

_CAPE_URL = "https://www.multpl.com/shiller-pe/table/by-month"
_PS_URL = "https://www.multpl.com/s-p-500-price-to-sales/table/by-quarter"
_ROW = re.compile(
    r"<td[^>]*>\s*([A-Za-z]{3,9}\s+\d{1,2},\s*\d{4})\s*</td>\s*<td[^>]*>(?:&#?\w+;|[\s ])*([-\d.,]+)",
    re.I)


class MultplError(Exception):
    """multpl scrape/parse error."""


def parse_multpl_table(html: str) -> pd.Series:
    dates, vals = [], []
    for d, v in _ROW.findall(html or ""):
        try:
            dates.append(pd.Timestamp(d))
            vals.append(float(v.replace(",", "").rstrip(".")))
        except (ValueError, TypeError):
            continue
    return pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()


def _fetch(url: str, session) -> pd.Series:
    if session is not None:
        html = session.get(url)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 options-scanner"})
        try:
            html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError) as exc:
            raise MultplError(f"multpl fetch failed: {exc}")
    s = parse_multpl_table(html)
    if s.empty:
        raise MultplError(f"multpl returned no rows for {url}")
    return s


def fetch_cape(session=None) -> pd.Series:
    return _fetch(_CAPE_URL, session)


def fetch_price_to_sales(session=None) -> pd.Series:
    return _fetch(_PS_URL, session)
