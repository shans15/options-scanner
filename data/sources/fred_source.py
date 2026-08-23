from __future__ import annotations
import os, json, time, hashlib, urllib.request, urllib.error
from pathlib import Path
import pandas as pd

_FRED_API = "https://api.stlouisfed.org/fred/series/observations"
_CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "macro"


class FredError(Exception):
    """FRED fetch/config error."""


def parse_fred_observations(payload: dict) -> pd.Series:
    dates, vals = [], []
    for o in payload.get("observations", []):
        v = o.get("value")
        if v in (None, ".", ""):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        dates.append(pd.Timestamp(o["date"]))
        vals.append(fv)
    return pd.Series(vals, index=pd.DatetimeIndex(dates)).sort_index()


class FredSource:
    def __init__(self, api_key=None, cache_dir=None, cache_ttl_seconds=21600,
                 session=None, clock=None):
        self._key = api_key if api_key is not None else os.getenv("FRED_KEY")
        self._cache_dir = cache_dir or _CACHE_DIR
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl = cache_ttl_seconds
        self._session = session
        self._clock = clock or time.time

    def _get(self, url: str) -> dict:
        if self._session is not None:
            return self._session.get(url)
        req = urllib.request.Request(url, headers={"User-Agent": "options-scanner"})
        for attempt in range(3):
            try:
                return json.load(urllib.request.urlopen(req, timeout=30))
            except (urllib.error.URLError, ValueError, TimeoutError) as exc:
                if attempt == 2:
                    raise FredError(f"FRED fetch failed: {exc}")
                time.sleep(1.5 * (attempt + 1))
        raise FredError("FRED fetch failed")

    def _fetch(self, series_id: str, limit):
        if not self._key:
            raise FredError("FRED_KEY not set")
        order = "desc" if limit else "asc"
        url = (f"{_FRED_API}?series_id={series_id}&api_key={self._key}"
               f"&file_type=json&sort_order={order}")
        if limit:
            url += f"&limit={limit}"
        ck = hashlib.sha1(f"{series_id}|{limit}".encode()).hexdigest()
        cf = self._cache_dir / f"fred_{ck}.json"
        if cf.exists():
            try:
                blob = json.loads(cf.read_text())
                if self._clock() - blob.get("_at", 0) < self._ttl:
                    return blob["payload"]
            except (ValueError, OSError):
                pass
        payload = self._get(url)
        cf.write_text(json.dumps({"_at": self._clock(), "payload": payload}))
        return payload

    def series(self, series_id: str, limit=None) -> pd.Series:
        s = parse_fred_observations(self._fetch(series_id, limit))
        return s.sort_index()

    def latest(self, series_id: str):
        s = self.series(series_id, limit=1)
        if s.empty:
            raise FredError(f"no data for {series_id}")
        return (s.index[-1].strftime("%Y-%m-%d"), float(s.iloc[-1]))
