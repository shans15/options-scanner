"""Intraday 5-min bar fetcher — Schwab primary, yahooquery fallback.

Returns a lowercase-column OHLCV DataFrame indexed by datetime, matching
the shape expected by domain/mr/vwap.py and domain/mr/rsi.py.
"""
from __future__ import annotations
import logging
from datetime import datetime, timezone

import pandas as pd


log = logging.getLogger(__name__)


class _NoDataError(RuntimeError):
    """Raised when a source returns no bars (distinct from a network/auth error)."""


def _schwab_params_for_intraday_5m(ticker: str) -> dict:
    """Query params: today's regular-session 5-min bars."""
    return {
        'symbol': ticker,
        'periodType': 'day',
        'period': 1,
        'frequencyType': 'minute',
        'frequency': 5,
        'needExtendedHoursData': 'false',
    }


def _candles_to_df(candles: list) -> pd.DataFrame:
    """Convert Schwab candles to lowercase OHLCV DataFrame indexed by datetime."""
    rows = []
    idx = []
    for c in candles:
        ts = datetime.fromtimestamp(c['datetime'] / 1000.0, tz=timezone.utc)
        idx.append(ts)
        rows.append({
            'open': float(c['open']),
            'high': float(c['high']),
            'low':  float(c['low']),
            'close': float(c['close']),
            'volume': int(c['volume']),
        })
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
    return df


def _fetch_from_schwab(schwab, ticker: str) -> pd.DataFrame:
    params = _schwab_params_for_intraday_5m(ticker)
    payload = schwab._request('/pricehistory', params=params)
    candles = payload.get('candles') or []
    if not candles:
        raise _NoDataError(f'no candles returned for {ticker}')
    return _candles_to_df(candles)


def _fetch_from_yahooquery(ticker: str) -> pd.DataFrame:
    """Fallback: yahooquery intraday history."""
    from yahooquery import Ticker
    yq = Ticker(ticker)
    hist = yq.history(period='1d', interval='5m')
    if hist is None or hist.empty:
        raise RuntimeError(f'yahooquery returned no bars for {ticker}')
    # Normalise columns to lowercase & keep only OHLCV
    df = hist.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].copy()
    # yahooquery multi-indexes by symbol; drop that level if present
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(ticker, level=0) if ticker in df.index.get_level_values(0) else df.droplevel(0)
    return df


def fetch_intraday_bars_5m(schwab, ticker: str) -> pd.DataFrame:
    """Fetch today's 5-min OHLCV bars. Tries Schwab first; on any error,
    falls back to yahooquery. Raises RuntimeError if neither yields data."""
    try:
        return _fetch_from_schwab(schwab, ticker)
    except _NoDataError:
        raise
    except Exception as exc:
        log.warning('schwab intraday fetch failed for %s: %s — falling back to yahooquery',
                    ticker, exc)
        return _fetch_from_yahooquery(ticker)
