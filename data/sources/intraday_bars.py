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


def fetch_intraday_history_5m(
    schwab,
    ticker: str,
    days: int = 90,
) -> pd.DataFrame:
    """Fetch up to `days` calendar days of 5-min OHLCV bars from Schwab.

    Schwab's pricehistory with frequencyType=minute REQUIRES periodType=day
    and only allows period in {1,2,3,4,5,10}. To cover more than 10 days,
    we chunk into 10-day windows with explicit startDate/endDate epoch-ms.

    Returns lowercase OHLCV DataFrame indexed by tz-aware UTC DatetimeIndex.
    Raises RuntimeError with diagnostic message on total failure.
    """
    end_ms_now = int(datetime.now(timezone.utc).timestamp() * 1000)
    chunk_days = 10
    day_ms = 24 * 60 * 60 * 1000
    all_dfs: list[pd.DataFrame] = []
    end_ms = end_ms_now
    remaining = days
    while remaining > 0:
        span = min(chunk_days, remaining)
        start_ms = end_ms - span * day_ms
        params = {
            'symbol': ticker,
            'periodType': 'day',
            'frequencyType': 'minute',
            'frequency': 5,
            'startDate': start_ms,
            'endDate': end_ms,
            'needExtendedHoursData': 'false',
        }
        try:
            payload = schwab._request('/pricehistory', params=params)
        except Exception as exc:
            raise RuntimeError(f'Schwab pricehistory chunk failed for {ticker}: {exc}') from exc
        candles = payload.get('candles') or []
        if candles:
            all_dfs.append(_candles_to_df(candles))
        # advance to the previous window
        end_ms = start_ms
        remaining -= span
    if not all_dfs:
        raise RuntimeError(
            f'fetch_intraday_history_5m: no candles across any chunk for {ticker} (days={days})'
        )
    combined = pd.concat(all_dfs).sort_index()
    # de-duplicate any overlap at chunk boundaries
    combined = combined[~combined.index.duplicated(keep='first')]
    return combined


def _fetch_history_from_yahooquery(ticker: str, days: int = 60) -> pd.DataFrame:
    """yahooquery fallback for multi-day history (caps at ~60 days for 5-min bars).

    Returns a tz-aware UTC DatetimeIndex so downstream tz-comparison never fails.
    """
    from yahooquery import Ticker
    period = f'{min(days, 60)}d'
    yq = Ticker(ticker)
    hist = yq.history(period=period, interval='5m')
    if hist is None or hist.empty:
        raise RuntimeError(f'yahooquery returned no bars for {ticker}')
    df = hist.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].copy()
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(ticker, level=0) if ticker in df.index.get_level_values(0) else df.droplevel(0)
    # yahooquery intraday index is tz-naive US/Eastern; localize then convert to UTC.
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        try:
            idx = idx.tz_localize('US/Eastern', ambiguous='NaT', nonexistent='shift_forward')
        except Exception:
            idx = idx.tz_localize('UTC')
    df.index = idx.tz_convert('UTC')
    # drop any NaT rows introduced by ambiguous/nonexistent localization
    df = df[~df.index.isna()]
    return df


def fetch_intraday_history_5m_with_fallback(schwab, ticker: str, days: int = 90) -> pd.DataFrame:
    """Try Schwab first; if it fails, fall back to yahooquery `period='60d', interval='5m'`
    (yahooquery caps at ~60 days). Never raises — returns empty DataFrame on total failure."""
    try:
        return fetch_intraday_history_5m(schwab, ticker, days=days)
    except Exception as exc:
        log.warning(
            'Schwab history fetch failed for %s: %s — falling back to yahooquery', ticker, exc
        )
    try:
        return _fetch_history_from_yahooquery(ticker, days=days)
    except Exception as exc:
        log.error('yahooquery history fetch also failed for %s: %s — returning empty df', ticker, exc)
    return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
