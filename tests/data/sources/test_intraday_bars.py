"""Intraday bars data-source tests — mocked network only."""
from __future__ import annotations
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data.sources.intraday_bars import fetch_intraday_bars_5m


def _schwab_pricehistory_response(count: int) -> dict:
    """Minimal schwab pricehistory JSON: {'candles': [...], 'symbol': 'SPY'}."""
    epoch = int(datetime(2026, 7, 12, 13, 30, tzinfo=timezone.utc).timestamp() * 1000)
    candles = []
    for i in range(count):
        candles.append({
            'datetime': epoch + i * 5 * 60_000,
            'open': 100.0 + i * 0.1,
            'high': 100.5 + i * 0.1,
            'low':  99.5 + i * 0.1,
            'close': 100.2 + i * 0.1,
            'volume': 10_000 + i * 100,
        })
    return {'symbol': 'SPY', 'candles': candles}


def test_fetch_intraday_bars_5m_returns_ohlcv_dataframe_indexed_by_datetime():
    schwab = MagicMock()
    schwab._request = MagicMock(return_value=_schwab_pricehistory_response(78))
    df = fetch_intraday_bars_5m(schwab, 'SPY')
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ['open', 'high', 'low', 'close', 'volume']
    assert len(df) == 78
    assert isinstance(df.index, pd.DatetimeIndex)


def test_fetch_intraday_bars_5m_calls_pricehistory_endpoint():
    schwab = MagicMock()
    schwab._request = MagicMock(return_value=_schwab_pricehistory_response(1))
    fetch_intraday_bars_5m(schwab, 'SPY')
    schwab._request.assert_called_once()
    path = schwab._request.call_args[0][0]
    assert 'pricehistory' in path
    params = schwab._request.call_args[1].get('params') or schwab._request.call_args[0][1]
    assert params.get('symbol') == 'SPY'
    assert params.get('periodType') == 'day'
    assert params.get('frequencyType') == 'minute'
    assert params.get('frequency') == 5


def test_fetch_intraday_bars_5m_raises_on_empty_response():
    schwab = MagicMock()
    schwab._request = MagicMock(return_value={'symbol': 'SPY', 'candles': []})
    with pytest.raises(RuntimeError, match='no candles'):
        fetch_intraday_bars_5m(schwab, 'SPY')


def test_fetch_intraday_bars_5m_falls_back_to_yahooquery_on_schwab_failure():
    """When Schwab errors, wrapper falls back to yahooquery."""
    schwab = MagicMock()
    schwab._request = MagicMock(side_effect=RuntimeError('rate limited'))

    fake_df = pd.DataFrame({
        'open': [100.0], 'high': [100.5], 'low': [99.5], 'close': [100.2],
        'volume': [10_000],
    }, index=pd.date_range('2026-07-12 09:30', periods=1, freq='5min', tz='US/Eastern'))

    with patch('data.sources.intraday_bars._fetch_from_yahooquery', return_value=fake_df) as m:
        df = fetch_intraday_bars_5m(schwab, 'SPY')
    m.assert_called_once_with('SPY')
    assert len(df) == 1


def test_fetch_intraday_history_5m_chunks_into_10day_windows():
    """Schwab minute pricehistory requires periodType='day' with max period=10.
    For 90 days we expect 9 chunked calls covering 10 days each."""
    schwab = MagicMock()
    schwab._request = MagicMock(return_value=_schwab_pricehistory_response(78))
    from data.sources.intraday_bars import fetch_intraday_history_5m
    fetch_intraday_history_5m(schwab, 'SPY', days=90)
    # 90 days / 10 per chunk = 9 chunked calls
    assert schwab._request.call_count == 9
    # Verify the first call's params
    first_call = schwab._request.call_args_list[0]
    params = first_call.kwargs.get('params') or first_call.args[1]
    assert params['symbol'] == 'SPY'
    assert params['periodType'] == 'day'
    assert params['frequencyType'] == 'minute'
    assert params['frequency'] == 5
    assert 'startDate' in params
    assert 'endDate' in params
    # Each chunk spans ~10 days
    span_ms = params['endDate'] - params['startDate']
    span_days = span_ms / (1000 * 60 * 60 * 24)
    assert 9.5 <= span_days <= 10.5


def test_fetch_intraday_history_5m_raises_on_empty():
    from data.sources.intraday_bars import fetch_intraday_history_5m
    schwab = MagicMock()
    schwab._request = MagicMock(return_value={'symbol': 'SPY', 'candles': []})
    with pytest.raises(RuntimeError):
        fetch_intraday_history_5m(schwab, 'SPY', days=90)


def test_fetch_intraday_history_5m_with_fallback_returns_empty_df_on_total_failure():
    from data.sources.intraday_bars import fetch_intraday_history_5m_with_fallback
    schwab = MagicMock()
    schwab._request = MagicMock(side_effect=RuntimeError('schwab down'))
    with patch('data.sources.intraday_bars._fetch_history_from_yahooquery',
               side_effect=RuntimeError('yahoo down')):
        df = fetch_intraday_history_5m_with_fallback(schwab, 'SPY', days=90)
    assert df.empty
