"""VIX daily history tests — mocked yahooquery."""
from __future__ import annotations
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data.sources.vix_history import fetch_vix_daily, load_or_fetch_vix_daily


def _yq_response():
    idx = pd.date_range('2026-06-01', periods=30, freq='D', tz='UTC')
    df = pd.DataFrame({'close': [15.0 + 0.1*i for i in range(30)]}, index=idx)
    df.index = pd.MultiIndex.from_arrays([['^VIX']*30, df.index], names=['symbol', 'date'])
    return df


def test_fetch_vix_daily_returns_close_series():
    with patch('yahooquery.Ticker') as MockT:
        yq = MagicMock()
        yq.history = MagicMock(return_value=_yq_response())
        MockT.return_value = yq
        s = fetch_vix_daily(days=30)
    assert isinstance(s, pd.Series)
    assert s.name == 'close'
    assert len(s) == 30


def test_fetch_vix_daily_raises_on_empty():
    with patch('yahooquery.Ticker') as MockT:
        yq = MagicMock()
        yq.history = MagicMock(return_value=pd.DataFrame())
        MockT.return_value = yq
        with pytest.raises(RuntimeError):
            fetch_vix_daily(days=30)


def test_load_or_fetch_vix_daily_caches(tmp_path):
    # Prime the cache with a small parquet
    from datetime import date
    p = tmp_path / f"vix_daily_{date.today().isoformat()}.parquet"
    idx = pd.date_range('2026-06-01', periods=5, freq='D', tz='UTC')
    pd.DataFrame({'close': [15.0]*5}, index=idx).to_parquet(p)

    with patch('data.sources.vix_history.fetch_vix_daily',
               side_effect=AssertionError('should not fetch when cached')):
        s = load_or_fetch_vix_daily(tmp_path, days=30)
    assert len(s) == 5
