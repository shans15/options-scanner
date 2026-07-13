"""Historical intraday cache tests."""
from __future__ import annotations
from unittest.mock import MagicMock

import pandas as pd
import pytest

from data.sources.historical_intraday import (
    cache_path_for, load_or_fetch_history,
)


def test_cache_path_for_returns_expected_layout(tmp_path):
    p = cache_path_for(tmp_path, ticker='SPY', year_month='2026-07')
    assert str(p).endswith('SPY_2026-07.parquet')


def test_load_or_fetch_history_returns_cached_when_present(tmp_path):
    ticker = 'SPY'
    year_month = '2026-07'
    p = cache_path_for(tmp_path, ticker=ticker, year_month=year_month)
    df = pd.DataFrame({
        'open': [100.0], 'high': [101.0], 'low': [99.0],
        'close': [100.5], 'volume': [10_000],
    }, index=pd.date_range('2026-07-01 09:30', periods=1, freq='5min', tz='UTC'))
    df.to_parquet(p)

    fetcher = MagicMock(side_effect=AssertionError('should not be called'))
    result = load_or_fetch_history(
        cache_dir=tmp_path, ticker=ticker, year_month=year_month, fetcher=fetcher,
    )
    assert len(result) == 1
    fetcher.assert_not_called()


def test_load_or_fetch_history_calls_fetcher_and_persists(tmp_path):
    ticker = 'SPY'
    year_month = '2026-07'
    fake = pd.DataFrame({
        'open': [100.0], 'high': [101.0], 'low': [99.0],
        'close': [100.5], 'volume': [10_000],
    }, index=pd.date_range('2026-07-01 09:30', periods=1, freq='5min', tz='UTC'))
    fetcher = MagicMock(return_value=fake)

    result = load_or_fetch_history(
        cache_dir=tmp_path, ticker=ticker, year_month=year_month, fetcher=fetcher,
    )
    assert len(result) == 1
    fetcher.assert_called_once_with(ticker, year_month)
    # cache file should exist now
    assert cache_path_for(tmp_path, ticker, year_month).exists()
