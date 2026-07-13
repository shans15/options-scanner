"""Parquet-cached historical intraday bars, keyed by (ticker, year-month)."""
from __future__ import annotations
from pathlib import Path
from typing import Callable

import pandas as pd


def cache_path_for(cache_dir, ticker: str, year_month: str) -> Path:
    """Return the parquet path for a (ticker, year-month) pair.
    year_month is 'YYYY-MM'. cache_dir may be a Path or str."""
    return Path(cache_dir) / f"{ticker.upper()}_{year_month}.parquet"


def load_or_fetch_history(
    cache_dir,
    ticker: str,
    year_month: str,
    fetcher,
) -> pd.DataFrame:
    """Return DataFrame of 5-min bars for the (ticker, year_month) pair.

    If a cache file exists, read it. Otherwise call fetcher(ticker, year_month),
    persist to Parquet, and return.
    """
    p = cache_path_for(cache_dir, ticker, year_month)
    if p.exists():
        return pd.read_parquet(p)
    df = fetcher(ticker, year_month)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    return df
