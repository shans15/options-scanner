"""Daily VIX close history via yahooquery."""
from __future__ import annotations
from pathlib import Path

import pandas as pd


def fetch_vix_daily(days: int = 120) -> pd.Series:
    """Return daily VIX close for the last `days` calendar days.
    Uses yahooquery '^VIX'. Index is DatetimeIndex (UTC). Series name 'close'.
    Raises RuntimeError on total failure."""
    from yahooquery import Ticker
    yq = Ticker('^VIX')
    hist = yq.history(period=f'{days}d', interval='1d')
    if hist is None or hist.empty:
        raise RuntimeError('yahooquery returned no VIX data')
    df = hist.rename(columns=str.lower)
    if isinstance(df.index, pd.MultiIndex):
        # yahooquery multi-indexes by symbol; drop that level
        df = df.xs('^VIX', level=0) if '^VIX' in df.index.get_level_values(0) else df.droplevel(0)
    if 'close' not in df.columns:
        raise RuntimeError(f'unexpected VIX columns: {list(df.columns)}')
    s = df['close'].dropna()
    s.name = 'close'
    # Normalize to tz-aware UTC so downstream tz-aware comparisons work.
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is None:
        idx = idx.tz_localize('UTC')
    else:
        idx = idx.tz_convert('UTC')
    s.index = idx
    return s


def load_or_fetch_vix_daily(cache_dir, days: int = 120) -> pd.Series:
    """Parquet-cached wrapper. Cache path: <cache_dir>/vix_daily_<today>.parquet.
    Returns the same series shape as fetch_vix_daily."""
    from datetime import date
    p = Path(cache_dir) / f"vix_daily_{date.today().isoformat()}.parquet"
    if p.exists():
        return pd.read_parquet(p)['close']
    s = fetch_vix_daily(days=days)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(p)
    return s
