"""Multi-day / swing mean-reversion scanner.

Sibling to domain.mr (intraday). Uses daily OHLCV bars with a 20-day
Bollinger Band stretch factor, RSI(14) on daily closes, and the shared
GEX regime factor.  A 50-day trend guard filters real breakouts.
"""
