from __future__ import annotations

BENCHMARK = "SPY"

# ~15 largest liquid, optionable constituents per SPDR (curated, maintained).
SECTORS = [
    {"key": "XLK", "label": "Technology", "tickers": [
        "AAPL", "MSFT", "NVDA", "AVGO", "AMD", "CRM", "ORCL", "CSCO",
        "ACN", "ADBE", "QCOM", "TXN", "AMAT", "MU", "INTC"]},
    {"key": "XLC", "label": "Communication Services", "tickers": [
        "META", "GOOGL", "NFLX", "DIS", "TMUS", "VZ", "T", "CMCSA",
        "CHTR", "EA", "WBD", "TTWO", "OMC", "LYV", "NWSA"]},
    {"key": "XLY", "label": "Consumer Discretionary", "tickers": [
        "AMZN", "TSLA", "HD", "MCD", "LOW", "NKE", "SBUX", "BKNG",
        "TJX", "CMG", "ORLY", "MAR", "GM", "F", "ABNB"]},
    {"key": "XLP", "label": "Consumer Staples", "tickers": [
        "PG", "COST", "WMT", "KO", "PEP", "PM", "MO", "MDLZ",
        "CL", "TGT", "KMB", "GIS", "KHC", "STZ", "KR"]},
    {"key": "XLE", "label": "Energy", "tickers": [
        "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "WMB",
        "OXY", "VLO", "HES", "DVN", "HAL", "KMI", "BKR"]},
    {"key": "XLF", "label": "Financials", "tickers": [
        "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "SPGI",
        "AXP", "C", "SCHW", "BLK", "CB", "PNC", "BRK.B"]},
    {"key": "XLV", "label": "Health Care", "tickers": [
        "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR",
        "PFE", "AMGN", "ISRG", "BMY", "GILD", "CVS", "MDT"]},
    {"key": "XLI", "label": "Industrials", "tickers": [
        "GE", "CAT", "RTX", "HON", "UNP", "BA", "DE", "LMT",
        "UPS", "ETN", "GD", "MMM", "EMR", "FDX", "NOC"]},
    {"key": "XLB", "label": "Materials", "tickers": [
        "LIN", "SHW", "FCX", "ECL", "APD", "NEM", "NUE", "DOW",
        "DD", "VMC", "MLM", "PPG", "CTVA", "ALB", "CF"]},
    {"key": "XLU", "label": "Utilities", "tickers": [
        "NEE", "SO", "DUK", "CEG", "VST", "AEP", "D", "EXC",
        "SRE", "XEL", "ED", "PEG", "PCG", "EIX", "WEC"]},
    {"key": "XLRE", "label": "Real Estate", "tickers": [
        "PLD", "AMT", "EQIX", "WELL", "SPG", "PSA", "O", "CCI",
        "DLR", "CBRE", "VICI", "EXR", "AVB", "IRM", "SBAC"]},
]

_REVERSE = {t.upper(): s["key"] for s in SECTORS for t in s["tickers"]}


def sector_for(ticker: str) -> str | None:
    return _REVERSE.get((ticker or "").upper())


def etf_tickers() -> list[str]:
    return [s["key"] for s in SECTORS]


def all_drill_tickers() -> list[str]:
    seen: dict[str, None] = {}
    for s in SECTORS:
        for t in s["tickers"]:
            seen.setdefault(t, None)
    return list(seen.keys())
