from __future__ import annotations

# source: "fred:<ID>" | "multpl:cape" | "multpl:ps" | "derived:buffett"
INDICATORS = [
    {"key": "buffett",      "label": "Buffett Indicator", "family": "VALUATION",
     "source": "derived:buffett",       "signal_kind": "level_pct", "polarity": "high_risk_off"},
    {"key": "cape",         "label": "CAPE (Shiller)",    "family": "VALUATION",
     "source": "multpl:cape",           "signal_kind": "level_pct", "polarity": "high_risk_off"},
    {"key": "ps",           "label": "S&P avg P/S",       "family": "VALUATION",
     "source": "multpl:ps",             "signal_kind": "level_pct", "polarity": "high_risk_off"},
    {"key": "gdp_growth",   "label": "GDP (YoY)",         "family": "CYCLE",
     "source": "fred:GDP",              "signal_kind": "trend",     "polarity": "high_risk_on"},
    {"key": "unemployment", "label": "Unemployment",      "family": "CYCLE",
     "source": "fred:UNRATE",           "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "claims",       "label": "Jobless claims",    "family": "CYCLE",
     "source": "fred:ICSA",             "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "cc_delinq",    "label": "Credit-card delinq","family": "CYCLE",
     "source": "fred:DRCCLACBS",        "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "loan_delinq",  "label": "Business-loan delinq","family": "CYCLE",
     "source": "fred:DRBLACBS",         "signal_kind": "trend",     "polarity": "high_risk_off"},
    {"key": "hy_spread",    "label": "HY credit spread",  "family": "CYCLE",
     "source": "fred:BAMLH0A0HYM2",     "signal_kind": "level_pct", "polarity": "high_risk_off"},
]
