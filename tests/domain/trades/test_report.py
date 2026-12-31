from domain.trades.report import render_report


def _trade(sym, pnl, adv, proc, out, regime="NEUTRAL"):
    return {
        "symbol": sym, "pnl": pnl,
        "sentiment": {"regime": regime, "vix_level": "NORMAL",
                      "instrument_trend": "UP", "instrument_rsi": "NEUTRAL",
                      "resolution": "intraday"},
        "advisability": adv,
        "process": {"score": proc, "letter": "B" if proc and proc >= 80 else "F"},
        "outcome": {"score": out, "letter": "A" if out >= 90 else "F"},
        "flags": {"revenge": False, "added_to_loser": False},
    }


def test_report_has_sections_and_all_trades():
    summary = {"n": 2, "wins": 1, "losses": 1, "gross_pnl": -100.0,
               "win_rate": 0.5, "profit_factor": 0.5, "expectancy": -50.0}
    scored = [_trade("AAA", 100, 85.0, 82.0, 95.0),
              _trade("BBB", -200, 40.0, 45.0, 10.0)]
    md = render_report(summary, scored, n_deep=1)
    assert "# Trade Scoring Report" in md
    assert "AAA" in md and "BBB" in md          # every trade listed
    assert "Process" in md and "Outcome" in md
    assert "Deep dives" in md
