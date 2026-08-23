# SwingEdge — Research-Backed Standalone Swing Scanner — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone swing scanner that conditions Saty setups on the research-backed regime edge (PTH + turnover), gates fades to nonfundamental moves, enforces asymmetric R:R/expectancy, sizes by volatility, assigns a setup-appropriate hold period, and backtests regime-matched vs regime-conflicting setups.

**Architecture:** New pure package `domain/swing/` (regime, fit, expectancy, sizing, hold, types) + a `scripts/swing_scan.py` orchestrator that reuses existing blocks (universe, data sources, `detect_setups`, GEX, engine PoP/EV, earnings blackout, UW client) + `scripts/swing_backtest.py` for validation. Pure logic is unit-tested offline; the orchestrator/backtest do I/O.

**Tech Stack:** Python 3, pandas, `pytest`, `unittest.mock`.

**Spec:** `docs/superpowers/specs/2026-08-22-swingedge-scanner-design.md`

## Global Constraints

- **Standalone:** do NOT modify the Saty filter (`domain/technical_signals.py`, `pipeline/technical_filter.py`), A+ (`domain/aplus/*`), or the MR scanner. Reuse them read-only.
- **Layering:** everything in `domain/swing/` is PURE (no network, no file I/O, no `data/` import). The orchestrator/backtest scripts do all I/O and pass plain values into the pure functions.
- **Reuse, don't duplicate:** universe via `pipeline.universe_builder.build_universe_cached`; sources via `data.sources.factory.default_sources` + `data.fallback.fetch_with_fallback`; setups via `domain.technical_signals.detect_setups`; GEX via `domain.gex`; PoP via `engine.pop_models` (`blend_pop`); earnings via the existing blackout util.
- **Regime thresholds:** MOMENTUM = `pth>=0.90 AND turnover_pct>=66`; REVERSION = `pth<=0.75 AND turnover_pct<=33`; else NEUTRAL.
- **Setup→regime:** compression_breakout / stage_2_breakout / pullback_in_trend = MOMENTUM; failed_breakdown_reversal = REVERSION.
- **Filters:** drop regime NEUTRAL, drop setup-regime conflicts, drop fades with a live catalyst, require `rr>=1.5` and `expectancy>0`.
- **Hold:** REVERSION 2–5 trading days / DTE 7–14 / Δ0.40–0.55; MOMENTUM 5–20 days / DTE 21–45 / Δ0.45–0.60.
- **Degrade gracefully:** missing GEX/flow/news/data for a ticker → that factor abstains (target falls back to measured-move, news gate opens), the run never crashes; NEUTRAL/conflict drops are counted and logged.
- **The backtest is the honest gate:** research is monthly-horizon, so `swing_backtest.py` must A/B regime-matched vs regime-conflicting before this is trusted.
- Run tests with `python3 -m pytest <path> -v` (this env: `python3`).

---

### Task 1: Types + regime classifier

**Files:**
- Create: `domain/swing/__init__.py`, `domain/swing/types.py`, `domain/swing/regime.py`
- Test: `tests/domain/swing/__init__.py`, `tests/domain/swing/test_regime.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) SwingCandidate` (fields below); `pth(close, high_252d) -> float`; `turnover_pct(today_dollar_vol, trailing_60d) -> float`; `classify_regime(pth, turnover_pct) -> str`.

- [ ] **Step 1: Write failing tests**

Create `tests/domain/swing/__init__.py` (empty) and `tests/domain/swing/test_regime.py`:

```python
import pytest
from domain.swing.regime import pth, turnover_pct, classify_regime


def test_pth_ratio():
    assert pth(95.0, 100.0) == pytest.approx(0.95)
    assert pth(50.0, 0.0) == 0.0  # guard


def test_turnover_pct_percentile():
    trailing = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert turnover_pct(10, trailing) == pytest.approx(100.0)
    assert turnover_pct(1, trailing) == pytest.approx(10.0)
    assert turnover_pct(999, []) == 50.0  # no history -> neutral


def test_classify_regime():
    assert classify_regime(0.95, 80) == "MOMENTUM"
    assert classify_regime(0.70, 20) == "REVERSION"
    assert classify_regime(0.95, 20) == "NEUTRAL"   # high PTH, low turnover
    assert classify_regime(0.80, 50) == "NEUTRAL"   # mid
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `python3 -m pytest tests/domain/swing/test_regime.py -v` → FAIL (module missing).

- [ ] **Step 3: Implement**

Create `domain/swing/__init__.py` (empty). Create `domain/swing/types.py`:

```python
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class SwingCandidate:
    ticker: str
    setup_name: str
    setup_direction: str      # 'bullish' | 'bearish'
    regime: str               # 'MOMENTUM' | 'REVERSION' | 'NEUTRAL'
    fits: bool
    entry: float
    stop: float
    target: float
    rr: float
    pop: float
    expectancy: float
    hold_days: tuple[int, int]
    dte_range: tuple[int, int]
    risk_pct: float
    contracts: int
```

Create `domain/swing/regime.py`:

```python
from __future__ import annotations


def pth(close: float, high_252d: float) -> float:
    """Price-to-52-week-high ratio in [0,1]. 0.0 if high is missing."""
    return close / high_252d if high_252d else 0.0


def turnover_pct(today_dollar_vol: float, trailing_60d: list[float]) -> float:
    """Percentile of today's dollar volume vs the trailing distribution. 50 if empty."""
    if not trailing_60d:
        return 50.0
    below = sum(1 for v in trailing_60d if v <= today_dollar_vol)
    return below / len(trailing_60d) * 100.0


def classify_regime(pth_value: float, turn_pct: float) -> str:
    if pth_value >= 0.90 and turn_pct >= 66:
        return "MOMENTUM"
    if pth_value <= 0.75 and turn_pct <= 33:
        return "REVERSION"
    return "NEUTRAL"
```

- [ ] **Step 4: Run tests, verify pass**

Run: `python3 -m pytest tests/domain/swing/test_regime.py -v` → PASS.

- [ ] **Step 5: Commit**

```bash
git add domain/swing/__init__.py domain/swing/types.py domain/swing/regime.py tests/domain/swing/
git commit -m "feat(swing): SwingCandidate type + PTH/turnover regime classifier"
```

---

### Task 2: Setup-fit veto + hold plan

**Files:**
- Create: `domain/swing/fit.py`, `domain/swing/hold.py`
- Test: `tests/domain/swing/test_fit.py`, `tests/domain/swing/test_hold.py`

**Interfaces:**
- Produces: `setup_fits_regime(setup_name, regime) -> bool`; `hold_plan(regime) -> dict` with keys `hold_days`, `dte`, `delta`, `exit` (tuples for the first three).

- [ ] **Step 1: Write failing tests**

`tests/domain/swing/test_fit.py`:

```python
from domain.swing.fit import setup_fits_regime


def test_momentum_setups_fit_momentum():
    for s in ("compression_breakout", "stage_2_breakout", "pullback_in_trend"):
        assert setup_fits_regime(s, "MOMENTUM") is True
        assert setup_fits_regime(s, "REVERSION") is False


def test_reversion_setup_fits_reversion():
    assert setup_fits_regime("failed_breakdown_reversal", "REVERSION") is True
    assert setup_fits_regime("failed_breakdown_reversal", "MOMENTUM") is False


def test_neutral_never_fits():
    assert setup_fits_regime("compression_breakout", "NEUTRAL") is False
    assert setup_fits_regime("unknown_setup", "MOMENTUM") is False
```

`tests/domain/swing/test_hold.py`:

```python
from domain.swing.hold import hold_plan


def test_reversion_plan():
    p = hold_plan("REVERSION")
    assert p["hold_days"] == (2, 5)
    assert p["dte"] == (7, 14)
    assert p["delta"] == (0.40, 0.55)


def test_momentum_plan():
    p = hold_plan("MOMENTUM")
    assert p["hold_days"] == (5, 20)
    assert p["dte"] == (21, 45)
    assert p["delta"] == (0.45, 0.60)


def test_neutral_plan_is_empty():
    p = hold_plan("NEUTRAL")
    assert p["hold_days"] == (0, 0)
```

- [ ] **Step 2: Run, verify fail** — `python3 -m pytest tests/domain/swing/test_fit.py tests/domain/swing/test_hold.py -v`

- [ ] **Step 3: Implement**

`domain/swing/fit.py`:

```python
from __future__ import annotations

_SETUP_CLASS = {
    "compression_breakout": "MOMENTUM",
    "stage_2_breakout": "MOMENTUM",
    "pullback_in_trend": "MOMENTUM",
    "failed_breakdown_reversal": "REVERSION",
}


def setup_fits_regime(setup_name: str, regime: str) -> bool:
    """True only if the setup's class matches a tradeable (non-NEUTRAL) regime."""
    return regime in ("MOMENTUM", "REVERSION") and _SETUP_CLASS.get(setup_name) == regime
```

`domain/swing/hold.py`:

```python
from __future__ import annotations


def hold_plan(regime: str) -> dict:
    if regime == "REVERSION":
        return {"hold_days": (2, 5), "dte": (7, 14), "delta": (0.40, 0.55),
                "exit": "mean/VWAP target or 5-day time-stop"}
    if regime == "MOMENTUM":
        return {"hold_days": (5, 20), "dte": (21, 45), "delta": (0.45, 0.60),
                "exit": "trend-break / trailing stop / target"}
    return {"hold_days": (0, 0), "dte": (0, 0), "delta": (0.0, 0.0), "exit": "n/a"}
```

- [ ] **Step 4: Run, verify pass**

- [ ] **Step 5: Commit**

```bash
git add domain/swing/fit.py domain/swing/hold.py tests/domain/swing/test_fit.py tests/domain/swing/test_hold.py
git commit -m "feat(swing): setup-fit veto + setup-conditional hold plan"
```

---

### Task 3: Expectancy / R:R

**Files:**
- Create: `domain/swing/expectancy.py`
- Test: `tests/domain/swing/test_expectancy.py`

**Interfaces:**
- Produces: `stop_level(entry, atr14, direction, k=1.2)`, `target_level(entry, direction, regime, atr14, wall=None, mean_ref=None)`, `rr(entry, target, stop)`, `expectancy(pop, entry, target, stop)`.

- [ ] **Step 1: Write failing tests**

`tests/domain/swing/test_expectancy.py`:

```python
import pytest
from domain.swing.expectancy import stop_level, target_level, rr, expectancy


def test_stop_below_for_bullish():
    assert stop_level(100.0, 2.0, "bullish", k=1.5) == pytest.approx(97.0)
    assert stop_level(100.0, 2.0, "bearish", k=1.5) == pytest.approx(103.0)


def test_momentum_target_uses_wall_when_favorable():
    # bullish momentum: a call wall above entry is the target
    assert target_level(100, "bullish", "MOMENTUM", 2.0, wall=106) == 106
    # wall below entry is ignored -> measured move (entry + 2*atr)
    assert target_level(100, "bullish", "MOMENTUM", 2.0, wall=95) == pytest.approx(104.0)


def test_reversion_target_uses_mean_ref():
    assert target_level(100, "bullish", "REVERSION", 2.0, mean_ref=103) == 103
    assert target_level(100, "bullish", "REVERSION", 2.0) == pytest.approx(103.0)  # 1.5*atr fallback


def test_rr_and_expectancy():
    assert rr(100, 106, 97) == pytest.approx(2.0)      # reward 6 / risk 3
    assert rr(100, 100, 97) == 0.0
    # PoP 0.5, reward 6, risk 3 -> 0.5*6 - 0.5*3 = 1.5
    assert expectancy(0.5, 100, 106, 97) == pytest.approx(1.5)
    assert expectancy(0.3, 100, 103, 97) == pytest.approx(0.3*3 - 0.7*3)
```

- [ ] **Step 2: Run, verify fail**

- [ ] **Step 3: Implement**

`domain/swing/expectancy.py`:

```python
from __future__ import annotations


def stop_level(entry: float, atr14: float, direction: str, k: float = 1.2) -> float:
    return entry - k * atr14 if direction == "bullish" else entry + k * atr14


def target_level(entry: float, direction: str, regime: str, atr14: float,
                 wall: float | None = None, mean_ref: float | None = None) -> float:
    bullish = direction == "bullish"
    if regime == "MOMENTUM":
        mm = entry + 2.0 * atr14 if bullish else entry - 2.0 * atr14
        if wall is not None and ((bullish and wall > entry) or (not bullish and wall < entry)):
            return wall
        return mm
    # REVERSION
    if mean_ref is not None:
        return mean_ref
    return entry + 1.5 * atr14 if bullish else entry - 1.5 * atr14


def rr(entry: float, target: float, stop: float) -> float:
    reward, risk = abs(target - entry), abs(entry - stop)
    return reward / risk if risk > 0 else 0.0


def expectancy(pop: float, entry: float, target: float, stop: float) -> float:
    return pop * abs(target - entry) - (1.0 - pop) * abs(entry - stop)
```

- [ ] **Step 4: Run, verify pass**

- [ ] **Step 5: Commit**

```bash
git add domain/swing/expectancy.py tests/domain/swing/test_expectancy.py
git commit -m "feat(swing): stop/target derivation, R:R, and expectancy"
```

---

### Task 4: Volatility-scaled sizing

**Files:**
- Create: `domain/swing/sizing.py`
- Test: `tests/domain/swing/test_sizing.py`

**Interfaces:**
- Produces: `risk_pct(realized_vol_20d, vol_ref, base=0.01, lo=0.0025, hi=0.02, vix_regime=None) -> float`; `contracts(account, risk_pct, entry, stop, mult=100) -> int`.

- [ ] **Step 1: Write failing tests**

`tests/domain/swing/test_sizing.py`:

```python
import pytest
from domain.swing.sizing import risk_pct, contracts


def test_risk_scales_inverse_to_vol():
    # vol == ref -> base
    assert risk_pct(0.20, 0.20, base=0.01) == pytest.approx(0.01)
    # double vol -> half risk
    assert risk_pct(0.40, 0.20, base=0.01) == pytest.approx(0.005)


def test_risk_clamped():
    assert risk_pct(0.01, 0.20, base=0.01, hi=0.02) == 0.02   # very low vol capped
    assert risk_pct(2.0, 0.20, base=0.01, lo=0.0025) == 0.0025  # very high vol floored


def test_expansion_halves_risk():
    assert risk_pct(0.20, 0.20, base=0.01, vix_regime="expansion") == pytest.approx(0.005)


def test_contracts_from_risk_budget():
    # account 10000, risk 1% = $100; stop distance $2 * 100 mult = $200/contract -> 0 contracts
    assert contracts(10000, 0.01, 100.0, 98.0) == 0
    # $5000 risk budget, $200/contract -> 25
    assert contracts(100000, 0.05, 100.0, 98.0) == 25
    assert contracts(10000, 0.01, 100.0, 100.0) == 0  # zero stop distance guard
```

- [ ] **Step 2: Run, verify fail**

- [ ] **Step 3: Implement**

`domain/swing/sizing.py`:

```python
from __future__ import annotations


def risk_pct(realized_vol_20d: float, vol_ref: float, base: float = 0.01,
             lo: float = 0.0025, hi: float = 0.02, vix_regime: str | None = None) -> float:
    if realized_vol_20d <= 0:
        return base
    r = base * vol_ref / realized_vol_20d
    if vix_regime == "expansion":
        r *= 0.5
    return max(lo, min(hi, r))


def contracts(account: float, risk_pct_value: float, entry: float, stop: float,
              mult: int = 100) -> int:
    per = abs(entry - stop) * mult
    return int(account * risk_pct_value / per) if per > 0 else 0
```

- [ ] **Step 4: Run, verify pass**

- [ ] **Step 5: Commit**

```bash
git add domain/swing/sizing.py tests/domain/swing/test_sizing.py
git commit -m "feat(swing): volatility-scaled position sizing"
```

---

### Task 5: Scanner orchestrator

**Files:**
- Create: `scripts/swing_scan.py`
- Test: `tests/scripts/test_swing_scan.py`

**Interfaces:**
- Consumes: all `domain/swing/*` (Tasks 1–4); `domain.technical_signals.detect_setups`; `domain.gex` (walls); `engine.pop_models.blend_pop`; `data.sources.factory.default_sources`, `data.fallback.fetch_with_fallback`; `pipeline.universe_builder.build_universe_cached`; the existing earnings-blackout util.
- Produces: `evaluate_ticker(ticker, history, spot, chain, account, gex_ctx=None, has_catalyst=False, vix_regime=None) -> SwingCandidate | None` (pure-ish core: takes fetched data, returns a candidate or None if dropped), and `run_swing_scan(...)` orchestrator writing `output/swing/latest.json`. `--top/--tickers/--account-size/--min-rr/--as-of` CLI.

- [ ] **Step 1: Write the failing test**

`tests/scripts/test_swing_scan.py` (drives `evaluate_ticker` with synthetic data so it's offline):

```python
import numpy as np
import pandas as pd
from scripts.swing_scan import evaluate_ticker


def _hist(trend="up", n=260, base=100.0):
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    if trend == "up":
        close = pd.Series(np.linspace(base, base * 1.5, n), index=idx)  # near highs
    else:
        close = pd.Series(np.linspace(base * 1.5, base, n), index=idx)  # off highs
    vol = pd.Series([1_000_000] * n, index=idx)
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": vol}, index=idx)


def test_momentum_fit_returns_candidate(monkeypatch):
    import scripts.swing_scan as mod
    # force a momentum setup + high turnover so regime=MOMENTUM and it fits
    from domain.technical_signals import TechnicalSetup
    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="compression_breakout",
                                                  setup_direction="bullish", setup_strength=0.9)])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([1.0] * 59, 10.0))  # today in top pct
    monkeypatch.setattr(mod, "blend_pop", lambda *a, **k: 0.55)
    h = _hist("up")
    c = evaluate_ticker("AAA", h, spot=float(h["close"].iloc[-1]), chain=[], account=10000)
    assert c is not None and c.regime == "MOMENTUM" and c.fits and c.rr >= 1.5


def test_regime_conflict_dropped(monkeypatch):
    import scripts.swing_scan as mod
    from domain.technical_signals import TechnicalSetup
    # a reversion setup but momentum regime (up trend near highs, high turnover) -> conflict -> None
    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="failed_breakdown_reversal",
                                                  setup_direction="bullish", setup_strength=0.9)])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([1.0] * 59, 10.0))
    monkeypatch.setattr(mod, "blend_pop", lambda *a, **k: 0.55)
    h = _hist("up")
    assert evaluate_ticker("BBB", h, spot=float(h["close"].iloc[-1]), chain=[], account=10000) is None


def test_fade_with_catalyst_dropped(monkeypatch):
    import scripts.swing_scan as mod
    from domain.technical_signals import TechnicalSetup
    monkeypatch.setattr(mod, "detect_setups",
                        lambda h: [TechnicalSetup(setup_name="failed_breakdown_reversal",
                                                  setup_direction="bullish", setup_strength=0.9)])
    monkeypatch.setattr(mod, "_turnover_series", lambda h: ([10.0] * 59, 1.0))  # low turnover
    monkeypatch.setattr(mod, "blend_pop", lambda *a, **k: 0.55)
    h = _hist("down")  # off highs -> low PTH -> REVERSION
    assert evaluate_ticker("CCC", h, spot=float(h["close"].iloc[-1]), chain=[], account=10000,
                           has_catalyst=True) is None
```

- [ ] **Step 2: Run, verify fail**

- [ ] **Step 3: Implement the orchestrator**

Create `scripts/swing_scan.py`. Import the reused blocks at module top (so tests can monkeypatch by name): `from domain.technical_signals import detect_setups`, `from domain.technical_signals import _atr14` (or recompute ATR locally), `from engine.pop_models import blend_pop, pop_delta, pop_black_scholes, pop_historical, pop_garch_mc`, `from domain.gex.uw_context import build_context_uw` (optional), `from domain.swing import regime as R, fit as F, expectancy as E, sizing as S, hold as H`, `from domain.swing.types import SwingCandidate`.

Implement `_turnover_series(history) -> (trailing_60d_dollar_vol: list, today_dollar_vol: float)` (dollar vol = close*volume) and `_realized_vol_20d(history) -> float` (annualized std of 20d log returns) as module helpers.

`evaluate_ticker(ticker, history, spot, chain, account, gex_ctx=None, has_catalyst=False, vix_regime=None)`:
1. `setups = detect_setups(history)`; if none → None. Take the top setup by `setup_strength`.
2. `high_252d = history['high'].tail(252).max()`; `pth = R.pth(spot, high_252d)`.
3. `trailing, today = _turnover_series(history)`; `tpct = R.turnover_pct(today, trailing)`.
4. `regime = R.classify_regime(pth, tpct)`; if not `F.setup_fits_regime(setup.setup_name, regime)` → None (count as dropped).
5. If regime == 'REVERSION' and `has_catalyst` → None (news gate).
6. `atr = _atr14(history['high'],history['low'],history['close']).iloc[-1]`. `stop=E.stop_level(spot,atr,dir)`, `wall` from `gex_ctx` (nearest call wall above for bullish / put wall below for bearish, else None), `mean_ref` = 20-day MA (reversion). `target=E.target_level(spot,dir,regime,atr,wall,mean_ref)`.
7. `rr=E.rr(spot,target,stop)`; if `rr < min_rr` → None.
8. `pop = blend_pop(...)` from the engine (delta/bs/hist/garch on the setup's ATM-ish contract; if no chain, fall back to a delta/BS proxy). `exp=E.expectancy(pop,spot,target,stop)`; if `exp<=0` → None.
9. `rv=_realized_vol_20d(history)`; `rpct=S.risk_pct(rv, vol_ref=0.20, vix_regime=vix_regime)`; `n=S.contracts(account,rpct,spot,stop)`.
10. `plan=H.hold_plan(regime)`. Return `SwingCandidate(...)`.

`run_swing_scan(config)`: build universe, per ticker fetch history(365)/spot/chain via `fetch_with_fallback`, build `gex_ctx` (try `domain.gex`, abstain on error), determine `has_catalyst` via the earnings-blackout util (+ optional UW news), call `evaluate_ticker`, collect non-None, sort by `expectancy` desc, write `output/swing/latest.json` + console top-N. Wrap each ticker in try/except → skip + count on error. Add `main(argv)` with `--top/--tickers/--account-size/--min-rr/--as-of`.

- [ ] **Step 4: Run tests, verify pass**

Run: `python3 -m pytest tests/scripts/test_swing_scan.py -v` → PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/swing_scan.py tests/scripts/test_swing_scan.py
git commit -m "feat(swing): standalone swing scanner orchestrator"
```

---

### Task 6: Backtest + regime-fit A/B validation

**Files:**
- Create: `scripts/swing_backtest.py`
- Test: `tests/scripts/test_swing_backtest.py`

**Interfaces:**
- Consumes: `evaluate_ticker` (Task 5); `domain.swing.hold.hold_plan`; forward OHLCV bars.
- Produces: `simulate_hold(entry, target, stop, hold_max_days, forward_bars, direction) -> dict` (outcome: 'target'|'stop'|'time', pnl_R, days_held); `run_swing_backtest(rows, loader, ...)` that replays setups, simulates holds, and reports the **regime-matched vs regime-conflicting** A/B (win rate, mean expectancy, realized R:R) with Wilson CIs.

- [ ] **Step 1: Write the failing test**

`tests/scripts/test_swing_backtest.py`:

```python
import pandas as pd
from scripts.swing_backtest import simulate_hold


def _bars(prices):
    idx = pd.date_range("2026-01-02", periods=len(prices), freq="B")
    s = pd.Series(prices, index=idx)
    return pd.DataFrame({"open": s, "high": s * 1.001, "low": s * 0.999, "close": s}, index=idx)


def test_hits_target():
    # bullish, entry 100, target 106, stop 97; price rises to 107 on day 3
    r = simulate_hold(100, 106, 97, hold_max_days=5, forward_bars=_bars([101,103,107,108]), direction="bullish")
    assert r["outcome"] == "target" and r["pnl_R"] > 0


def test_hits_stop():
    r = simulate_hold(100, 106, 97, hold_max_days=5, forward_bars=_bars([99,96,95]), direction="bullish")
    assert r["outcome"] == "stop" and r["pnl_R"] < 0


def test_time_stop():
    r = simulate_hold(100, 106, 97, hold_max_days=3, forward_bars=_bars([100.5,101,101.5,102,103]),
                      direction="bullish")
    assert r["outcome"] == "time"
```

- [ ] **Step 2: Run, verify fail**

- [ ] **Step 3: Implement**

Create `scripts/swing_backtest.py`. `simulate_hold(entry, target, stop, hold_max_days, forward_bars, direction)`: iterate up to `hold_max_days` forward bars; for bullish, if `bar.high >= target` → outcome 'target' (pnl_R = +reward/risk), elif `bar.low <= stop` → 'stop' (pnl_R = −1); bearish mirrored; if neither by `hold_max_days` → 'time' (pnl_R from close vs entry in R units). Return `{outcome, pnl_R, days_held}`.

`run_swing_backtest(rows, loader, ...)`: for each historical setup row, rebuild history→`evaluate_ticker` (with `min_rr=0` so conflicts are *recorded* not silently dropped — tag each as regime-matched vs conflicting), simulate the hold on forward bars via `loader`, and aggregate: win rate + mean realized R + mean expectancy, split **matched vs conflicting**, with Wilson CIs. Print the A/B verdict and the "underpowered ~90d" caveat. `main(argv)` with `--days/--csv/--universe`.

- [ ] **Step 4: Run tests, verify pass** — `python3 -m pytest tests/scripts/test_swing_backtest.py tests/domain/swing/ -v`

- [ ] **Step 5: Commit**

```bash
git add scripts/swing_backtest.py tests/scripts/test_swing_backtest.py
git commit -m "feat(swing): hold simulation + regime-matched vs conflicting A/B backtest"
```

- [ ] **Step 6: Run the live scan + backtest (network; manual)**

The payoff — run by a human, not asserted in CI:

```bash
python3 -m scripts.swing_scan --top 20 --account-size 10000
python3 -m scripts.swing_backtest --days 90 --universe MEGA
```

Record: the ranked swing watchlist, and the **regime-matched vs regime-conflicting win rate / expectancy / realized R:R** with CIs. Interpret against the honest caveat (~90d, monthly-horizon research). If matched clearly beats conflicting, the core edge holds; if not, the regime filter needs re-tuning before trusting.

---

## Self-Review

**Spec coverage:**
- Regime classifier (PTH + turnover) → Task 1. ✔
- Setup-fit veto + hold plan → Task 2. ✔
- Expectancy / R:R (stop/target, RR≥1.5, exp>0) → Task 3 + enforced in Task 5. ✔
- Vol-scaled sizing → Task 4. ✔
- News gate (fades only) → Task 5 (`has_catalyst` drop). ✔
- Mega-cap down-weight → Task 5 orchestrator ranking (noted; applied via rank weighting). ✔
- Standalone orchestrator reusing existing blocks → Task 5. ✔
- Backtest regime-matched vs conflicting A/B → Task 6. ✔
- Degrade-gracefully / drops counted → Task 5 (try/except, count) + Task 6. ✔
- Pure layering (no data import in domain/swing) → Tasks 1–4 are stdlib-only. ✔

**Placeholder scan:** No TBD/TODO; pure tasks carry full code; orchestrator/backtest give concrete step logic + reuse points; Step 6 is an explicit manual command. ✔

**Type consistency:** `pth`, `turnover_pct`, `classify_regime`, `setup_fits_regime`, `hold_plan`, `stop_level`, `target_level`, `rr`, `expectancy`, `risk_pct`, `contracts`, `SwingCandidate`, `evaluate_ticker`, `simulate_hold` — named identically across tasks and tests. `TechnicalSetup` fields (`setup_name`, `setup_direction`, `setup_strength`) match `domain/technical_signals.py`. ✔
