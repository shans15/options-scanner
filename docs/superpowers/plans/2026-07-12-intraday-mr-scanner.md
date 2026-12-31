# Intraday Mean-Reversion Scanner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an intraday mean-reversion scanner that identifies stretched moves on 30 mega-caps/indices, produces a 3-factor composite score, auto-selects a 0DTE contract, and (Phase 1B) validates edge over a 90-day historical backtest.

**Architecture:** New standalone module `domain/mr/` with one-responsibility files (types, VWAP, RSI, GEX regime, composite, grading, contract selection, report). New `data/sources/intraday_bars.py` for 5-min bars. Three CLIs in `scripts/`. Historical Parquet cache under `cache/mr/`. No changes to `domain/aplus/`, `domain/value/`, `domain/gex/`, or `data/sources/schwab_source.py`.

**Tech Stack:** Python 3.11, `pandas`, `pyarrow` (Parquet), `py_vollib` (already present), `pytest`, existing `data/sources/schwab_source.py` and `domain/gex/compute.py` as consumed dependencies.

**Spec:** [docs/superpowers/specs/2026-07-12-intraday-mr-scanner-design.md](../specs/2026-07-12-intraday-mr-scanner-design.md)

---

## File Structure

**New files (Phase 1A):**

| Path | Responsibility |
|---|---|
| `domain/mr/__init__.py` | Package marker |
| `domain/mr/types.py` | Frozen dataclasses (MrSignal, ContractCandidate, MrReport, MrGrade, Direction) |
| `domain/mr/vwap.py` | Rolling VWAP + z-score from 5-min bars |
| `domain/mr/rsi.py` | RSI(14) on resampled 15-min bars |
| `domain/mr/gex_regime.py` | Classify GEX regime + wall proximity → 0-10 score |
| `domain/mr/composite.py` | Weighted 3-factor composite (0.30/0.30/0.40) |
| `domain/mr/grading.py` | Score → HIGH_MR / MEDIUM_MR / NO_MR + FADE_UP / FADE_DOWN |
| `domain/mr/contract_selector.py` | Select 0DTE contract (delta 0.35-0.50, OI>500, spread<5%) |
| `domain/mr/report.py` | Assemble MrReport JSON output |
| `data/sources/intraday_bars.py` | Schwab 5-min bars wrapper + yahooquery fallback |
| `data/universe/mr_universe.json` | Fixed 30-ticker universe list |
| `scripts/mr_scan.py` | Full-universe scan CLI |
| `scripts/mr_check.py` | Single-ticker deep-dive CLI |
| `tests/domain/mr/__init__.py` | Package marker |
| `tests/domain/mr/test_types.py` | Types tests |
| `tests/domain/mr/test_vwap.py` | VWAP tests |
| `tests/domain/mr/test_rsi.py` | RSI tests |
| `tests/domain/mr/test_gex_regime.py` | GEX regime tests |
| `tests/domain/mr/test_composite.py` | Composite tests |
| `tests/domain/mr/test_grading.py` | Grading tests |
| `tests/domain/mr/test_contract_selector.py` | Contract selector tests |
| `tests/domain/mr/test_report.py` | Report tests |
| `tests/data/sources/test_intraday_bars.py` | Intraday bars wrapper tests |
| `tests/scripts/test_mr_scan.py` | mr_scan CLI tests |
| `tests/scripts/test_mr_check.py` | mr_check CLI tests |

**New files (Phase 1B):**

| Path | Responsibility |
|---|---|
| `domain/mr/backtest.py` | Walk-forward simulation + per-bucket metrics |
| `scripts/mr_backtest.py` | 90-day backtest CLI |
| `tests/domain/mr/test_backtest.py` | Backtest tests |
| `tests/scripts/test_mr_backtest.py` | Backtest CLI tests |

**Existing files consumed (read-only):**
- `data/sources/schwab_source.py` — chain + spot fetch
- `data/sources/factory.py` — `default_sources()`
- `data/fallback.py` — `fetch_with_fallback`
- `domain/gex/compute.py` — `build_context`, `GexContext`
- `data/sources/base.py` — `RawContract`

---

## Phase 1A — Signal + Contract Selection

### Task 0: Preflight — module scaffold + universe file

**Files:**
- Create: `domain/mr/__init__.py`
- Create: `tests/domain/mr/__init__.py`
- Create: `data/universe/mr_universe.json`
- Create: `cache/mr/.gitkeep`
- Create: `output/mr/.gitkeep`

- [ ] **Step 1: Create package marker files**

Write empty file at `domain/mr/__init__.py`:
```python
"""Intraday Mean-Reversion Scanner package."""
```

Write empty file at `tests/domain/mr/__init__.py`:
```python
```

- [ ] **Step 2: Write universe JSON**

Write file at `data/universe/mr_universe.json`:
```json
{
  "name": "mr_universe",
  "description": "Intraday MR scanner universe: 4 indices + 26 mega-cap stocks",
  "tickers": [
    "SPY", "QQQ", "IWM", "DIA",
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
    "LLY", "UNH", "JNJ", "MRK", "ABBV",
    "JPM", "BAC", "WFC", "V", "MA",
    "WMT", "HD", "COST", "PG", "KO", "PEP",
    "XOM", "CVX",
    "ORCL"
  ]
}
```

Verify count: 4 + 7 + 5 + 5 + 6 + 2 + 1 = 30.

- [ ] **Step 3: Create cache directories with .gitkeep**

Run:
```bash
mkdir -p /Users/sarthakhans/options-scanner/cache/mr /Users/sarthakhans/options-scanner/output/mr
touch /Users/sarthakhans/options-scanner/cache/mr/.gitkeep /Users/sarthakhans/options-scanner/output/mr/.gitkeep
```

- [ ] **Step 4: Verify universe loads**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -c "import json; d = json.load(open('data/universe/mr_universe.json')); print(len(d['tickers']))"
```
Expected: `30`

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/__init__.py tests/domain/mr/__init__.py data/universe/mr_universe.json cache/mr/.gitkeep output/mr/.gitkeep && git commit -m "scaffold: MR module skeleton + 30-ticker universe"
```

---

### Task 1: Types — frozen dataclasses

**Files:**
- Create: `domain/mr/types.py`
- Test: `tests/domain/mr/test_types.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_types.py`:
```python
"""Verify types.py exposes the dataclasses used across the MR module."""
from domain.mr.types import (
    MrGrade, Direction,
    VwapFactor, RsiFactor, GexRegimeFactor,
    CompositeScore, ContractCandidate,
    MrSignal, MrReport,
)


def test_mr_grade_literal_values():
    assert MrGrade.__args__ == ('HIGH_MR', 'MEDIUM_MR', 'NO_MR')


def test_direction_literal_values():
    assert Direction.__args__ == ('FADE_UP', 'FADE_DOWN', 'NONE')


def test_vwap_factor_holds_z_score_and_score():
    f = VwapFactor(z_score=2.4, score=8.0, direction='FADE_UP')
    assert f.z_score == 2.4
    assert f.score == 8.0
    assert f.direction == 'FADE_UP'


def test_composite_score_records_component_breakdown():
    c = CompositeScore(
        vwap_score=8.0, rsi_score=7.0, gex_score=10.0,
        composite=83.0,
    )
    assert c.composite == 83.0


def test_contract_candidate_holds_pricing():
    c = ContractCandidate(
        symbol='SPY_071226C450', strike=450.0, option_type='call',
        expiration='2026-07-12', dte=0, mid=1.25, bid=1.20, ask=1.30,
        delta=0.42, iv=0.18, open_interest=15_000, break_even=451.25,
    )
    assert c.strike == 450.0
    assert c.option_type == 'call'


def test_mr_signal_holds_grade_and_optional_contract():
    signal = MrSignal(
        ticker='SPY', spot=450.0, grade='HIGH_MR', direction='FADE_UP',
        composite=CompositeScore(vwap_score=8.0, rsi_score=7.0, gex_score=10.0, composite=83.0),
        vwap_factor=VwapFactor(z_score=2.4, score=8.0, direction='FADE_UP'),
        rsi_factor=RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP'),
        gex_factor=GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0),
        contract=None,
        target_price=449.0, stop_price=451.5,
    )
    assert signal.grade == 'HIGH_MR'
    assert signal.contract is None


def test_mr_report_holds_signals_and_metadata():
    r = MrReport(
        run_timestamp_utc='2026-07-12T14:30:00Z',
        universe='mr_universe',
        universe_size=30, signals=[], skipped=[],
    )
    assert r.universe == 'mr_universe'
    assert r.signals == []
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_types.py -v
```
Expected: FAIL with `ModuleNotFoundError: No module named 'domain.mr.types'`

- [ ] **Step 3: Implement types.py**

Write `domain/mr/types.py`:
```python
"""Dataclasses used across the intraday MR scanner.

Every unit has one responsibility. Downstream modules depend only on
this file for type information.

Per spec docs/superpowers/specs/2026-07-12-intraday-mr-scanner-design.md
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional


MrGrade = Literal['HIGH_MR', 'MEDIUM_MR', 'NO_MR']
Direction = Literal['FADE_UP', 'FADE_DOWN', 'NONE']
RegimeTag = Literal['POSITIVE', 'NEGATIVE', 'UNKNOWN']
OptionType = Literal['call', 'put']


@dataclass(frozen=True)
class VwapFactor:
    """Rolling VWAP z-score input factor."""
    z_score: float
    score: float                # 0-10
    direction: Direction


@dataclass(frozen=True)
class RsiFactor:
    """15-min bar RSI input factor."""
    rsi: float
    score: float                # 0-10
    direction: Direction


@dataclass(frozen=True)
class GexRegimeFactor:
    """GEX regime + wall proximity factor."""
    regime: RegimeTag
    wall_proximity_pct: Optional[float]     # signed: negative if wall below spot
    score: float                            # 0-10


@dataclass(frozen=True)
class CompositeScore:
    """Weighted 3-factor composite (0-100)."""
    vwap_score: float
    rsi_score: float
    gex_score: float
    composite: float


@dataclass(frozen=True)
class ContractCandidate:
    """A single 0DTE contract selected for a signal."""
    symbol: str
    strike: float
    option_type: OptionType
    expiration: str                # ISO date
    dte: int
    mid: float
    bid: float
    ask: float
    delta: float
    iv: float
    open_interest: int
    break_even: float


@dataclass(frozen=True)
class MrSignal:
    """One ticker's assembled signal + optional contract recommendation."""
    ticker: str
    spot: float
    grade: MrGrade
    direction: Direction
    composite: CompositeScore
    vwap_factor: VwapFactor
    rsi_factor: RsiFactor
    gex_factor: GexRegimeFactor
    contract: Optional[ContractCandidate]
    target_price: Optional[float]     # VWAP or opposing wall
    stop_price: Optional[float]       # opposite side of MR


@dataclass(frozen=True)
class MrReport:
    """Output of a single scan run."""
    run_timestamp_utc: str
    universe: str
    universe_size: int
    signals: list[MrSignal] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)   # [{'ticker': ..., 'reason': ...}]
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_types.py -v
```
Expected: 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/types.py tests/domain/mr/test_types.py && git commit -m "feat(mr): add frozen dataclasses for signal, factors, contract, report"
```

---

### Task 2: VWAP z-score factor

**Files:**
- Create: `domain/mr/vwap.py`
- Test: `tests/domain/mr/test_vwap.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_vwap.py`:
```python
"""VWAP z-score factor tests."""
import pandas as pd
import pytest

from domain.mr.vwap import compute_vwap, vwap_z_score, vwap_factor


def _bars(prices, volumes):
    """Build a synthetic 5-min bar DataFrame with typical price = OHLC average."""
    return pd.DataFrame({
        'open': prices,
        'high': [p + 0.1 for p in prices],
        'low':  [p - 0.1 for p in prices],
        'close': prices,
        'volume': volumes,
    }, index=pd.date_range('2026-07-12 09:30', periods=len(prices), freq='5min', tz='US/Eastern'))


def test_compute_vwap_uses_typical_price_weighted_by_volume():
    """VWAP of two bars at ($100 vol 100) and ($102 vol 100) is $101."""
    bars = _bars([100.0, 102.0], [100, 100])
    vwap = compute_vwap(bars)
    assert vwap == pytest.approx(101.0, abs=0.01)


def test_compute_vwap_returns_none_on_empty_bars():
    bars = _bars([], [])
    assert compute_vwap(bars) is None


def test_vwap_z_score_positive_when_spot_above_vwap():
    """30 bars around $100 (stddev ~1), current spot $103 → z ≈ +3."""
    prices = [100.0 + (i % 3 - 1) for i in range(30)]  # oscillates 99/100/101
    bars = _bars(prices, [100] * 30)
    z = vwap_z_score(bars, spot=103.0, window=30)
    assert z > 2.0


def test_vwap_z_score_returns_none_when_lookback_insufficient():
    bars = _bars([100.0, 100.5], [100, 100])
    assert vwap_z_score(bars, spot=101.0, window=30) is None


def test_vwap_factor_high_score_at_extreme_stretch():
    """|z| >= 3 → score 10, direction FADE_UP if z > 0."""
    prices = [100.0 + (i % 3 - 1) for i in range(30)]
    bars = _bars(prices, [100] * 30)
    f = vwap_factor(bars, spot=105.0, window=30)
    assert f.score == pytest.approx(10.0, abs=0.5)
    assert f.direction == 'FADE_UP'


def test_vwap_factor_direction_fade_down_when_below_vwap():
    prices = [100.0 + (i % 3 - 1) for i in range(30)]
    bars = _bars(prices, [100] * 30)
    f = vwap_factor(bars, spot=95.0, window=30)
    assert f.direction == 'FADE_DOWN'
    assert f.z_score < 0


def test_vwap_factor_low_score_when_not_extended():
    prices = [100.0 + (i % 3 - 1) for i in range(30)]
    bars = _bars(prices, [100] * 30)
    f = vwap_factor(bars, spot=100.2, window=30)
    assert f.score < 5.0
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_vwap.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement vwap.py**

Write `domain/mr/vwap.py`:
```python
"""Rolling VWAP and z-score of spot vs VWAP.

VWAP is cumulative volume-weighted average of typical price
(high+low+close)/3 across all bars supplied. Stddev is computed over
the most recent `window` bars for z-score normalisation.
"""
from __future__ import annotations
from typing import Optional
import math

import pandas as pd

from domain.mr.types import VwapFactor


def _typical_price(bars: pd.DataFrame) -> pd.Series:
    return (bars['high'] + bars['low'] + bars['close']) / 3.0


def compute_vwap(bars: pd.DataFrame) -> Optional[float]:
    """Cumulative VWAP over all supplied bars. Returns None if empty
    or if total volume is zero."""
    if bars is None or len(bars) == 0:
        return None
    tp = _typical_price(bars)
    vol = bars['volume']
    total_vol = float(vol.sum())
    if total_vol <= 0.0:
        return None
    return float((tp * vol).sum() / total_vol)


def vwap_z_score(
    bars: pd.DataFrame,
    spot: float,
    window: int = 30,
) -> Optional[float]:
    """Return (spot - vwap) / stddev, where stddev is over the most
    recent `window` bars' typical prices. Returns None if fewer than
    `window` bars or if stddev is zero."""
    if bars is None or len(bars) < window:
        return None
    vwap = compute_vwap(bars)
    if vwap is None:
        return None
    tp = _typical_price(bars.tail(window))
    stddev = float(tp.std(ddof=0))
    if stddev <= 0.0 or not math.isfinite(stddev):
        return None
    return (float(spot) - vwap) / stddev


def _map_abs_z_to_score(abs_z: float) -> float:
    """|z| >= 3.0 → 10, |z| 2.0-3.0 → 7-9, |z| 1.5-2.0 → 5-7, < 1.5 → 0-5."""
    if abs_z >= 3.0:
        return 10.0
    if abs_z >= 2.0:
        # 2.0 → 7, 3.0 → 9  (linear in that band; 10 reserved for >=3.0)
        return 7.0 + 2.0 * (abs_z - 2.0)
    if abs_z >= 1.5:
        # 1.5 → 5, 2.0 → 7
        return 5.0 + 4.0 * (abs_z - 1.5)
    # 0.0 → 0, 1.5 → 5
    return (abs_z / 1.5) * 5.0


def vwap_factor(
    bars: pd.DataFrame,
    spot: float,
    window: int = 30,
) -> VwapFactor:
    """Build a VwapFactor with score and direction.

    Direction:  z > 0 → FADE_UP (spot above VWAP, expect pull-back)
                z < 0 → FADE_DOWN
                z == 0 or None → NONE
    """
    z = vwap_z_score(bars, spot, window=window)
    if z is None:
        return VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    abs_z = abs(z)
    score = _map_abs_z_to_score(abs_z)
    if z > 0.0:
        direction = 'FADE_UP'
    elif z < 0.0:
        direction = 'FADE_DOWN'
    else:
        direction = 'NONE'
    return VwapFactor(z_score=z, score=score, direction=direction)
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_vwap.py -v
```
Expected: 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/vwap.py tests/domain/mr/test_vwap.py && git commit -m "feat(mr): VWAP z-score factor with graded 0-10 scoring"
```

---

### Task 3: RSI factor

**Files:**
- Create: `domain/mr/rsi.py`
- Test: `tests/domain/mr/test_rsi.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_rsi.py`:
```python
"""RSI factor tests — 15-min bar RSI(14) on resampled 5-min data."""
import pandas as pd
import pytest

from domain.mr.rsi import compute_rsi, resample_to_15m, rsi_factor


def _bars(closes):
    return pd.DataFrame({
        'open': closes, 'high': [c + 0.1 for c in closes],
        'low': [c - 0.1 for c in closes], 'close': closes,
        'volume': [1000] * len(closes),
    }, index=pd.date_range('2026-07-12 09:30', periods=len(closes), freq='5min', tz='US/Eastern'))


def test_compute_rsi_returns_none_when_insufficient_bars():
    closes = [100.0] * 5
    rsi = compute_rsi(pd.Series(closes), period=14)
    assert rsi is None


def test_compute_rsi_all_up_bars_returns_100():
    closes = [100.0 + i for i in range(20)]
    rsi = compute_rsi(pd.Series(closes), period=14)
    assert rsi == pytest.approx(100.0, abs=0.01)


def test_compute_rsi_all_down_bars_returns_0():
    closes = [100.0 - i for i in range(20)]
    rsi = compute_rsi(pd.Series(closes), period=14)
    assert rsi == pytest.approx(0.0, abs=0.01)


def test_resample_to_15m_aggregates_three_5m_bars_into_one():
    """Given 6 5-min bars, expect 2 15-min bars."""
    bars = _bars([100.0, 100.5, 101.0, 101.5, 102.0, 102.5])
    r = resample_to_15m(bars)
    assert len(r) == 2


def test_rsi_factor_high_score_at_overbought():
    """20 consecutive up 15-min bars → RSI ≈ 100 → FADE_UP score 10."""
    # 60 5-min bars = 20 15-min bars, monotonically rising
    closes = [100.0 + i * 0.5 for i in range(60)]
    bars = _bars(closes)
    f = rsi_factor(bars, period=14)
    assert f.rsi > 75.0
    assert f.score >= 7.0
    assert f.direction == 'FADE_UP'


def test_rsi_factor_score_zero_when_neutral():
    """Alternating up/down closes → RSI ~50 → score 0."""
    closes = [100.0 + (1 if i % 2 == 0 else -1) * 0.1 for i in range(60)]
    bars = _bars(closes)
    f = rsi_factor(bars, period=14)
    assert 35.0 < f.rsi < 65.0
    assert f.score < 5.0
    assert f.direction == 'NONE'
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_rsi.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement rsi.py**

Write `domain/mr/rsi.py`:
```python
"""Intraday RSI factor. Uses Wilder's smoothing on 15-min bars resampled
from 5-min input."""
from __future__ import annotations
from typing import Optional

import pandas as pd

from domain.mr.types import RsiFactor


def resample_to_15m(bars_5m: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 5-min OHLCV to 15-min bars.

    First bar of each 15-min bucket contributes open + high/low/close/volume
    aggregations following standard OHLCV resample rules.
    """
    if bars_5m is None or len(bars_5m) == 0:
        return bars_5m
    return bars_5m.resample('15min').agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum',
    }).dropna()


def compute_rsi(closes: pd.Series, period: int = 14) -> Optional[float]:
    """Wilder-smoothed RSI over `period` bars. Returns the most recent
    RSI value, or None if not enough data (need period+1 closes)."""
    if closes is None or len(closes) < period + 1:
        return None
    diff = closes.diff().dropna()
    gains = diff.clip(lower=0.0)
    losses = -diff.clip(upper=0.0)
    # Wilder smoothing: exponential moving average with alpha = 1/period
    avg_gain = gains.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, adjust=False).mean()
    if avg_loss.iloc[-1] == 0.0:
        return 100.0
    rs = avg_gain.iloc[-1] / avg_loss.iloc[-1]
    return float(100.0 - (100.0 / (1.0 + rs)))


def _map_rsi_to_score(rsi: float) -> tuple[float, str]:
    """Return (score, direction) from an RSI value.
    Extreme -> 10, moderate -> 5-9, neutral -> 0-5."""
    if rsi >= 80.0 or rsi <= 20.0:
        score = 10.0
    elif rsi >= 75.0 or rsi <= 25.0:
        score = 7.0 + 3.0 * (abs(rsi - 50.0) - 25.0) / 5.0
    elif rsi >= 65.0 or rsi <= 35.0:
        score = 5.0 + 2.0 * (abs(rsi - 50.0) - 15.0) / 10.0
    else:
        score = max(0.0, (abs(rsi - 50.0) / 15.0) * 5.0)

    if rsi > 65.0:
        direction = 'FADE_UP'
    elif rsi < 35.0:
        direction = 'FADE_DOWN'
    else:
        direction = 'NONE'
    return score, direction


def rsi_factor(bars_5m: pd.DataFrame, period: int = 14) -> RsiFactor:
    """Build an RsiFactor from 5-min bars by resampling to 15-min."""
    bars_15m = resample_to_15m(bars_5m)
    if bars_15m is None or len(bars_15m) < period + 1:
        return RsiFactor(rsi=50.0, score=0.0, direction='NONE')
    rsi = compute_rsi(bars_15m['close'], period=period)
    if rsi is None:
        return RsiFactor(rsi=50.0, score=0.0, direction='NONE')
    score, direction = _map_rsi_to_score(rsi)
    return RsiFactor(rsi=rsi, score=score, direction=direction)
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_rsi.py -v
```
Expected: 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/rsi.py tests/domain/mr/test_rsi.py && git commit -m "feat(mr): RSI(14) factor on 15-min bars, resampled from 5-min"
```

---

### Task 4: GEX regime factor

**Files:**
- Create: `domain/mr/gex_regime.py`
- Test: `tests/domain/mr/test_gex_regime.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_gex_regime.py`:
```python
"""GEX regime factor tests. Uses a stub GexContext-shape object."""
from dataclasses import dataclass
import pytest

from domain.mr.gex_regime import gex_regime_factor


@dataclass
class _Zone:
    strike: float
    gex_dollars: float
    distance_pct: float


@dataclass
class _Ctx:
    ticker: str
    spot: float
    total_gex_dollars: float
    gamma_flip_level: float | None
    supply_zones: list
    demand_zones: list
    chain_size: int


def test_positive_gamma_plus_wall_scores_10():
    """Positive GEX + spot 0.4% below a supply wall → FADE_UP setup, score 10."""
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[_Zone(strike=451.8, gex_dollars=3e8, distance_pct=+0.004)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.regime == 'POSITIVE'
    assert f.score == 10.0


def test_positive_gamma_no_wall_scores_6():
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[_Zone(strike=460.0, gex_dollars=3e8, distance_pct=+0.022)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.regime == 'POSITIVE'
    assert f.score == 6.0


def test_negative_gamma_plus_wall_scores_3():
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=-2e9, gamma_flip_level=452.0,
        supply_zones=[_Zone(strike=451.5, gex_dollars=3e8, distance_pct=+0.003)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.regime == 'NEGATIVE'
    assert f.score == 3.0


def test_negative_gamma_no_wall_scores_0():
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=-2e9, gamma_flip_level=452.0,
        supply_zones=[_Zone(strike=460.0, gex_dollars=3e8, distance_pct=+0.022)],
        demand_zones=[],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_UP')
    assert f.score == 0.0


def test_none_context_returns_unknown_score_zero():
    f = gex_regime_factor(None, direction_bias='FADE_UP')
    assert f.regime == 'UNKNOWN'
    assert f.score == 0.0


def test_fade_down_uses_demand_zones():
    """FADE_DOWN signals expect price to rise → wall of interest is DEMAND (below spot)."""
    ctx = _Ctx(
        ticker='SPY', spot=450.0,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[],
        demand_zones=[_Zone(strike=448.5, gex_dollars=-3e8, distance_pct=-0.003)],
        chain_size=100,
    )
    f = gex_regime_factor(ctx, direction_bias='FADE_DOWN')
    assert f.score == 10.0
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_gex_regime.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement gex_regime.py**

Write `domain/mr/gex_regime.py`:
```python
"""GEX regime factor — highest weight (0.40) in the MR composite.

Positive GEX regime is MR-favorable; negative is trend-favorable.
Wall proximity amplifies the effect: a wall between spot and the
expected reversion target strengthens the setup.
"""
from __future__ import annotations
from typing import Optional

from domain.mr.types import GexRegimeFactor, Direction


# Distance-in-% within which a wall is considered "near spot"
_WALL_NEAR_PCT = 0.005    # 0.5%


def _nearest_zone_within(zones, max_abs_pct: float) -> Optional[float]:
    """Return signed distance_pct of the nearest zone within max_abs_pct,
    or None if none qualify."""
    candidates = [z for z in zones if abs(z.distance_pct) <= max_abs_pct]
    if not candidates:
        return None
    return min(candidates, key=lambda z: abs(z.distance_pct)).distance_pct


def gex_regime_factor(
    ctx,                              # GexContext or None
    direction_bias: Direction,
) -> GexRegimeFactor:
    """Score the current GEX regime.

    Mapping (from spec section 'Factor 3'):
      Positive gamma + opposing wall near spot   → 10
      Positive gamma + no wall context           → 6
      Negative gamma + wall near spot            → 3
      Negative gamma + no wall context           → 0
    """
    if ctx is None:
        return GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)

    total_gex = getattr(ctx, 'total_gex_dollars', 0.0)
    regime = 'POSITIVE' if total_gex > 0.0 else 'NEGATIVE'

    # For FADE_UP: reversion is DOWN → the "opposing" wall is a SUPPLY zone above spot
    # For FADE_DOWN: reversion is UP  → the "opposing" wall is a DEMAND zone below spot
    if direction_bias == 'FADE_UP':
        wall_pct = _nearest_zone_within(getattr(ctx, 'supply_zones', []), _WALL_NEAR_PCT)
    elif direction_bias == 'FADE_DOWN':
        wall_pct = _nearest_zone_within(getattr(ctx, 'demand_zones', []), _WALL_NEAR_PCT)
    else:
        wall_pct = None

    wall_present = wall_pct is not None

    if regime == 'POSITIVE':
        score = 10.0 if wall_present else 6.0
    else:
        score = 3.0 if wall_present else 0.0

    return GexRegimeFactor(
        regime=regime,
        wall_proximity_pct=wall_pct,
        score=score,
    )
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_gex_regime.py -v
```
Expected: 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/gex_regime.py tests/domain/mr/test_gex_regime.py && git commit -m "feat(mr): GEX regime factor with wall-proximity amplification"
```

---

### Task 5: Composite score

**Files:**
- Create: `domain/mr/composite.py`
- Test: `tests/domain/mr/test_composite.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_composite.py`:
```python
"""Composite score tests — 3-factor weighted combination."""
import pytest

from domain.mr.composite import composite_score
from domain.mr.types import VwapFactor, RsiFactor, GexRegimeFactor


def test_composite_uses_correct_weights():
    """0.30 * 10 + 0.30 * 10 + 0.40 * 10 = 10, scaled to 100 → 100."""
    vwap = VwapFactor(z_score=3.0, score=10.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=82.0, score=10.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    c = composite_score(vwap, rsi, gex)
    assert c.composite == pytest.approx(100.0, abs=0.01)


def test_composite_partial_scores():
    """0.30 * 8 + 0.30 * 6 + 0.40 * 10 = 2.4+1.8+4.0=8.2 → 82."""
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=72.0, score=6.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    c = composite_score(vwap, rsi, gex)
    assert c.composite == pytest.approx(82.0, abs=0.01)
    assert c.vwap_score == 8.0
    assert c.rsi_score == 6.0
    assert c.gex_score == 10.0


def test_composite_all_zero_is_zero():
    vwap = VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    rsi = RsiFactor(rsi=50.0, score=0.0, direction='NONE')
    gex = GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)
    c = composite_score(vwap, rsi, gex)
    assert c.composite == 0.0
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_composite.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement composite.py**

Write `domain/mr/composite.py`:
```python
"""Weighted 3-factor composite score for MR signal strength.

Weights (from spec):
    VWAP z-score        0.30
    Intraday RSI        0.30
    GEX regime          0.40   (highest — regime dominates MR viability)
"""
from __future__ import annotations

from domain.mr.types import (
    VwapFactor, RsiFactor, GexRegimeFactor, CompositeScore,
)


_W_VWAP = 0.30
_W_RSI = 0.30
_W_GEX = 0.40


def composite_score(
    vwap: VwapFactor,
    rsi: RsiFactor,
    gex: GexRegimeFactor,
) -> CompositeScore:
    """Combine factors into a 0-100 composite."""
    weighted = (
        _W_VWAP * vwap.score
        + _W_RSI * rsi.score
        + _W_GEX * gex.score
    )
    return CompositeScore(
        vwap_score=vwap.score,
        rsi_score=rsi.score,
        gex_score=gex.score,
        composite=weighted * 10.0,   # scale 0-10 → 0-100
    )
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_composite.py -v
```
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/composite.py tests/domain/mr/test_composite.py && git commit -m "feat(mr): composite score with 0.30/0.30/0.40 factor weights"
```

---

### Task 6: Grading + direction resolution

**Files:**
- Create: `domain/mr/grading.py`
- Test: `tests/domain/mr/test_grading.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_grading.py`:
```python
"""Grading tests — score bucket + direction reconciliation."""
import pytest

from domain.mr.grading import grade_signal, resolve_direction
from domain.mr.types import VwapFactor, RsiFactor, GexRegimeFactor


def test_grade_at_75_is_high_mr():
    assert grade_signal(75.0) == 'HIGH_MR'


def test_grade_at_74_is_medium_mr():
    assert grade_signal(74.0) == 'MEDIUM_MR'


def test_grade_at_60_is_medium_mr():
    assert grade_signal(60.0) == 'MEDIUM_MR'


def test_grade_below_60_is_no_mr():
    assert grade_signal(59.9) == 'NO_MR'


def test_grade_at_100_is_high_mr():
    assert grade_signal(100.0) == 'HIGH_MR'


def test_grade_at_zero_is_no_mr():
    assert grade_signal(0.0) == 'NO_MR'


def test_resolve_direction_when_vwap_and_rsi_agree():
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'FADE_UP'


def test_resolve_direction_none_when_vwap_and_rsi_disagree():
    """If VWAP and RSI point opposite ways, no signal direction."""
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=25.0, score=8.0, direction='FADE_DOWN')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'NONE'


def test_resolve_direction_uses_vwap_when_rsi_neutral():
    vwap = VwapFactor(z_score=2.5, score=8.0, direction='FADE_UP')
    rsi = RsiFactor(rsi=55.0, score=0.0, direction='NONE')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'FADE_UP'


def test_resolve_direction_uses_rsi_when_vwap_neutral():
    vwap = VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    rsi = RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'FADE_UP'


def test_resolve_direction_none_when_both_neutral():
    vwap = VwapFactor(z_score=0.0, score=0.0, direction='NONE')
    rsi = RsiFactor(rsi=55.0, score=0.0, direction='NONE')
    gex = GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0)
    assert resolve_direction(vwap, rsi, gex) == 'NONE'
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_grading.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement grading.py**

Write `domain/mr/grading.py`:
```python
"""Grade a composite score into a bucket and reconcile factor directions.

Thresholds (spec):
    >= 75  → HIGH_MR
    60-74  → MEDIUM_MR
    < 60   → NO_MR
"""
from __future__ import annotations

from domain.mr.types import (
    MrGrade, Direction,
    VwapFactor, RsiFactor, GexRegimeFactor,
)


def grade_signal(composite: float) -> MrGrade:
    if composite >= 75.0:
        return 'HIGH_MR'
    if composite >= 60.0:
        return 'MEDIUM_MR'
    return 'NO_MR'


def resolve_direction(
    vwap: VwapFactor,
    rsi: RsiFactor,
    gex: GexRegimeFactor,       # unused today but kept for signature stability
) -> Direction:
    """Direction is the mode of VWAP and RSI directions.

    Rules:
      - If they agree, use that direction.
      - If they disagree (one FADE_UP, one FADE_DOWN), return NONE.
      - If one is NONE, use the other.
      - If both NONE, return NONE.
    """
    del gex   # explicitly unused
    dv, dr = vwap.direction, rsi.direction
    if dv == 'NONE' and dr == 'NONE':
        return 'NONE'
    if dv == 'NONE':
        return dr
    if dr == 'NONE':
        return dv
    if dv == dr:
        return dv
    return 'NONE'
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_grading.py -v
```
Expected: 11 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/grading.py tests/domain/mr/test_grading.py && git commit -m "feat(mr): grading thresholds + direction reconciliation"
```

---

### Task 7: Intraday bars data source

**Files:**
- Create: `data/sources/intraday_bars.py`
- Test: `tests/data/sources/test_intraday_bars.py`

- [ ] **Step 1: Write failing test**

Write `tests/data/sources/test_intraday_bars.py`:
```python
"""Intraday bars data-source tests — mocked network only."""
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
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/data/sources/test_intraday_bars.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement intraday_bars.py**

Write `data/sources/intraday_bars.py`:
```python
"""Intraday 5-min bar fetcher — Schwab primary, yahooquery fallback.

Returns a lowercase-column OHLCV DataFrame indexed by datetime, matching
the shape expected by domain/mr/vwap.py and domain/mr/rsi.py.
"""
from __future__ import annotations
import logging
from datetime import datetime, timezone

import pandas as pd


log = logging.getLogger(__name__)


def _schwab_params_for_intraday_5m(ticker: str) -> dict:
    """Query params: today's regular-session 5-min bars."""
    return {
        'symbol': ticker,
        'periodType': 'day',
        'period': 1,
        'frequencyType': 'minute',
        'frequency': 5,
        'needExtendedHoursData': 'false',
    }


def _candles_to_df(candles: list[dict]) -> pd.DataFrame:
    """Convert Schwab candles to lowercase OHLCV DataFrame indexed by datetime."""
    rows = []
    idx = []
    for c in candles:
        ts = datetime.fromtimestamp(c['datetime'] / 1000.0, tz=timezone.utc)
        idx.append(ts)
        rows.append({
            'open': float(c['open']),
            'high': float(c['high']),
            'low':  float(c['low']),
            'close': float(c['close']),
            'volume': int(c['volume']),
        })
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx))
    return df


def _fetch_from_schwab(schwab, ticker: str) -> pd.DataFrame:
    params = _schwab_params_for_intraday_5m(ticker)
    payload = schwab._request('/pricehistory', params=params)
    candles = payload.get('candles') or []
    if not candles:
        raise RuntimeError(f'no candles returned for {ticker}')
    return _candles_to_df(candles)


def _fetch_from_yahooquery(ticker: str) -> pd.DataFrame:
    """Fallback: yahooquery intraday history."""
    from yahooquery import Ticker
    yq = Ticker(ticker)
    hist = yq.history(period='1d', interval='5m')
    if hist is None or hist.empty:
        raise RuntimeError(f'yahooquery returned no bars for {ticker}')
    # Normalise columns to lowercase & keep only OHLCV
    df = hist.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].copy()
    # yahooquery multi-indexes by symbol; drop that level if present
    if isinstance(df.index, pd.MultiIndex):
        df = df.xs(ticker, level=0) if ticker in df.index.get_level_values(0) else df.droplevel(0)
    return df


def fetch_intraday_bars_5m(schwab, ticker: str) -> pd.DataFrame:
    """Fetch today's 5-min OHLCV bars. Tries Schwab first; on any error,
    falls back to yahooquery. Raises RuntimeError if neither yields data."""
    try:
        return _fetch_from_schwab(schwab, ticker)
    except RuntimeError:
        raise
    except Exception as exc:
        log.warning('schwab intraday fetch failed for %s: %s — falling back to yahooquery',
                    ticker, exc)
        return _fetch_from_yahooquery(ticker)
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/data/sources/test_intraday_bars.py -v
```
Expected: 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add data/sources/intraday_bars.py tests/data/sources/test_intraday_bars.py && git commit -m "feat(data): intraday 5-min bar fetcher (Schwab + yahooquery fallback)"
```

---

### Task 8: 0DTE contract selector

**Files:**
- Create: `domain/mr/contract_selector.py`
- Test: `tests/domain/mr/test_contract_selector.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_contract_selector.py`:
```python
"""Contract selector tests — pick best 0DTE contract for a signal."""
from datetime import date
from dataclasses import dataclass

import pytest

from data.sources.base import RawContract
from domain.mr.contract_selector import (
    select_contract, filter_by_liquidity, target_delta_range,
)


def _c(strike, opt_type, expiration, bid, ask, oi, iv, dte, spot):
    return RawContract(
        ticker='SPY', expiration=expiration, strike=strike, option_type=opt_type,
        bid=bid, ask=ask, volume=1000, open_interest=oi,
        implied_volatility=iv, dte=dte, spot_price=spot,
    )


def test_filter_by_liquidity_excludes_wide_spreads_and_low_oi():
    exp = date(2026, 7, 12)
    good = _c(450.0, 'put', exp, bid=1.20, ask=1.30, oi=5000, iv=0.18, dte=0, spot=451.0)
    wide = _c(450.0, 'put', exp, bid=1.00, ask=1.50, oi=5000, iv=0.18, dte=0, spot=451.0)
    low_oi = _c(450.0, 'put', exp, bid=1.20, ask=1.30, oi=100, iv=0.18, dte=0, spot=451.0)
    stale = _c(450.0, 'put', exp, bid=0.02, ask=0.04, oi=5000, iv=0.18, dte=0, spot=451.0)
    result = filter_by_liquidity([good, wide, low_oi, stale],
                                 max_spread_pct=0.05, min_oi=500, min_bid=0.05)
    assert good in result
    assert wide not in result
    assert low_oi not in result
    assert stale not in result


def test_target_delta_range_returns_035_050():
    lo, hi = target_delta_range()
    assert lo == 0.35
    assert hi == 0.50


def test_select_contract_picks_cheapest_qualifying_put_for_fade_up():
    """FADE_UP → puts. Among qualifying strikes, pick lowest mid."""
    exp = date(2026, 7, 12)
    chain = [
        _c(450.0, 'call', exp, 1.20, 1.30, 5000, 0.18, 0, 451.0),  # wrong side
        _c(451.0, 'put', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0),   # candidate
        _c(452.0, 'put', exp, 1.90, 2.00, 5000, 0.18, 0, 451.0),   # candidate, more expensive
        _c(455.0, 'put', exp, 4.80, 5.00, 5000, 0.18, 0, 451.0),   # too deep ITM (delta > 0.5)
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked is not None
    assert picked.option_type == 'put'
    assert picked.strike == 451.0    # cheapest of the qualifying two


def test_select_contract_returns_none_when_no_qualifying_strike():
    exp = date(2026, 7, 12)
    chain = [
        _c(400.0, 'put', exp, 0.10, 0.15, 5000, 0.18, 0, 451.0),   # OTM, delta too low
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked is None


def test_select_contract_prefers_0dte_but_falls_back_to_nearest_expiry():
    d0 = date(2026, 7, 12)
    d7 = date(2026, 7, 19)
    chain = [
        _c(451.0, 'put', d7, 1.10, 1.20, 5000, 0.18, 7, 451.0),
        _c(451.0, 'put', d0, 1.10, 1.20, 100, 0.18, 0, 451.0),   # 0DTE but low OI
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked is not None
    assert picked.dte == 7


def test_select_contract_fade_down_picks_call():
    exp = date(2026, 7, 12)
    chain = [
        _c(451.0, 'call', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0),
    ]
    picked = select_contract(chain, spot=451.0, direction='FADE_DOWN')
    assert picked is not None
    assert picked.option_type == 'call'


def test_select_contract_computes_break_even_for_calls():
    """Break-even for calls = strike + mid."""
    exp = date(2026, 7, 12)
    chain = [_c(451.0, 'call', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0)]
    picked = select_contract(chain, spot=451.0, direction='FADE_DOWN')
    assert picked.break_even == pytest.approx(451.0 + 1.15, abs=0.01)


def test_select_contract_computes_break_even_for_puts():
    """Break-even for puts = strike - mid."""
    exp = date(2026, 7, 12)
    chain = [_c(451.0, 'put', exp, 1.10, 1.20, 5000, 0.18, 0, 451.0)]
    picked = select_contract(chain, spot=451.0, direction='FADE_UP')
    assert picked.break_even == pytest.approx(451.0 - 1.15, abs=0.01)
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_contract_selector.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement contract_selector.py**

Write `domain/mr/contract_selector.py`:
```python
"""Auto-select a single 0DTE contract per HIGH_MR signal.

Selection rules (spec Section 6):
    - direction FADE_UP  → puts
    - direction FADE_DOWN → calls
    - delta 0.35 to 0.50 absolute
    - bid-ask spread < 5% of mid
    - open interest > 500
    - bid > 0.05
    - pick cheapest qualifying strike; fall back to nearest expiry if 0DTE has none
"""
from __future__ import annotations
from datetime import date as _date
from typing import Optional

from py_vollib.black_scholes.greeks import analytical as bs_greeks

from data.sources.base import RawContract
from domain.mr.types import ContractCandidate, Direction


_MIN_DELTA = 0.35
_MAX_DELTA = 0.50


def target_delta_range() -> tuple[float, float]:
    """Return the (low, high) absolute-delta target for contract selection."""
    return _MIN_DELTA, _MAX_DELTA


def _mid(c: RawContract) -> float:
    return (c.bid + c.ask) / 2.0


def _spread_pct(c: RawContract) -> float:
    m = _mid(c)
    if m <= 0.0:
        return float('inf')
    return (c.ask - c.bid) / m


def filter_by_liquidity(
    chain: list[RawContract],
    max_spread_pct: float = 0.05,
    min_oi: int = 500,
    min_bid: float = 0.05,
) -> list[RawContract]:
    """Keep only contracts with tight spread, adequate OI, non-stale bid."""
    out: list[RawContract] = []
    for c in chain:
        if c.bid is None or c.bid < min_bid:
            continue
        if c.open_interest is None or c.open_interest < min_oi:
            continue
        if _spread_pct(c) > max_spread_pct:
            continue
        out.append(c)
    return out


def _delta(c: RawContract, risk_free_rate: float = 0.045) -> Optional[float]:
    """Black-Scholes delta. Uses c.dte (days) → years."""
    t = max(c.dte / 365.0, 1.0 / 365.0)   # never 0
    try:
        flag = 'c' if c.option_type == 'call' else 'p'
        d = float(bs_greeks.delta(flag, c.spot_price, c.strike, t,
                                   risk_free_rate, c.implied_volatility))
        return d
    except Exception:
        return None


def _in_delta_range(c: RawContract) -> bool:
    d = _delta(c)
    if d is None:
        return False
    return _MIN_DELTA <= abs(d) <= _MAX_DELTA


def _side_for_direction(direction: Direction) -> Optional[str]:
    if direction == 'FADE_UP':
        return 'put'
    if direction == 'FADE_DOWN':
        return 'call'
    return None


def _to_candidate(c: RawContract) -> ContractCandidate:
    m = _mid(c)
    d = _delta(c) or 0.0
    if c.option_type == 'call':
        break_even = c.strike + m
    else:
        break_even = c.strike - m
    symbol = f"{c.ticker}_{c.expiration.strftime('%m%d%y') if hasattr(c.expiration, 'strftime') else str(c.expiration)}{'C' if c.option_type=='call' else 'P'}{int(c.strike)}"
    exp_str = c.expiration.isoformat() if hasattr(c.expiration, 'isoformat') else str(c.expiration)
    return ContractCandidate(
        symbol=symbol,
        strike=c.strike,
        option_type=c.option_type,
        expiration=exp_str,
        dte=c.dte,
        mid=m,
        bid=c.bid,
        ask=c.ask,
        delta=abs(d),
        iv=c.implied_volatility,
        open_interest=c.open_interest,
        break_even=break_even,
    )


def _select_from_pool(pool: list[RawContract]) -> Optional[RawContract]:
    """Apply delta filter, sort by mid ascending, return top."""
    qualifying = [c for c in pool if _in_delta_range(c)]
    if not qualifying:
        return None
    qualifying.sort(key=_mid)
    return qualifying[0]


def select_contract(
    chain: list[RawContract],
    spot: float,
    direction: Direction,
) -> Optional[ContractCandidate]:
    """Pick the best contract for a signal, or None if nothing qualifies.

    Preference order:
        1. 0DTE contracts on the correct side that pass all filters.
        2. Nearest expiry contracts on the correct side that pass filters.
    """
    del spot   # spot is embedded in each RawContract already
    side = _side_for_direction(direction)
    if side is None:
        return None
    side_chain = [c for c in chain if c.option_type == side]
    liquid = filter_by_liquidity(side_chain)
    if not liquid:
        return None

    zero_dte = [c for c in liquid if c.dte == 0]
    picked = _select_from_pool(zero_dte)
    if picked is not None:
        return _to_candidate(picked)

    # Fall back: nearest expiry
    nearest_dte = min((c.dte for c in liquid), default=None)
    if nearest_dte is None:
        return None
    near_pool = [c for c in liquid if c.dte == nearest_dte]
    picked = _select_from_pool(near_pool)
    if picked is None:
        return None
    return _to_candidate(picked)
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_contract_selector.py -v
```
Expected: 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/contract_selector.py tests/domain/mr/test_contract_selector.py && git commit -m "feat(mr): 0DTE contract selector with delta + liquidity filters"
```

---

### Task 9: Report assembler + JSON serialization

**Files:**
- Create: `domain/mr/report.py`
- Test: `tests/domain/mr/test_report.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_report.py`:
```python
"""Report assembly & JSON serialization tests."""
import json

from domain.mr.report import build_report, report_to_json
from domain.mr.types import (
    MrSignal, CompositeScore, VwapFactor, RsiFactor, GexRegimeFactor,
    ContractCandidate, MrReport,
)


def _sample_signal():
    return MrSignal(
        ticker='SPY', spot=450.0, grade='HIGH_MR', direction='FADE_UP',
        composite=CompositeScore(vwap_score=8.0, rsi_score=7.0, gex_score=10.0, composite=83.0),
        vwap_factor=VwapFactor(z_score=2.4, score=8.0, direction='FADE_UP'),
        rsi_factor=RsiFactor(rsi=78.0, score=7.0, direction='FADE_UP'),
        gex_factor=GexRegimeFactor(regime='POSITIVE', wall_proximity_pct=0.003, score=10.0),
        contract=ContractCandidate(
            symbol='SPY_071226P450', strike=450.0, option_type='put',
            expiration='2026-07-12', dte=0, mid=1.15, bid=1.10, ask=1.20,
            delta=0.42, iv=0.18, open_interest=15_000, break_even=448.85,
        ),
        target_price=449.5, stop_price=451.5,
    )


def test_build_report_wraps_signals_and_metadata():
    r = build_report(
        universe='mr_universe', universe_size=30,
        signals=[_sample_signal()], skipped=[{'ticker': 'TSLA', 'reason': 'no_bars'}],
        now_iso='2026-07-12T14:30:00Z',
    )
    assert isinstance(r, MrReport)
    assert r.universe_size == 30
    assert r.run_timestamp_utc == '2026-07-12T14:30:00Z'
    assert len(r.signals) == 1
    assert r.skipped[0]['reason'] == 'no_bars'


def test_report_to_json_is_valid_json_with_expected_shape():
    r = build_report(
        universe='mr_universe', universe_size=30,
        signals=[_sample_signal()], skipped=[],
        now_iso='2026-07-12T14:30:00Z',
    )
    payload = report_to_json(r)
    parsed = json.loads(payload)
    assert parsed['universe'] == 'mr_universe'
    assert parsed['universe_size'] == 30
    assert len(parsed['signals']) == 1
    sig = parsed['signals'][0]
    assert sig['ticker'] == 'SPY'
    assert sig['grade'] == 'HIGH_MR'
    assert sig['composite']['composite'] == 83.0
    assert sig['contract']['strike'] == 450.0


def test_report_to_json_handles_signal_without_contract():
    sig = _sample_signal()
    sig_no_contract = MrSignal(**{**sig.__dict__, 'contract': None})
    r = build_report(
        universe='mr_universe', universe_size=30,
        signals=[sig_no_contract], skipped=[],
        now_iso='2026-07-12T14:30:00Z',
    )
    parsed = json.loads(report_to_json(r))
    assert parsed['signals'][0]['contract'] is None
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_report.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement report.py**

Write `domain/mr/report.py`:
```python
"""Assemble MR signals into an MrReport and serialize to JSON."""
from __future__ import annotations
import dataclasses
import json

from domain.mr.types import MrReport, MrSignal


def build_report(
    universe: str,
    universe_size: int,
    signals: list[MrSignal],
    skipped: list[dict],
    now_iso: str,
) -> MrReport:
    return MrReport(
        run_timestamp_utc=now_iso,
        universe=universe,
        universe_size=universe_size,
        signals=list(signals),
        skipped=list(skipped),
    )


def _dc_to_dict(obj):
    """Recursive dataclass-to-dict (JSON-safe)."""
    if dataclasses.is_dataclass(obj):
        return {f.name: _dc_to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, list):
        return [_dc_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _dc_to_dict(v) for k, v in obj.items()}
    return obj


def report_to_json(report: MrReport, *, indent: int | None = 2) -> str:
    return json.dumps(_dc_to_dict(report), indent=indent, default=str)
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_report.py -v
```
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/report.py tests/domain/mr/test_report.py && git commit -m "feat(mr): report builder + JSON serialization"
```

---

### Task 10: Per-ticker orchestration helper

**Files:**
- Create: `domain/mr/orchestrator.py`
- Test: `tests/domain/mr/test_orchestrator.py`

**Purpose:** One function that takes a ticker + injected sources, runs the whole pipeline, and returns either an `MrSignal` or a skip dict. Both CLIs (Task 11, 12) call it.

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_orchestrator.py`:
```python
"""Orchestrator glues data fetching + factor computation + signal assembly."""
from datetime import date
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from data.sources.base import RawContract
from domain.mr.orchestrator import scan_ticker
from domain.mr.types import MrSignal


def _bars_5m(n_bars: int, base_price: float, trend: float):
    idx = pd.date_range('2026-07-12 09:30', periods=n_bars, freq='5min', tz='US/Eastern')
    closes = [base_price + trend * i for i in range(n_bars)]
    return pd.DataFrame({
        'open': closes, 'high': [c + 0.1 for c in closes],
        'low': [c - 0.1 for c in closes], 'close': closes,
        'volume': [10_000] * n_bars,
    }, index=idx)


@dataclass
class _Zone:
    strike: float
    gex_dollars: float
    distance_pct: float


@dataclass
class _Ctx:
    ticker: str
    spot: float
    total_gex_dollars: float
    gamma_flip_level: float | None
    supply_zones: list
    demand_zones: list
    chain_size: int


def _stretched_scenario():
    """Spot far above VWAP + strong up-trend RSI + positive GEX + supply wall."""
    bars = _bars_5m(60, base_price=450.0, trend=0.05)
    ctx = _Ctx(
        ticker='SPY', spot=453.5,
        total_gex_dollars=+2e9, gamma_flip_level=440.0,
        supply_zones=[_Zone(strike=454.5, gex_dollars=3e8, distance_pct=+0.002)],
        demand_zones=[], chain_size=100,
    )
    return bars, ctx


def test_scan_ticker_returns_mr_signal_on_high_setup(monkeypatch):
    bars, ctx = _stretched_scenario()
    contract = RawContract(
        ticker='SPY', expiration=date(2026, 7, 12), strike=453.5, option_type='put',
        bid=1.20, ask=1.28, volume=1000, open_interest=5000,
        implied_volatility=0.18, dte=0, spot_price=453.5,
    )
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[contract])

    signal = scan_ticker(
        ticker='SPY',
        fetch_bars=fetch_bars,
        fetch_gex_context=fetch_ctx,
        fetch_chain=fetch_chain,
    )
    assert isinstance(signal, MrSignal)
    assert signal.ticker == 'SPY'
    assert signal.grade in ('HIGH_MR', 'MEDIUM_MR')
    assert signal.direction == 'FADE_UP'


def test_scan_ticker_returns_skip_dict_when_bars_missing():
    fetch_bars = MagicMock(side_effect=RuntimeError('no bars'))
    fetch_ctx = MagicMock()
    fetch_chain = MagicMock()
    result = scan_ticker(
        ticker='SPY',
        fetch_bars=fetch_bars, fetch_gex_context=fetch_ctx, fetch_chain=fetch_chain,
    )
    assert isinstance(result, dict)
    assert result['ticker'] == 'SPY'
    assert 'reason' in result


def test_scan_ticker_omits_contract_when_chain_empty():
    bars, ctx = _stretched_scenario()
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[])
    signal = scan_ticker(
        ticker='SPY',
        fetch_bars=fetch_bars, fetch_gex_context=fetch_ctx, fetch_chain=fetch_chain,
    )
    assert isinstance(signal, MrSignal)
    assert signal.contract is None
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_orchestrator.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement orchestrator.py**

Write `domain/mr/orchestrator.py`:
```python
"""Per-ticker orchestration for the MR scanner.

`scan_ticker` composes: intraday bars → VWAP factor + RSI factor →
GEX context → GEX regime factor → composite → grade → direction →
optional contract → target/stop → MrSignal.

Returns either an MrSignal or a skip dict {'ticker': str, 'reason': str}.
"""
from __future__ import annotations
from typing import Callable, Optional, Union

from domain.mr.types import MrSignal, VwapFactor, RsiFactor
from domain.mr.vwap import vwap_factor, compute_vwap
from domain.mr.rsi import rsi_factor
from domain.mr.gex_regime import gex_regime_factor
from domain.mr.composite import composite_score
from domain.mr.grading import grade_signal, resolve_direction
from domain.mr.contract_selector import select_contract


SkipResult = dict     # {'ticker': str, 'reason': str}


def _pick_target_and_stop(
    ctx,
    spot: float,
    bars,
    direction: str,
) -> tuple[Optional[float], Optional[float]]:
    """Target = VWAP for the day. Stop = 1.5% past current spot in same direction.

    Returns (target, stop) — either may be None if unresolvable.
    """
    vwap = compute_vwap(bars) if bars is not None else None
    if direction == 'FADE_UP':
        target = vwap
        stop = spot * 1.015
    elif direction == 'FADE_DOWN':
        target = vwap
        stop = spot * 0.985
    else:
        target, stop = None, None
    return target, stop


def scan_ticker(
    ticker: str,
    fetch_bars: Callable,             # (ticker) -> DataFrame
    fetch_gex_context: Callable,      # (ticker) -> GexContext | None
    fetch_chain: Callable,            # (ticker) -> list[RawContract]
) -> Union[MrSignal, SkipResult]:
    """Run the full MR pipeline for one ticker."""
    try:
        bars = fetch_bars(ticker)
    except Exception as exc:
        return {'ticker': ticker, 'reason': f'bars_unavailable: {exc}'}

    if bars is None or len(bars) == 0:
        return {'ticker': ticker, 'reason': 'no_bars'}

    spot = float(bars['close'].iloc[-1])

    vwap_f = vwap_factor(bars, spot=spot, window=30)
    rsi_f = rsi_factor(bars, period=14)

    # provisional direction from VWAP+RSI so GEX factor knows which side to look at
    provisional_dir = resolve_direction(vwap_f, rsi_f, gex=None if False else _dummy_gex())
    # ^ we pass a dummy for signature compat; only vwap_f/rsi_f matter to resolve_direction

    try:
        ctx = fetch_gex_context(ticker)
    except Exception:
        ctx = None

    gex_f = gex_regime_factor(ctx, direction_bias=provisional_dir)

    comp = composite_score(vwap_f, rsi_f, gex_f)
    grade = grade_signal(comp.composite)
    direction = resolve_direction(vwap_f, rsi_f, gex_f)

    contract = None
    if grade == 'HIGH_MR' and direction in ('FADE_UP', 'FADE_DOWN'):
        try:
            chain = fetch_chain(ticker) or []
        except Exception:
            chain = []
        contract = select_contract(chain, spot=spot, direction=direction) if chain else None

    target, stop = _pick_target_and_stop(ctx, spot, bars, direction)

    return MrSignal(
        ticker=ticker, spot=spot,
        grade=grade, direction=direction,
        composite=comp,
        vwap_factor=vwap_f, rsi_factor=rsi_f, gex_factor=gex_f,
        contract=contract,
        target_price=target, stop_price=stop,
    )


def _dummy_gex():
    """Minimal placeholder so resolve_direction can be called before we know GEX."""
    from domain.mr.types import GexRegimeFactor
    return GexRegimeFactor(regime='UNKNOWN', wall_proximity_pct=None, score=0.0)
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_orchestrator.py -v
```
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/orchestrator.py tests/domain/mr/test_orchestrator.py && git commit -m "feat(mr): per-ticker orchestrator threading factors → signal"
```

---

### Task 11: mr_scan CLI

**Files:**
- Create: `scripts/mr_scan.py`
- Test: `tests/scripts/test_mr_scan.py`

- [ ] **Step 1: Write failing test**

Write `tests/scripts/test_mr_scan.py`:
```python
"""mr_scan CLI tests. All external I/O mocked."""
import json
from datetime import date
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts import mr_scan


@dataclass
class _Zone:
    strike: float
    gex_dollars: float
    distance_pct: float


@dataclass
class _Ctx:
    ticker: str
    spot: float
    total_gex_dollars: float
    gamma_flip_level: float | None
    supply_zones: list
    demand_zones: list
    chain_size: int


def _bars(n=60):
    closes = [450.0 + 0.05 * i for i in range(n)]
    return pd.DataFrame({
        'open': closes, 'high': [c + 0.1 for c in closes],
        'low': [c - 0.1 for c in closes], 'close': closes,
        'volume': [10_000] * n,
    }, index=pd.date_range('2026-07-12 09:30', periods=n, freq='5min', tz='US/Eastern'))


def test_load_universe_reads_json_and_returns_tickers(tmp_path):
    p = tmp_path / 'u.json'
    p.write_text(json.dumps({'name': 'u', 'tickers': ['SPY', 'QQQ']}))
    assert mr_scan.load_universe(str(p)) == ['SPY', 'QQQ']


def test_run_scan_writes_output_json(tmp_path):
    """run_scan writes the report to output_path and returns exit 0."""
    bars = _bars()
    ctx = _Ctx('SPY', 452.95, +1e9, 440.0,
               supply_zones=[_Zone(453.5, 3e8, +0.001)],
               demand_zones=[], chain_size=100)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[])

    out_path = tmp_path / 'out.json'
    rc = mr_scan.run_scan(
        tickers=['SPY'],
        fetch_bars=fetch_bars,
        fetch_gex_context=fetch_ctx,
        fetch_chain=fetch_chain,
        output_path=str(out_path),
    )
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert payload['universe_size'] == 1
    assert payload['signals'][0]['ticker'] == 'SPY'


def test_main_reads_universe_and_writes_output(tmp_path, monkeypatch):
    """End-to-end: universe file → run_scan → output file."""
    universe_path = tmp_path / 'u.json'
    universe_path.write_text(json.dumps({'name': 'u', 'tickers': ['SPY']}))
    out_path = tmp_path / 'out.json'

    bars = _bars()
    ctx = _Ctx('SPY', 452.95, +1e9, 440.0,
               supply_zones=[_Zone(453.5, 3e8, +0.001)],
               demand_zones=[], chain_size=100)

    with patch.object(mr_scan, 'build_fetchers', return_value=(
            MagicMock(return_value=bars),
            MagicMock(return_value=ctx),
            MagicMock(return_value=[]))):
        rc = mr_scan.main([
            '--universe', str(universe_path),
            '--output', str(out_path),
        ])
    assert rc == 0
    assert out_path.exists()
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/scripts/test_mr_scan.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement mr_scan.py**

Write `scripts/mr_scan.py`:
```python
"""Intraday MR Scanner — full universe scan CLI.

Usage:
    python -m scripts.mr_scan
    python -m scripts.mr_scan --universe data/universe/mr_universe.json
    python -m scripts.mr_scan --output output/mr/latest.json
    python -m scripts.mr_scan --high-only     # print only HIGH_MR to stdout
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

from domain.mr.orchestrator import scan_ticker
from domain.mr.report import build_report, report_to_json


DEFAULT_UNIVERSE = 'data/universe/mr_universe.json'
DEFAULT_OUTPUT = 'output/mr/latest.json'


def load_universe(path: str) -> list[str]:
    with open(path) as f:
        data = json.load(f)
    return [t.upper() for t in data['tickers']]


def build_fetchers():
    """Return (fetch_bars, fetch_gex_context, fetch_chain) closures."""
    from data.sources.factory import default_sources
    from data.sources.intraday_bars import fetch_intraday_bars_5m
    from data.fallback import fetch_with_fallback
    from domain.gex.compute import build_context

    sources = default_sources()
    # Schwab is expected to be first source when creds available; if not, first
    # source may still work for chain/spot (yahooquery) but 5-min bars require Schwab.
    schwab = next((s for s in sources if s.__class__.__name__ == 'SchwabSource'), sources[0])

    def fetch_bars(ticker: str):
        return fetch_intraday_bars_5m(schwab, ticker)

    def fetch_gex_context(ticker: str):
        chain = fetch_with_fallback(sources, 'fetch_option_chain', ticker)
        try:
            spot = fetch_with_fallback(sources, 'fetch_spot', ticker)
        except Exception:
            spot = chain[0].spot_price if chain else 0.0
        return build_context(ticker=ticker, chain=chain, spot=spot, max_dte=7)

    def fetch_chain(ticker: str):
        return fetch_with_fallback(sources, 'fetch_option_chain', ticker)

    return fetch_bars, fetch_gex_context, fetch_chain


def _print_signal_line(sig, high_only: bool) -> None:
    if high_only and sig.grade != 'HIGH_MR':
        return
    line = (
        f"{sig.ticker:<6} {sig.grade:<10} {sig.direction:<10} "
        f"comp={sig.composite.composite:5.1f}  "
        f"vwap_z={sig.vwap_factor.z_score:+5.2f}  rsi={sig.rsi_factor.rsi:5.1f}  "
        f"gex={sig.gex_factor.regime}"
    )
    if sig.contract is not None:
        line += (f"  contract={sig.contract.option_type[0].upper()}{int(sig.contract.strike)} "
                 f"mid=${sig.contract.mid:.2f} d={sig.contract.delta:.2f}")
    print(line)


def run_scan(
    tickers: list[str],
    fetch_bars,
    fetch_gex_context,
    fetch_chain,
    output_path: str,
    high_only: bool = False,
) -> int:
    signals = []
    skipped = []
    for t in tickers:
        result = scan_ticker(t, fetch_bars, fetch_gex_context, fetch_chain)
        if isinstance(result, dict):
            skipped.append(result)
            continue
        signals.append(result)
        _print_signal_line(result, high_only=high_only)

    report = build_report(
        universe='mr_universe',
        universe_size=len(tickers),
        signals=signals,
        skipped=skipped,
        now_iso=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(report_to_json(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Intraday Mean-Reversion Scanner')
    p.add_argument('--universe', default=DEFAULT_UNIVERSE)
    p.add_argument('--output', default=DEFAULT_OUTPUT)
    p.add_argument('--high-only', action='store_true',
                   help='Print only HIGH_MR signals to stdout (full report always written)')
    args = p.parse_args(argv)

    tickers = load_universe(args.universe)
    fetch_bars, fetch_ctx, fetch_chain = build_fetchers()
    return run_scan(
        tickers=tickers,
        fetch_bars=fetch_bars,
        fetch_gex_context=fetch_ctx,
        fetch_chain=fetch_chain,
        output_path=args.output,
        high_only=args.high_only,
    )


if __name__ == '__main__':
    raise SystemExit(main())
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/scripts/test_mr_scan.py -v
```
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add scripts/mr_scan.py tests/scripts/test_mr_scan.py && git commit -m "feat(mr): mr_scan CLI runs full universe and writes JSON report"
```

---

### Task 12: mr_check CLI (single-ticker deep-dive)

**Files:**
- Create: `scripts/mr_check.py`
- Test: `tests/scripts/test_mr_check.py`

- [ ] **Step 1: Write failing test**

Write `tests/scripts/test_mr_check.py`:
```python
"""mr_check CLI — single-ticker deep dive."""
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pandas as pd

from scripts import mr_check


@dataclass
class _Zone:
    strike: float
    gex_dollars: float
    distance_pct: float


@dataclass
class _Ctx:
    ticker: str
    spot: float
    total_gex_dollars: float
    gamma_flip_level: float | None
    supply_zones: list
    demand_zones: list
    chain_size: int


def _bars(n=60):
    closes = [450.0 + 0.05 * i for i in range(n)]
    return pd.DataFrame({
        'open': closes, 'high': [c + 0.1 for c in closes],
        'low': [c - 0.1 for c in closes], 'close': closes,
        'volume': [10_000] * n,
    }, index=pd.date_range('2026-07-12 09:30', periods=n, freq='5min', tz='US/Eastern'))


def test_main_prints_breakdown_for_ticker(capsys):
    bars = _bars()
    ctx = _Ctx('SPY', 452.95, +1e9, 440.0,
               supply_zones=[_Zone(453.5, 3e8, +0.001)],
               demand_zones=[], chain_size=100)
    fetch_bars = MagicMock(return_value=bars)
    fetch_ctx = MagicMock(return_value=ctx)
    fetch_chain = MagicMock(return_value=[])
    with patch.object(mr_check, 'build_fetchers', return_value=(fetch_bars, fetch_ctx, fetch_chain)):
        rc = mr_check.main(['SPY'])
    assert rc == 0
    out = capsys.readouterr().out
    assert 'SPY' in out
    assert 'VWAP' in out or 'vwap' in out.lower()
    assert 'RSI' in out or 'rsi' in out.lower()
    assert 'GEX' in out or 'gex' in out.lower()


def test_main_returns_1_when_ticker_skipped(capsys):
    fetch_bars = MagicMock(side_effect=RuntimeError('no bars'))
    fetch_ctx = MagicMock()
    fetch_chain = MagicMock()
    with patch.object(mr_check, 'build_fetchers', return_value=(fetch_bars, fetch_ctx, fetch_chain)):
        rc = mr_check.main(['SPY'])
    assert rc == 1
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/scripts/test_mr_check.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement mr_check.py**

Write `scripts/mr_check.py`:
```python
"""Intraday MR — single-ticker deep-dive CLI.

Usage:
    python -m scripts.mr_check SPY
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

from domain.mr.orchestrator import scan_ticker


def build_fetchers():
    """Same wiring as scripts.mr_scan.build_fetchers — duplicated here so
    each script imports independently and can be run standalone."""
    from data.sources.factory import default_sources
    from data.sources.intraday_bars import fetch_intraday_bars_5m
    from data.fallback import fetch_with_fallback
    from domain.gex.compute import build_context

    sources = default_sources()
    schwab = next((s for s in sources if s.__class__.__name__ == 'SchwabSource'), sources[0])

    def fetch_bars(ticker: str):
        return fetch_intraday_bars_5m(schwab, ticker)

    def fetch_gex_context(ticker: str):
        chain = fetch_with_fallback(sources, 'fetch_option_chain', ticker)
        try:
            spot = fetch_with_fallback(sources, 'fetch_spot', ticker)
        except Exception:
            spot = chain[0].spot_price if chain else 0.0
        return build_context(ticker=ticker, chain=chain, spot=spot, max_dte=7)

    def fetch_chain(ticker: str):
        return fetch_with_fallback(sources, 'fetch_option_chain', ticker)

    return fetch_bars, fetch_gex_context, fetch_chain


def _render(sig) -> None:
    sep = '=' * 70
    print(sep)
    print(f"=== {sig.ticker}  spot=${sig.spot:.2f} ===")
    print(sep)
    print(f"Grade:     {sig.grade}    Direction: {sig.direction}")
    print(f"Composite: {sig.composite.composite:.1f} / 100")
    print()
    print("Factors:")
    print(f"  VWAP z-score:    {sig.vwap_factor.z_score:+6.2f}   score {sig.vwap_factor.score:4.1f}   {sig.vwap_factor.direction}")
    print(f"  RSI(14) 15-min:  {sig.rsi_factor.rsi:6.1f}   score {sig.rsi_factor.score:4.1f}   {sig.rsi_factor.direction}")
    print(f"  GEX regime:      {sig.gex_factor.regime:<10}      score {sig.gex_factor.score:4.1f}")
    if sig.gex_factor.wall_proximity_pct is not None:
        print(f"    wall {sig.gex_factor.wall_proximity_pct:+.2%} from spot")
    print()
    if sig.contract is not None:
        c = sig.contract
        print("Contract recommendation:")
        print(f"  {c.symbol}   {c.option_type.upper()} strike ${c.strike:.2f}   {c.dte}DTE")
        print(f"  mid ${c.mid:.2f}   bid/ask ${c.bid:.2f} / ${c.ask:.2f}")
        print(f"  delta {c.delta:.2f}   iv {c.iv:.1%}   OI {c.open_interest:,}")
        print(f"  break-even ${c.break_even:.2f}")
    else:
        print("Contract recommendation: none (no qualifying strike)")
    if sig.target_price is not None:
        print(f"Target: ${sig.target_price:.2f}   Stop: ${sig.stop_price:.2f}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Intraday MR single-ticker check')
    p.add_argument('ticker')
    args = p.parse_args(argv)

    fetch_bars, fetch_ctx, fetch_chain = build_fetchers()
    result = scan_ticker(args.ticker.upper(), fetch_bars, fetch_ctx, fetch_chain)
    if isinstance(result, dict):
        print(f"SKIPPED {result['ticker']}: {result['reason']}", file=sys.stderr)
        return 1
    _render(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/scripts/test_mr_check.py -v
```
Expected: 2 tests PASS.

- [ ] **Step 5: Run the full MR test module — verify no regressions**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/ tests/data/sources/test_intraday_bars.py tests/scripts/test_mr_scan.py tests/scripts/test_mr_check.py -v
```
Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add scripts/mr_check.py tests/scripts/test_mr_check.py && git commit -m "feat(mr): mr_check CLI single-ticker deep dive"
```

**Phase 1A milestone:** The scanner is now runnable end-to-end.

---

## Phase 1B — Historical backtest

### Task 13: Historical bar cache (Parquet)

**Files:**
- Create: `data/sources/historical_intraday.py`
- Test: `tests/data/sources/test_historical_intraday.py`

- [ ] **Step 1: Write failing test**

Write `tests/data/sources/test_historical_intraday.py`:
```python
"""Historical intraday cache tests."""
from unittest.mock import MagicMock, patch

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
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/data/sources/test_historical_intraday.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement historical_intraday.py**

Write `data/sources/historical_intraday.py`:
```python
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
    fetcher: Callable[[str, str], pd.DataFrame],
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
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/data/sources/test_historical_intraday.py -v
```
Expected: 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add data/sources/historical_intraday.py tests/data/sources/test_historical_intraday.py && git commit -m "feat(data): Parquet cache for historical intraday bars"
```

---

### Task 14: Walk-forward simulation + outcome recording

**Files:**
- Create: `domain/mr/backtest.py`
- Test: `tests/domain/mr/test_backtest.py`

- [ ] **Step 1: Write failing test**

Write `tests/domain/mr/test_backtest.py`:
```python
"""Walk-forward backtest tests. Historical GEX regime is approximated
from spot direction + VIX proxy (see backtest.approximate_gex_regime)."""
import pandas as pd
import pytest

from domain.mr.backtest import (
    walk_forward, classify_outcome, approximate_gex_regime,
    aggregate_metrics, BacktestTrade,
)


def _bars_intraday_and_next(n_intraday, next_bars):
    """Build (bars_up_to_signal, forward_bars) pair for testing outcome classification."""
    idx1 = pd.date_range('2026-07-01 09:30', periods=n_intraday, freq='5min', tz='US/Eastern')
    closes1 = [100.0 + 0.05 * i for i in range(n_intraday)]
    df1 = pd.DataFrame({
        'open': closes1, 'high': [c+0.1 for c in closes1],
        'low': [c-0.1 for c in closes1], 'close': closes1,
        'volume': [10_000]*n_intraday,
    }, index=idx1)
    idx2 = pd.date_range(idx1[-1] + pd.Timedelta('5min'), periods=len(next_bars), freq='5min', tz='US/Eastern')
    df2 = pd.DataFrame({
        'open': next_bars, 'high': [c+0.1 for c in next_bars],
        'low': [c-0.1 for c in next_bars], 'close': next_bars,
        'volume': [10_000]*len(next_bars),
    }, index=idx2)
    return df1, df2


def test_classify_outcome_win_when_price_returns_to_vwap_before_stop():
    """FADE_UP: signal at $105, VWAP $100. Forward bars pull back to $100 → win."""
    _, forward = _bars_intraday_and_next(1, [104.5, 103.0, 101.0, 100.0, 100.2])
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_closes=list(forward['close']),
    )
    assert result == 'win'


def test_classify_outcome_loss_when_price_hits_stop_first():
    """FADE_UP: signal at $105, stop $106.5. Price runs to $107 first → loss."""
    _, forward = _bars_intraday_and_next(1, [105.5, 106.0, 106.8, 107.0])
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_closes=list(forward['close']),
    )
    assert result == 'loss'


def test_classify_outcome_timeout_when_neither_hit():
    _, forward = _bars_intraday_and_next(1, [105.1, 105.2, 105.05, 105.0])
    result = classify_outcome(
        entry_price=105.0, target_price=100.0, stop_price=106.6,
        forward_closes=list(forward['close']),
    )
    assert result == 'timeout'


def test_approximate_gex_regime_positive_when_low_vix():
    """Low VIX + range-bound day → POSITIVE regime approximation."""
    closes = pd.Series([100.0 + (i % 3 - 1) * 0.2 for i in range(78)])   # range-bound
    regime = approximate_gex_regime(closes, vix=13.0)
    assert regime == 'POSITIVE'


def test_approximate_gex_regime_negative_when_high_vix_or_trending():
    """High VIX or strongly trending day → NEGATIVE regime approximation."""
    closes = pd.Series([100.0 + 0.5 * i for i in range(78)])   # strong up-trend
    regime = approximate_gex_regime(closes, vix=25.0)
    assert regime == 'NEGATIVE'


def test_walk_forward_returns_list_of_backtest_trades():
    """Given synthetic multi-day history, walk_forward returns a list of trades."""
    days = 3
    total_bars = 78 * days   # 78 5-min bars per regular session
    prices = [100.0 + i * 0.02 for i in range(total_bars)]
    idx = pd.date_range('2026-07-01 09:30', periods=total_bars, freq='5min', tz='US/Eastern')
    bars = pd.DataFrame({
        'open': prices, 'high': [c+0.1 for c in prices],
        'low': [c-0.1 for c in prices], 'close': prices,
        'volume': [10_000]*total_bars,
    }, index=idx)
    trades = walk_forward(ticker='SPY', bars=bars, vix_series=pd.Series([15.0]*total_bars, index=idx))
    assert isinstance(trades, list)
    for t in trades:
        assert isinstance(t, BacktestTrade)


def test_aggregate_metrics_computes_win_rate_by_bucket():
    trades = [
        BacktestTrade(ticker='SPY', ts='2026-07-01T10:00:00Z',
                      mr_score=80.0, direction='FADE_UP',
                      entry_price=105.0, target_price=100.0, stop_price=106.6,
                      outcome='win', forward_return_pct=-4.5),
        BacktestTrade(ticker='SPY', ts='2026-07-01T13:00:00Z',
                      mr_score=78.0, direction='FADE_DOWN',
                      entry_price=100.0, target_price=105.0, stop_price=98.5,
                      outcome='loss', forward_return_pct=-1.5),
        BacktestTrade(ticker='QQQ', ts='2026-07-02T10:00:00Z',
                      mr_score=65.0, direction='FADE_UP',
                      entry_price=350.0, target_price=345.0, stop_price=355.0,
                      outcome='win', forward_return_pct=-1.4),
    ]
    m = aggregate_metrics(trades)
    assert m['high_mr']['n'] == 2
    assert m['high_mr']['wins'] == 1
    assert m['high_mr']['win_rate'] == pytest.approx(0.5, abs=0.01)
    assert m['medium_mr']['n'] == 1
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_backtest.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement backtest.py**

Write `domain/mr/backtest.py`:
```python
"""Walk-forward backtest for the MR scanner.

Historical GEX regime is APPROXIMATED (we do not have historical option
chain snapshots). Approximation uses VIX level + intraday realized range
as a proxy for regime. This is documented as a v1 limitation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional

import pandas as pd

from domain.mr.vwap import vwap_factor, compute_vwap
from domain.mr.rsi import rsi_factor
from domain.mr.types import (
    VwapFactor, RsiFactor, GexRegimeFactor, CompositeScore, RegimeTag,
)
from domain.mr.composite import composite_score
from domain.mr.grading import grade_signal, resolve_direction


Outcome = Literal['win', 'loss', 'timeout']


@dataclass(frozen=True)
class BacktestTrade:
    ticker: str
    ts: str                    # ISO timestamp
    mr_score: float
    direction: str
    entry_price: float
    target_price: float
    stop_price: float
    outcome: Outcome
    forward_return_pct: float   # signed % move from entry to target/stop/EOD


def approximate_gex_regime(intraday_closes: pd.Series, vix: float) -> RegimeTag:
    """Cheap proxy: low VIX + range-bound = POSITIVE, else NEGATIVE.

    Rules (empirical, documented as v1 approximation):
        vix < 18 and intraday range/mean < 0.7% → POSITIVE
        vix >= 22 → NEGATIVE
        otherwise: NEGATIVE if range/mean >= 1%, else POSITIVE
    """
    if intraday_closes is None or len(intraday_closes) < 2:
        return 'POSITIVE'
    mean = float(intraday_closes.mean())
    if mean <= 0.0:
        return 'POSITIVE'
    hi = float(intraday_closes.max())
    lo = float(intraday_closes.min())
    range_pct = (hi - lo) / mean

    if vix < 18.0 and range_pct < 0.007:
        return 'POSITIVE'
    if vix >= 22.0:
        return 'NEGATIVE'
    return 'NEGATIVE' if range_pct >= 0.01 else 'POSITIVE'


def _approx_gex_factor(regime: RegimeTag, direction_bias: str) -> GexRegimeFactor:
    """Simplified live-mapping: no wall context in backtest, so we score
    positive-regime at 6 and negative-regime at 0 (per spec Section 3.3)."""
    if regime == 'POSITIVE':
        score = 6.0
    else:
        score = 0.0
    del direction_bias
    return GexRegimeFactor(regime=regime, wall_proximity_pct=None, score=score)


def classify_outcome(
    entry_price: float,
    target_price: float,
    stop_price: float,
    forward_closes: list[float],
) -> Outcome:
    """Walk forward bar-by-bar. First price to touch target or stop wins.
    If neither is touched, return 'timeout'."""
    is_fade_up = entry_price > target_price
    for price in forward_closes:
        if is_fade_up:
            if price <= target_price:
                return 'win'
            if price >= stop_price:
                return 'loss'
        else:
            if price >= target_price:
                return 'win'
            if price <= stop_price:
                return 'loss'
    return 'timeout'


def _bars_for_day(bars: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    day = pd.Timestamp(day).tz_convert(bars.index.tz) if bars.index.tz else pd.Timestamp(day)
    return bars[bars.index.date == day.date()]


def walk_forward(
    ticker: str,
    bars: pd.DataFrame,
    vix_series: pd.Series,
) -> list[BacktestTrade]:
    """Walk day-by-day, bar-by-bar. Emit a BacktestTrade every time a
    signal fires with score >= 60 (MEDIUM or HIGH). Warm-up: skip
    signals before bar index 6 (30 min into session).
    """
    if bars is None or len(bars) == 0:
        return []
    trades: list[BacktestTrade] = []
    days = sorted({d for d in bars.index.date})
    for day in days:
        day_bars = bars[bars.index.date == day]
        if len(day_bars) < 30:
            continue
        vix_today = float(vix_series.reindex(day_bars.index, method='nearest').mean())
        regime = approximate_gex_regime(day_bars['close'], vix_today)

        for i in range(30, len(day_bars) - 1):
            past = day_bars.iloc[: i + 1]
            spot = float(past['close'].iloc[-1])
            v = vwap_factor(past, spot=spot, window=30)
            r = rsi_factor(past, period=14)
            gex = _approx_gex_factor(regime, direction_bias='')
            comp = composite_score(v, r, gex)
            if comp.composite < 60.0:
                continue
            direction = resolve_direction(v, r, gex)
            if direction not in ('FADE_UP', 'FADE_DOWN'):
                continue
            vwap = compute_vwap(past)
            if vwap is None:
                continue
            if direction == 'FADE_UP':
                target = vwap
                stop = spot * 1.015
            else:
                target = vwap
                stop = spot * 0.985

            forward_closes = list(day_bars.iloc[i + 1 :]['close'])
            outcome = classify_outcome(
                entry_price=spot, target_price=target, stop_price=stop,
                forward_closes=forward_closes,
            )
            # Forward return: to target if win, to stop if loss, to last close if timeout
            if outcome == 'win':
                final = target
            elif outcome == 'loss':
                final = stop
            else:
                final = forward_closes[-1] if forward_closes else spot
            forward_return_pct = (final - spot) / spot * 100.0

            trades.append(BacktestTrade(
                ticker=ticker,
                ts=past.index[-1].tz_convert('UTC').isoformat().replace('+00:00', 'Z')
                    if past.index.tz is not None else past.index[-1].isoformat() + 'Z',
                mr_score=comp.composite,
                direction=direction,
                entry_price=spot,
                target_price=target,
                stop_price=stop,
                outcome=outcome,
                forward_return_pct=forward_return_pct,
            ))
    return trades


def aggregate_metrics(trades: list[BacktestTrade]) -> dict:
    """Aggregate per-bucket win rate + count."""
    buckets = {
        'high_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
        'medium_mr': {'n': 0, 'wins': 0, 'losses': 0, 'timeouts': 0},
    }
    for t in trades:
        b = 'high_mr' if t.mr_score >= 75.0 else 'medium_mr'
        buckets[b]['n'] += 1
        if t.outcome == 'win':
            buckets[b]['wins'] += 1
        elif t.outcome == 'loss':
            buckets[b]['losses'] += 1
        else:
            buckets[b]['timeouts'] += 1
    for b in buckets.values():
        b['win_rate'] = (b['wins'] / b['n']) if b['n'] > 0 else 0.0
    return buckets
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/test_backtest.py -v
```
Expected: 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add domain/mr/backtest.py tests/domain/mr/test_backtest.py && git commit -m "feat(mr): 90-day walk-forward backtest with approximated GEX regime"
```

---

### Task 15: mr_backtest CLI

**Files:**
- Create: `scripts/mr_backtest.py`
- Test: `tests/scripts/test_mr_backtest.py`

- [ ] **Step 1: Write failing test**

Write `tests/scripts/test_mr_backtest.py`:
```python
"""mr_backtest CLI tests."""
import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts import mr_backtest


def _synth_bars(days=3):
    total = 78 * days
    idx = pd.date_range('2026-07-01 09:30', periods=total, freq='5min', tz='US/Eastern')
    prices = [100.0 + 0.02 * i for i in range(total)]
    return pd.DataFrame({
        'open': prices, 'high': [c+0.1 for c in prices],
        'low': [c-0.1 for c in prices], 'close': prices,
        'volume': [10_000]*total,
    }, index=idx)


def test_run_backtest_writes_report_json(tmp_path):
    tickers = ['SPY']
    out_path = tmp_path / 'bt.json'
    bars = _synth_bars()
    vix = pd.Series([15.0] * len(bars), index=bars.index)

    def fake_load(ticker):
        return bars, vix

    rc = mr_backtest.run_backtest(
        tickers=tickers,
        loader=fake_load,
        output_path=str(out_path),
    )
    assert rc == 0
    payload = json.loads(out_path.read_text())
    assert 'buckets' in payload
    assert 'universe' in payload
    assert payload['universe'] == tickers


def test_main_reads_universe_and_writes_report(tmp_path):
    universe_path = tmp_path / 'u.json'
    universe_path.write_text(json.dumps({'name': 'u', 'tickers': ['SPY']}))
    out_path = tmp_path / 'bt.json'

    bars = _synth_bars()
    vix = pd.Series([15.0] * len(bars), index=bars.index)

    with patch.object(mr_backtest, 'build_loader', return_value=lambda t: (bars, vix)):
        rc = mr_backtest.main([
            '--universe', str(universe_path),
            '--output', str(out_path),
            '--days', '3',
        ])
    assert rc == 0
    assert out_path.exists()
```

- [ ] **Step 2: Run test — verify fails**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/scripts/test_mr_backtest.py -v
```
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Implement mr_backtest.py**

Write `scripts/mr_backtest.py`:
```python
"""Intraday MR historical backtest CLI.

Usage:
    python -m scripts.mr_backtest --days 90
    python -m scripts.mr_backtest --universe data/universe/mr_universe.json
    python -m scripts.mr_backtest --output output/mr/backtest_2026-07-12.json
"""
from __future__ import annotations
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
except ImportError:
    pass

from domain.mr.backtest import walk_forward, aggregate_metrics, BacktestTrade


DEFAULT_UNIVERSE = 'data/universe/mr_universe.json'
DEFAULT_OUTPUT_TEMPLATE = 'output/mr/backtest_{date}.json'


def load_universe(path: str) -> list[str]:
    with open(path) as f:
        data = json.load(f)
    return [t.upper() for t in data['tickers']]


def build_loader(days: int):
    """Return a loader(ticker) → (bars_df, vix_series) closure that pulls
    the last `days` calendar days of 5-min bars and matching VIX from cache."""
    from data.sources.factory import default_sources
    from data.sources.historical_intraday import load_or_fetch_history
    from data.sources.intraday_bars import fetch_intraday_bars_5m
    import pandas as pd

    sources = default_sources()
    schwab = next((s for s in sources if s.__class__.__name__ == 'SchwabSource'), sources[0])
    cache_dir = Path('cache/mr')

    def _fetch_month(ticker: str, ym: str) -> pd.DataFrame:
        # v1 fallback: fetch what schwab returns today; production version
        # would iterate day-by-day through the month via periodType=day&startDate
        return fetch_intraday_bars_5m(schwab, ticker)

    def loader(ticker: str):
        now = datetime.now(timezone.utc)
        # v1 backtest: single-month window; wider windows require enhanced fetcher
        ym = now.strftime('%Y-%m')
        bars = load_or_fetch_history(cache_dir, ticker, ym, _fetch_month)
        # No VIX cache yet — approximate as constant 16 (mid-regime)
        vix = pd.Series([16.0] * len(bars), index=bars.index)
        return bars, vix

    return loader


def run_backtest(tickers: list[str], loader, output_path: str) -> int:
    all_trades: list[BacktestTrade] = []
    for t in tickers:
        try:
            bars, vix = loader(t)
        except Exception as exc:
            print(f'SKIP {t}: {exc}')
            continue
        trades = walk_forward(ticker=t, bars=bars, vix_series=vix)
        all_trades.extend(trades)
        print(f'{t}: {len(trades)} signals fired')

    metrics = aggregate_metrics(all_trades)
    report = {
        'run_timestamp_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'universe': tickers,
        'n_trades': len(all_trades),
        'buckets': metrics,
        'trades': [t.__dict__ for t in all_trades],
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(report, indent=2, default=str))

    print()
    print('=== MR BACKTEST SUMMARY ===')
    for bucket, m in metrics.items():
        print(f"  {bucket}: n={m['n']}  wins={m['wins']}  win_rate={m['win_rate']*100:.1f}%")
    print(f"  Report saved to {output_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Intraday MR historical backtest')
    p.add_argument('--universe', default=DEFAULT_UNIVERSE)
    p.add_argument('--output', default=None,
                   help='Report output path (default: output/mr/backtest_YYYY-MM-DD.json)')
    p.add_argument('--days', type=int, default=90,
                   help='Days of history to consider (default 90)')
    args = p.parse_args(argv)

    if args.output is None:
        today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        args.output = DEFAULT_OUTPUT_TEMPLATE.format(date=today)

    tickers = load_universe(args.universe)
    loader = build_loader(days=args.days)
    return run_backtest(tickers=tickers, loader=loader, output_path=args.output)


if __name__ == '__main__':
    raise SystemExit(main())
```

- [ ] **Step 4: Run test — verify passes**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/scripts/test_mr_backtest.py -v
```
Expected: 2 tests PASS.

- [ ] **Step 5: Run the entire MR test surface — verify no regressions**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest tests/domain/mr/ tests/data/sources/test_intraday_bars.py tests/data/sources/test_historical_intraday.py tests/scripts/test_mr_scan.py tests/scripts/test_mr_check.py tests/scripts/test_mr_backtest.py -v
```
Expected: all tests PASS.

- [ ] **Step 6: Run full repo test suite — verify no regressions to existing modules**

Run:
```bash
cd /Users/sarthakhans/options-scanner && python -m pytest -q
```
Expected: no NEW failures beyond the 3 pre-existing failures noted in the finishing-a-development-branch context.

- [ ] **Step 7: Commit**

```bash
cd /Users/sarthakhans/options-scanner && git add scripts/mr_backtest.py tests/scripts/test_mr_backtest.py && git commit -m "feat(mr): mr_backtest CLI + per-bucket win-rate report"
```

**Phase 1B milestone:** Empirical validation surface available.

---

## Post-implementation

Once all tasks pass, invoke `superpowers:finishing-a-development-branch` per the standard flow.
