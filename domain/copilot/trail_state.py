from __future__ import annotations
from typing import Dict, Optional

def update_peak(prev_peak: Optional[float], current_pct: float) -> float:
    if prev_peak is None:
        return current_pct
    return max(prev_peak, current_pct)

def load_peaks(raw: dict) -> Dict[str, float]:
    return {str(k): float(v) for k, v in (raw or {}).items()}

def dump_peaks(peaks: Dict[str, float]) -> dict:
    return {str(k): float(v) for k, v in peaks.items()}
