from domain.copilot.trail_state import update_peak, load_peaks, dump_peaks

def test_update_peak_first_seen_is_current():
    assert update_peak(None, 0.5) == 0.5

def test_update_peak_keeps_higher():
    assert update_peak(1.0, 0.6) == 1.0

def test_update_peak_rises_to_new_high():
    assert update_peak(0.3, 0.7) == 0.7

def test_load_dump_round_trip():
    raw = {"SPXW  260728P07400000": 0.8, "NFLX  260821C00074000": -0.1}
    peaks = load_peaks(raw)
    assert peaks["NFLX  260821C00074000"] == -0.1
    assert dump_peaks(peaks) == {"SPXW  260728P07400000": 0.8, "NFLX  260821C00074000": -0.1}

def test_load_peaks_handles_empty():
    assert load_peaks({}) == {}
    assert load_peaks(None) == {}
