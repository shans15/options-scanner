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
