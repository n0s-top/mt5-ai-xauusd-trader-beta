"""Tests for the SMC structure detector."""

from __future__ import annotations

import numpy as np
import pytest

from src.strategies.smc import SMCAnalyzer


def test_bullish_fvg_and_bos():
    high = np.array([10, 11, 12, 13, 14, 15], dtype=float)
    low = np.array([9, 10, 11, 12, 13, 14], dtype=float)
    close = np.array([9.5, 10.5, 11.5, 12.5, 13.5, 14.5], dtype=float)
    sig = SMCAnalyzer(swing=2).analyze(high, low, close)
    # low[5]=14 > high[3]=13 -> bullish FVG
    assert sig.has_bull_fvg is True
    assert sig.has_bear_fvg is False
    # close[5]=14.5 > max(high[2:5])=14 -> BOS up
    assert sig.bos_up is True
    assert sig.bos_down is False


def test_bearish_fvg():
    high = np.array([15, 14, 13, 12, 11, 10], dtype=float)
    low = np.array([14, 13, 12, 11, 10, 9], dtype=float)
    close = np.array([14.5, 13.5, 12.5, 11.5, 10.5, 9.5], dtype=float)
    sig = SMCAnalyzer(swing=2).analyze(high, low, close)
    # high[5]=10 < low[3]=11 -> bearish FVG
    assert sig.has_bear_fvg is True
    assert sig.has_bull_fvg is False


def test_short_series_returns_empty():
    sig = SMCAnalyzer(swing=5).analyze(
        np.array([1.0, 2.0]), np.array([0.5, 1.5]), np.array([0.8, 1.8])
    )
    assert sig.has_bull_fvg is False and sig.bos_up is False


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        SMCAnalyzer().analyze(
            np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])
        )
