"""Tests for the hybrid M15/M5/M1 signal engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategies.hybrid import BUY, HybridSignalEngine


def _frame(n, start, step):
    close = start + step * np.arange(n)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close})


def test_uptrend_all_votes_buy():
    m15 = _frame(300, 2000, 1.0)
    m5 = _frame(300, 2000, 1.0)
    m1 = _frame(300, 2000, 1.0)
    eng = HybridSignalEngine(min_confidence=0.6)
    d = eng.decide(m15, m5, m1)
    assert d.direction == BUY
    assert d.confidence == 1.0
    assert eng.should_trade(d) is True


def test_downtrend_not_buy():
    m15 = _frame(300, 3000, -1.0)
    m5 = _frame(300, 3000, -1.0)
    m1 = _frame(300, 3000, -1.0)
    d = HybridSignalEngine().decide(m15, m5, m1)
    assert d.direction != BUY


def test_min_confidence_gate():
    eng = HybridSignalEngine(min_confidence=1.0)
    d = eng.decide(_frame(300, 2000, 1.0), _frame(300, 2000, 1.0), _frame(300, 2000, 1.0))
    # confidence 1.0 meets the 1.0 gate
    assert eng.should_trade(d) is True
    strict = HybridSignalEngine(min_confidence=1.01)
    assert strict.should_trade(d) is False


def test_votes_dict_present():
    d = HybridSignalEngine().decide(_frame(300, 2000, 1.0), _frame(300, 2000, 1.0), _frame(300, 2000, 1.0))
    assert set(d.votes.keys()) == {"M15", "M5", "M1"}
