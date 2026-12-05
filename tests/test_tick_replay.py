"""Tests for the tick/bar replay simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research.tick_replay import ReplayResult, ema_target, replay


def _bars(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = 2000.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close})


def test_ema_target_is_shifted_no_lookahead():
    close = np.linspace(2000, 2100, 100)
    target = ema_target(close, fast=10, slow=30)
    assert target[0] == 0.0  # first bar cannot act
    assert set(np.unique(target)).issubset({-1.0, 0.0, 1.0})


def test_flat_target_has_no_trades():
    bars = _bars()
    res = replay(bars, np.zeros(len(bars)))
    assert isinstance(res, ReplayResult)
    assert res.trades == 0
    assert res.net_pnl == 0.0


def test_costs_reduce_net_pnl():
    bars = _bars()
    target = ema_target(bars["close"].to_numpy(), 10, 30)
    res = replay(bars, target, spread=0.4, slippage=0.1, commission=7.0)
    assert res.costs > 0
    assert res.net_pnl == pytest.approx(res.gross_pnl - res.costs)


def test_zero_costs_equal_gross():
    bars = _bars()
    target = ema_target(bars["close"].to_numpy(), 10, 30)
    res = replay(bars, target, spread=0.0, slippage=0.0, commission=0.0)
    assert res.net_pnl == pytest.approx(res.gross_pnl)


def test_metrics_dict_keys():
    bars = _bars()
    res = replay(bars, ema_target(bars["close"].to_numpy(), 10, 30))
    d = res.to_dict()
    for k in ("bars", "trades", "net_pnl", "profit_factor", "max_drawdown", "sharpe"):
        assert k in d


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        replay(_bars(50), np.zeros(10))
