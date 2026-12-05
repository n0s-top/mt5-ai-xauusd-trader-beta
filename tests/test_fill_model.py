"""Tests for the realistic fill / cost model."""

from __future__ import annotations

import pytest

from src.trading.fill_model import BUY, SELL, FillModel


def test_buy_fill_includes_half_spread_and_slippage():
    fm = FillModel(spread=0.4, slippage=0.1, commission_per_lot=7.0, contract_size=100.0)
    res = fm.fill(BUY, 2000.0, 0.1)
    # adverse = 0.4/2 + 0.1 = 0.3
    assert res.price == pytest.approx(2000.3)
    assert res.slippage_cost == pytest.approx(3.0)
    assert res.commission == pytest.approx(0.7)


def test_sell_fill_moves_down():
    fm = FillModel(spread=0.4, slippage=0.1)
    res = fm.fill(SELL, 2000.0, 0.1)
    assert res.price == pytest.approx(1999.7)


def test_pnl_round_trip():
    fm = FillModel(spread=0.4, slippage=0.1, commission_per_lot=7.0, contract_size=100.0)
    # entry 2000.3, exit 2009.7 -> gross 94.0, minus 2x0.7 commission
    pnl = fm.pnl(BUY, 2000.0, 2010.0, 0.1)
    assert pnl == pytest.approx(92.6)


def test_zero_cost_pnl_is_gross():
    fm = FillModel()
    pnl = fm.pnl(BUY, 2000.0, 2010.0, 0.1)
    assert pnl == pytest.approx(100.0)


def test_invalid_side():
    with pytest.raises(ValueError):
        FillModel().fill(0, 2000.0, 0.1)
