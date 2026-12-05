"""Tests for the backtester institutional cost model (slippage/swap/latency).

Import-safe: skips when pandas/numpy are unavailable.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")

from src.core.constants import SignalDirection
from src.core.schemas import TradeSignal
from src.trading.backtester import BacktestEngine


def _signal(direction: int, lot: float, ts: datetime) -> TradeSignal:
    return TradeSignal(
        symbol="XAUUSD",
        direction=direction,
        entry_price=2000.0,
        stop_loss=1990.0,
        take_profit=2020.0,
        lot_size=lot,
        algorithm="test",
        confidence=0.8,
        timestamp=ts,
    )


def test_cost_model_applies_commission_swap_and_slippage():
    engine = BacktestEngine(
        symbol="XAUUSD",
        spread=0.0001,
        commission_per_lot=7.0,
        slippage=0.5,
        swap_per_lot_per_day=10.0,
    )
    entry_time = datetime(2026, 1, 1, tzinfo=UTC)
    exit_time = entry_time + timedelta(days=1)
    trade = {
        "signal": _signal(SignalDirection.BUY, lot=0.1, ts=entry_time),
        "entry_price": 2000.0,
        "mae": 0.0,
        "mfe": 0.0,
        "exit_abs_idx": 1,
        "exit_price": 2010.0,
        "exit_time": exit_time,
    }

    engine._record_trade(trade, exit_price=2010.0, exit_time=exit_time)

    # exit_price_adj = 2010 - (spread/2 + slippage) = 2010 - 0.50005
    # raw_pnl = (2009.49995 - 2000) * 0.1 * 100 = 94.9995
    # commission = 0.7, swap = 0.1 * 10 * 1 day = 1.0
    expected_pnl = 94.9995 - 0.7 - 1.0
    assert engine.trades[-1].pnl == pytest.approx(expected_pnl, rel=1e-6)
    # total_costs = commission + swap + slippage_cost(2*0.5*0.1*100=10)
    assert engine.total_costs == pytest.approx(0.7 + 1.0 + 10.0, rel=1e-6)
    assert engine.balance == pytest.approx(10000.0 + expected_pnl, rel=1e-6)


def test_zero_costs_match_legacy_behaviour():
    engine = BacktestEngine(symbol="XAUUSD", commission_per_lot=7.0)
    entry_time = datetime(2026, 1, 1, tzinfo=UTC)
    exit_time = entry_time + timedelta(hours=1)
    trade = {
        "signal": _signal(SignalDirection.SELL, lot=0.1, ts=entry_time),
        "entry_price": 2000.0,
        "mae": 0.0,
        "mfe": 0.0,
        "exit_abs_idx": 1,
        "exit_price": 1990.0,
        "exit_time": exit_time,
    }
    engine._record_trade(trade, exit_price=1990.0, exit_time=exit_time)
    # Only commission (0.7) is charged; no slippage/swap.
    assert engine.total_costs == pytest.approx(0.7, rel=1e-6)


def test_latency_converts_to_price_offset():
    engine = BacktestEngine(
        symbol="XAUUSD", latency_ms=1000.0, latency_cost_per_second=0.1
    )
    assert engine._latency_slippage == pytest.approx(0.1)


def test_report_includes_total_costs():
    engine = BacktestEngine(symbol="XAUUSD")
    report = engine._calculate_performance()
    assert hasattr(report, "total_costs")
    assert report.total_costs == 0.0