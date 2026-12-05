"""Tests for the online model monitor (pure-Python, no heavy deps)."""

from __future__ import annotations

import math

import pytest

from src.core.constants import SignalDirection
from src.monitoring.model_monitor import OnlineModelMonitor

BUY = SignalDirection.BUY
SELL = SignalDirection.SELL


def test_records_and_snapshot():
    monitor = OnlineModelMonitor(min_samples=1)
    monitor.record("m", BUY, BUY, confidence=0.8, profit=10.0)
    snap = monitor.snapshot("m")["m"]
    assert snap["samples"] == 1
    assert snap["win_rate"] == pytest.approx(1.0)
    assert snap["enabled"] is True


def test_profit_factor_inf_serializes_to_none():
    monitor = OnlineModelMonitor(min_samples=1)
    monitor.record("m", BUY, BUY, confidence=0.9, profit=5.0)  # no losses -> inf PF
    snap = monitor.snapshot("m")["m"]
    assert snap["profit_factor"] is None


def test_min_samples_guard_before_disable():
    monitor = OnlineModelMonitor(min_samples=5, min_win_rate=0.9)
    for _ in range(3):
        monitor.record("m", BUY, SELL, confidence=0.9, profit=-1.0)
    # Below min_samples: must not disable yet.
    assert monitor.update("m") is False
    assert monitor.is_enabled("m") is True


def test_auto_disable_on_low_win_rate():
    monitor = OnlineModelMonitor(min_samples=5, min_win_rate=0.5)
    for _ in range(10):
        monitor.record("m", BUY, SELL, confidence=0.9, profit=-1.0)
    assert monitor.update("m") is True
    assert monitor.is_enabled("m") is False
    assert "win_rate" in monitor.snapshot("m")["m"]["reason"]


def test_auto_disable_latches_until_reenabled():
    monitor = OnlineModelMonitor(min_samples=5, min_win_rate=0.5)
    for _ in range(10):
        monitor.record("m", BUY, SELL, confidence=0.9, profit=-1.0)
    monitor.update("m")
    assert monitor.is_enabled("m") is False
    # Even after good records, latch persists until explicit enable.
    monitor.record("m", BUY, BUY, confidence=0.9, profit=5.0)
    assert monitor.update("m") is True
    monitor.enable("m")
    assert monitor.is_enabled("m") is True


def test_profit_factor_threshold_disable():
    monitor = OnlineModelMonitor(min_samples=5, min_profit_factor=1.0, min_win_rate=0.0)
    for _ in range(10):
        monitor.record("m", BUY, SELL, confidence=0.5, profit=-2.0)
    assert monitor.update("m") is True
    assert "profit_factor" in monitor.snapshot("m")["m"]["reason"]


def test_drift_detection_disables():
    monitor = OnlineModelMonitor(min_samples=10, max_drift=0.3, min_win_rate=0.0,
                                 min_profit_factor=0.0, max_calibration_error=1.0)
    # First 8 correct, last 8 wrong -> strong negative drift.
    for _ in range(8):
        monitor.record("m", BUY, BUY, confidence=0.8, profit=1.0)
    for _ in range(8):
        monitor.record("m", BUY, SELL, confidence=0.8, profit=-1.0)
    assert monitor.update("m") is True
    assert "drift" in monitor.snapshot("m")["m"]["reason"]


def test_reset_clears_history():
    monitor = OnlineModelMonitor(min_samples=2)
    monitor.record("m", BUY, SELL, confidence=0.9, profit=-1.0)
    monitor.reset("m")
    assert monitor.snapshot("m")["m"]["samples"] == 0


def test_snapshot_all_models():
    monitor = OnlineModelMonitor(min_samples=1)
    monitor.record("a", BUY, BUY, confidence=0.7, profit=1.0)
    monitor.record("b", SELL, SELL, confidence=0.7, profit=1.0)
    snap = monitor.snapshot()
    assert set(snap.keys()) == {"a", "b"}
    assert all(v["samples"] == 1 for v in snap.values())


def test_profit_factor_finite_value():
    monitor = OnlineModelMonitor(min_samples=1)
    monitor.record("m", BUY, BUY, confidence=0.7, profit=3.0)
    monitor.record("m", BUY, SELL, confidence=0.7, profit=-1.0)
    pf = monitor.snapshot("m")["m"]["profit_factor"]
    assert pf == pytest.approx(3.0)
    assert not (isinstance(pf, float) and math.isinf(pf))
