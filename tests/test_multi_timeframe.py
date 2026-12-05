"""Tests for the multi-timeframe data provider (closed-candle alignment)."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.data.multi_timeframe import MultiTimeframeDataProvider


def _frame(start: str, periods: int, freq: str) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    return pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "tick_volume": 1}, index=idx
    )


def _provider(now: datetime) -> MultiTimeframeDataProvider:
    return MultiTimeframeDataProvider(
        {
            "M1": _frame("2026-01-01 00:00", 60, "1min"),
            "M5": _frame("2026-01-01 00:00", 12, "5min"),
            "M15": _frame("2026-01-01 00:00", 4, "15min"),
        },
        now=now,
    )


def test_cutoff_is_latest_common_closed_bar():
    now = datetime(2026, 1, 1, 0, 30, tzinfo=timezone.utc)
    provider = _provider(now)
    # M1 closed to 00:29, M5 to 00:25, M15 to 00:15 -> cutoff 00:15.
    assert provider.cutoff() == pd.Timestamp("2026-01-01 00:15", tz="UTC")


def test_snapshot_never_leaks_future_bars():
    now = datetime(2026, 1, 1, 0, 30, tzinfo=timezone.utc)
    snap = _provider(now).snapshot()
    cutoff = pd.Timestamp("2026-01-01 00:15", tz="UTC")
    for frame in snap.values():
        assert frame.index.max() <= cutoff
        # No forming/future candle is exposed.
        assert (frame.index <= cutoff).all()


def test_latest_returns_last_closed_bars():
    now = datetime(2026, 1, 1, 0, 30, tzinfo=timezone.utc)
    provider = _provider(now)
    last = provider.latest("M15", 1)
    assert last.index.max() == pd.Timestamp("2026-01-01 00:15", tz="UTC")


def test_missing_timeframe_raises():
    with pytest.raises(ValueError):
        MultiTimeframeDataProvider(
            {"M15": _frame("2026-01-01", 4, "15min"), "M5": _frame("2026-01-01", 12, "5min")},
            now=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )


def test_non_timezone_index_raises():
    idx = pd.date_range("2026-01-01", periods=4, freq="15min")
    bad = pd.DataFrame({"close": 1.0}, index=idx)
    with pytest.raises(ValueError):
        MultiTimeframeDataProvider(
            {
                "M1": bad,
                "M5": _frame("2026-01-01", 12, "5min"),
                "M15": _frame("2026-01-01", 4, "15min"),
            },
            now=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
