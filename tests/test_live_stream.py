"""Tests for the real-time closed-bar stream (injectable fetcher, no MT5)."""

from __future__ import annotations

from src.data.live_stream import MT5LiveStream


def _bar(t, close=2000.0):
    return {"time": t, "open": close, "high": close + 1, "low": close - 1,
            "close": close, "tick_volume": 10}


def test_closed_bars_drop_forming_and_dedupe():
    # First fetch: two closed bars (t=1,2) + one forming (t=3).
    seq = [
        [_bar(1), _bar(2), _bar(3)],
        [_bar(2), _bar(3), _bar(4)],  # t=4 forming now; closed t=2,3
    ]
    calls = {"n": 0}

    def fetch(symbol, tf, n):
        i = min(calls["n"], len(seq) - 1)
        calls["n"] += 1
        return seq[i]

    stream = MT5LiveStream("XAUUSDc", "M1", rates_fn=fetch)
    first = stream.closed_bars()
    assert [b["time"] for b in first] == [1, 2]  # forming (3) dropped
    second = stream.closed_bars()
    assert [b["time"] for b in second] == [3]  # only new closed bar


def test_reconnect_on_fetch_error():
    state = {"reconnected": False}

    def fetch(symbol, tf, n):
        raise RuntimeError("boom")

    stream = MT5LiveStream(
        "XAUUSDc", "M1", rates_fn=fetch,
        reconnect_fn=lambda: state.__setitem__("reconnected", True) or True,
    )
    assert stream.closed_bars() == []
    assert state["reconnected"] is True


def test_empty_rates_returns_empty():
    stream = MT5LiveStream("XAUUSDc", "M1", rates_fn=lambda s, t, n: [])
    assert stream.closed_bars() == []
    assert stream._last_time is None
