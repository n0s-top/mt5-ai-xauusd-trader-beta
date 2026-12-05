"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/data/live_stream.py

Real-time closed-bar stream from MetaTrader 5.

Polls the broker for the latest bars, yields only CLOSED candles (the forming
bar is dropped), and transparently reconnects after a connection loss. The
MT5 dependency is injectable so the stream can be tested without a terminal.

Author : triqbit
License: MIT
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

__all__ = ["MT5LiveStream"]

# A minimal rate record: time (epoch s), open, high, low, close, tick_volume.
Rate = dict


def _default_rates(symbol: str, timeframe: str, n: int) -> list[Rate]:
    import MetaTrader5 as mt5

    tf = {"M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15}[timeframe]
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, n)
    return [] if rates is None else [dict(zip(r.dtype.names, r, strict=False)) for r in rates]


class MT5LiveStream:
    """
    Yield closed bars in real time.

    Args:
        symbol: Broker symbol (e.g. ``XAUUSDc``).
        timeframe: ``M1``/``M5``/``M15``.
        poll: Seconds between polls.
        rates_fn: Injectable fetcher ``(symbol, timeframe, n) -> list[Rate]``.
        reconnect_fn: Injectable reconnect callable (default: MT5 initialize).
    """

    def __init__(
        self,
        symbol: str,
        timeframe: str = "M1",
        poll: float = 1.0,
        rates_fn: Callable[[str, str, int], list[Rate]] | None = None,
        reconnect_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.symbol = symbol
        self.timeframe = timeframe
        self.poll = poll
        self._rates_fn = rates_fn or _default_rates
        self._reconnect_fn = reconnect_fn
        self._last_time: int | None = None
        self._running = False

    def _reconnect(self) -> bool:
        if self._reconnect_fn is None:
            try:
                import MetaTrader5 as mt5

                return bool(mt5.initialize())
            except Exception:
                return False
        return bool(self._reconnect_fn())

    def closed_bars(self) -> list[Rate]:
        """Return newly closed bars since the previous call (forming bar dropped)."""
        try:
            rates = self._rates_fn(self.symbol, self.timeframe, 50)
        except Exception as exc:
            logger.warning("live_stream_fetch_failed: %s", exc)
            self._reconnect()
            return []

        if rates is None:
            logger.warning("live_stream_no_data_reconnecting")
            self._reconnect()
            return []
        if not rates:
            return []
        rates = sorted(rates, key=lambda r: r["time"])
        closed = rates[:-1]  # drop the forming bar
        if self._last_time is not None:
            closed = [r for r in closed if r["time"] > self._last_time]
        if closed:
            self._last_time = closed[-1]["time"]
        return closed

    def start(self) -> None:
        self._running = True
        self._reconnect()

    def stop(self) -> None:
        self._running = False

    def __iter__(self):
        self.start()
        try:
            while self._running:
                bars = self.closed_bars()
                if bars:
                    yield bars
                time.sleep(self.poll)
        finally:
            self.stop()
