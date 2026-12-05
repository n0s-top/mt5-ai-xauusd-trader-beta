"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/data/multi_timeframe.py

Multi-timeframe data provider for the M15 / M5 / M1 configuration.

Solves the look-ahead / data-sparsity problem of resampling a single timeframe
downwards: each timeframe is supplied as its OWN real candle series, and only
CLOSED candles up to a common cutoff are exposed. This guarantees that a signal
generated "now" never sees a candle that has not closed yet on any timeframe.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Optional

import pandas as pd

__all__ = ["TF_MINUTES", "MultiTimeframeDataProvider"]

# Canonical timeframe -> bar duration in minutes.
TF_MINUTES: Dict[str, int] = {"M1": 1, "M5": 5, "M15": 15}


class MultiTimeframeDataProvider:
    """
    Aligns independent per-timeframe candle sources to a common closed cutoff.

    Args:
        sources: Mapping ``{"M15": df, "M5": df, "M1": df}`` where each frame is
            indexed by tz-aware UTC timestamps and has OHLCV columns.
        primary: The decision timeframe (trend filter), default ``"M15"``.
        now: Reference "current" time for closed-bar detection. When ``None`` the
            last bar of each source is treated as forming and dropped.

    Raises:
        ValueError: If a required timeframe is missing or timestamps are not
            tz-aware UTC.
    """

    def __init__(
        self,
        sources: Dict[str, pd.DataFrame],
        primary: str = "M15",
        now: Optional[datetime] = None,
    ) -> None:
        missing = [tf for tf in TF_MINUTES if tf not in sources]
        if missing:
            raise ValueError(f"Missing timeframe sources: {missing}")
        if primary not in TF_MINUTES:
            raise ValueError(f"Unknown primary timeframe: {primary}")

        self.primary = primary
        self.now = now or datetime.now(timezone.utc)
        self._sources: Dict[str, pd.DataFrame] = {}
        for tf, frame in sources.items():
            data = frame.copy()
            if not isinstance(data.index, pd.DatetimeIndex) or data.index.tz is None:
                raise ValueError(f"{tf} index must be a tz-aware DatetimeIndex")
            self._sources[tf] = data.sort_index()

    def _closed(self, tf: str) -> pd.DataFrame:
        """Return only closed candles for a timeframe."""
        data = self._sources[tf]
        if data.empty:
            return data
        duration = pd.Timedelta(minutes=TF_MINUTES[tf])
        cutoff = pd.Timestamp(self.now)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        closed = data.index + duration <= cutoff
        return data.loc[closed]

    def cutoff(self) -> pd.Timestamp:
        """Latest timestamp closed on ALL timeframes (the safe decision time)."""
        last_closed = [self._closed(tf).index.max() for tf in TF_MINUTES]
        valid = [ts for ts in last_closed if ts is not None]
        if not valid:
            raise ValueError(
                "No closed candles available on any timeframe; cannot form a cutoff"
            )
        return min(valid)

    def snapshot(self) -> Dict[str, pd.DataFrame]:
        """
        Return each timeframe truncated to the common closed cutoff.

        All returned frames contain only candles with ``time <= cutoff`` so no
        timeframe leaks future information into the decision.
        """
        cutoff = self.cutoff()
        return {tf: self._closed(tf).loc[lambda d: d.index <= cutoff] for tf in TF_MINUTES}

    def latest(self, tf: str, n: int = 1) -> pd.DataFrame:
        """Return the last ``n`` closed candles of a timeframe at the cutoff."""
        if tf not in TF_MINUTES:
            raise ValueError(f"Unknown timeframe: {tf}")
        return self.snapshot()[tf].tail(n)
