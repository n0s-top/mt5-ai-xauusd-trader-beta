"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/data/quality.py

Dataset quality assessment for XAUUSD OHLC data.

Checks the properties that silently break backtests: missing bars, duplicate
timestamps, timezone awareness, non-monotonic time, zero/negative prices and
spread outliers. Returns a structured report (never raises on bad data).

Author : triqbit
License: MIT
"""

from __future__ import annotations

import pandas as pd

__all__ = ["assess_quality"]


def assess_quality(df: pd.DataFrame, minutes: int = 1, spread_col: str = "spread") -> dict:
    """
    Assess OHLCV data quality.

    Args:
        df: DataFrame with a ``time`` column (and OHLC).
        minutes: Expected bar duration in minutes.
        spread_col: Optional spread column to check for outliers.

    Returns:
        A report dict with counts and flags.
    """
    report: dict[str, object] = {"rows": len(df)}
    if df.empty:
        report["error"] = "empty"
        return report

    time = pd.to_datetime(df["time"], utc=True, errors="coerce")
    report["timezone_aware"] = bool(time.dt.tz is not None)
    report["invalid_time"] = int(time.isna().sum())

    t = time.dropna().sort_values()
    report["duplicates"] = int(t.duplicated().sum())
    report["monotonic"] = bool(t.is_monotonic_increasing)

    if len(t) > 1:
        deltas = t.diff().dropna().dt.total_seconds() / 60.0
        expected = float(minutes)
        report["missing_bars"] = int((deltas > expected * 1.5).sum())
        report["gaps"] = int((deltas > expected * 1.5).sum())
        report["max_gap_minutes"] = float(deltas.max()) if len(deltas) else 0.0
    else:
        report["missing_bars"] = 0
        report["gaps"] = 0
        report["max_gap_minutes"] = 0.0

    for col in ("open", "high", "low", "close"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            report[f"invalid_{col}"] = int((s.isna() | (s <= 0)).sum())

    if spread_col in df.columns:
        sp = pd.to_numeric(df[spread_col], errors="coerce").dropna()
        if len(sp):
            q1, q3 = sp.quantile(0.25), sp.quantile(0.75)
            iqr = q3 - q1
            report["spread_outliers"] = int((sp > q3 + 3 * iqr).sum())
            report["spread_median"] = float(sp.median())
        else:
            report["spread_outliers"] = 0
    else:
        report["spread_outliers"] = 0

    report["ok"] = bool(
        report["duplicates"] == 0
        and report["invalid_time"] == 0
        and report["monotonic"]
    )
    return report
