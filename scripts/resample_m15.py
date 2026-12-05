"""Resample M1 OHLCV history to a higher timeframe (default M15) for backtesting.

Time-saving path: download M1 once (HistData / MT5), then resample to M15/M5
instead of handling heavy tick data. Never invents bars: the trailing partial
bar is dropped and gaps are reported, never filled.

Usage:
    python scripts/resample_m15.py \
        --input reports/market_data/histdata/history.csv \
        --timeframe 15min --out data/bars/XAUUSD_M15.parquet

Accepted ``--input``: a CSV/Parquet file, or a directory containing history.csv.
Input must expose ``time`` (epoch seconds or datetime) plus OHLC columns.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

OHLC = ["open", "high", "low", "close"]


def _load(path: Path) -> pd.DataFrame:
    if path.is_dir():
        path = path / "history.csv"
    if not path.exists():
        raise SystemExit(f"Input not found: {path}")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _to_time_index(frame: pd.DataFrame) -> pd.DataFrame:
    if "time" not in frame.columns:
        raise SystemExit("Input missing 'time' column")
    frame = frame.copy()
    if pd.api.types.is_numeric_dtype(frame["time"]):
        # Epoch seconds (HistData/MT5 export) -> UTC datetime.
        frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True)
    else:
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
    return frame.set_index("time").sort_index()


def resample(frame: pd.DataFrame, rule: str) -> tuple[pd.DataFrame, dict]:
    missing = [c for c in OHLC if c not in frame.columns]
    if missing:
        raise SystemExit(f"Input missing OHLC columns: {missing}")

    agg = dict.fromkeys(OHLC, "first")
    agg["high"] = "max"
    agg["low"] = "min"
    agg["close"] = "last"
    if "tick_volume" in frame.columns:
        agg["tick_volume"] = "sum"
    if "spread" in frame.columns:
        agg["spread"] = "mean"

    resampler = frame.resample(rule, label="left", closed="left", origin="epoch")
    grouped = resampler.agg(agg).dropna(subset=OHLC)

    # Drop the trailing bar only if it is genuinely partial (fewer rows than a
    # typical bar). Complete final bars are kept.
    counts = resampler.size().reindex(grouped.index)
    if len(grouped) > 1 and counts.iloc[-1] < counts.median():
        grouped = grouped.iloc[:-1]

    gaps = grouped.index.to_series().diff().dropna()
    expected = pd.tseries.frequencies.to_offset(rule)
    quality = {
        "bars": len(grouped),
        "timeframe": rule,
        "start_utc": grouped.index[0].isoformat() if len(grouped) else None,
        "end_utc": grouped.index[-1].isoformat() if len(grouped) else None,
        "gaps": int((gaps > expected).sum()),
        "gap_note": "Market closures and missing bars are reported, never padded",
    }
    return grouped.reset_index(), quality


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="M1 CSV/Parquet file or directory")
    parser.add_argument("--timeframe", default="15min", help="Pandas offset (e.g. 15min, 5min, 1h)")
    parser.add_argument("--out", required=True, help="Output .parquet or .csv path")
    parser.add_argument("--format", choices=["parquet", "csv"], default=None)
    args = parser.parse_args(argv)

    frame = _to_time_index(_load(Path(args.input)))
    out_frame, quality = resample(frame, args.timeframe)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = args.format or ("csv" if out_path.suffix == ".csv" else "parquet")
    if fmt == "csv":
        out_frame.to_csv(out_path, index=False)
    else:
        out_frame.to_parquet(out_path, index=False)

    print(quality)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
