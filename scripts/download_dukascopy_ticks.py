"""Download free XAUUSD tick data from Dukascopy (bi5 format) for backtesting.

Dukascopy publishes historical tick data as LZMA-compressed ``*.bi5`` files,
one per hour. This script downloads a date range, decompresses, parses the
20-byte tick records and writes a normalized table (UTC).

Never trades. Read-only. Network access required.

Usage:
    python scripts/download_dukascopy_ticks.py \
        --symbol XAUUSD --start 2026-01-01 --end 2026-01-08 \
        --out data/ticks/XAUUSD_dukascopy --scale 1000

Record layout (little-endian, 20 bytes):
    int32   ms_offset   milliseconds from the hour open
    int32   bid         bid price * scale
    int32   ask         ask price * scale
    float32 volume
    int32   flags       bit0 = ask valid, bit1 = bid valid

Notes:
    - ``--scale`` converts integer prices to float (XAUUSD default 1000 -> 0.001).
    - Weekend / missing hours return no data and are skipped.
    - Free data may differ from your broker feed; verify quality before use.
"""

from __future__ import annotations

import argparse
import lzma
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://datafeed.dukascopy.com/datafeed"
DTYPE = np.dtype(
    [("ms", "<i4"), ("bid", "<i4"), ("ask", "<i4"), ("vol", "<f4"), ("flags", "<i4")]
)
COLUMNS = ["time", "bid", "ask", "volume", "flags"]


def _decompress(blob: bytes) -> bytes:
    """Decompress a Dukascopy bi5 payload (raw LZMA1)."""
    attempts = (
        {"format": lzma.FORMAT_AUTO},
        {"format": lzma.FORMAT_ALONE},
        {"format": lzma.FORMAT_RAW, "filters": [{"id": lzma.FILTER_LZMA1, "dict_size": 1 << 23}]},
        {"format": lzma.FORMAT_RAW, "filters": [{"id": lzma.FILTER_LZMA1, "dict_size": 1 << 24}]},
    )
    last: Exception | None = None
    for kwargs in attempts:
        try:
            return lzma.decompress(blob, **kwargs)
        except lzma.LZMAError as exc:  # try next strategy
            last = exc
    raise ValueError(f"Unable to decompress bi5 payload: {last}")


def _hour_url(symbol: str, year: int, month0: int, day: int, hour: int) -> str:
    # Dukascopy months are 0-indexed (00 = January).
    return f"{BASE_URL}/{symbol}/{year}/{month0:02d}/{day:02d}/{hour:02d}h_ticks.bi5"


def _parse(blob: bytes, hour_start: datetime, scale: float) -> pd.DataFrame:
    raw = _decompress(blob)
    if len(raw) < DTYPE.itemsize:
        return pd.DataFrame(columns=COLUMNS)
    records = np.frombuffer(raw[: len(raw) - (len(raw) % DTYPE.itemsize)], dtype=DTYPE)
    frame = pd.DataFrame(
        {
            "time": hour_start + pd.to_timedelta(records["ms"].astype("int64"), unit="ms"),
            "bid": records["bid"].astype("float64") / scale,
            "ask": records["ask"].astype("float64") / scale,
            "volume": records["vol"].astype("float64"),
            "flags": records["flags"].astype("int64"),
        }
    )
    return frame[COLUMNS]


def _download_hour(symbol: str, hour_start: datetime) -> bytes | None:
    url = _hour_url(symbol, hour_start.year, hour_start.month - 1, hour_start.day, hour_start.hour)
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def export(symbol: str, start: datetime, end: datetime, out_dir: Path, scale: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    cursor = start
    step = timedelta(hours=1)
    day_key: str | None = None
    buffer: list[pd.DataFrame] = []

    def flush() -> None:
        nonlocal buffer, total
        if not buffer:
            return
        frame = pd.concat(buffer, ignore_index=True).sort_values("time")
        target = out_dir / f"{day_key}.parquet"
        frame.to_parquet(target, index=False)
        total += len(frame)
        buffer = []

    while cursor < end:
        day_key = cursor.strftime("%Y%m%d")
        blob = _download_hour(symbol, cursor)
        if blob:
            buffer.append(_parse(blob, cursor, scale))
        # Flush at day boundary.
        if cursor.hour == 23:
            flush()
        cursor += step
        time.sleep(0.2)  # be polite to the public feed
    flush()
    return {"symbol": symbol, "ticks": total, "out": str(out_dir)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--start", required=True, help="UTC start YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="UTC end YYYY-MM-DD")
    parser.add_argument("--out", default="data/ticks/dukascopy", help="Output directory")
    parser.add_argument("--scale", type=float, default=1000.0, help="Price scale divisor")
    args = parser.parse_args(argv)

    start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    print(export(args.symbol, start, end, Path(args.out), args.scale))
    return 0


if __name__ == "__main__":
    sys.exit(main())
