"""Export XAUUSD tick data from a local MetaTrader 5 terminal (e.g. Exness).

Uses the official MetaTrader5 Python package ``copy_ticks_range`` so the ticks
come from the SAME broker feed used for live trading (best backtest fidelity).

Never trades. Read-only. Windows + MT5 terminal required.

Usage:
    python scripts/export_mt5_ticks.py \
        --symbol XAUUSDm --start 2026-01-01 --end 2026-02-01 \
        --out data/ticks/XAUUSDm --format parquet

Notes:
    - ``--start``/``--end`` are UTC dates (YYYY-MM-DD).
    - Ticks are cached per chunk; re-running resumes from existing files.
    - Requires the ``MetaTrader5`` package (Windows only).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

COLUMNS = ["time", "bid", "ask", "last", "volume", "flags"]


def _parse_date(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def _save(frame: pd.DataFrame, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)


def export(symbol: str, start: datetime, end: datetime, out_dir: Path, fmt: str) -> dict:
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:  # pragma: no cover - platform dependent
        raise SystemExit(
            "MetaTrader5 package is required (Windows only). "
            "Install with: pip install MetaTrader5"
        ) from exc

    if not mt5.initialize():
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")

    try:
        total = 0
        cursor = start
        chunk = timedelta(days=1)
        while cursor < end:
            chunk_end = min(cursor + chunk, end)
            target = out_dir / f"{symbol}_{cursor:%Y%m%d}.{ 'parquet' if fmt == 'parquet' else 'csv'}"
            if target.exists():
                cursor = chunk_end
                continue

            ticks = mt5.copy_ticks_range(symbol, cursor, chunk_end, mt5.COPY_TICKS_ALL)
            if ticks is None or len(ticks) == 0:
                cursor = chunk_end
                continue

            frame = pd.DataFrame(ticks)
            for col in COLUMNS:
                if col not in frame.columns:
                    frame[col] = 0
            frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True)
            frame = frame[COLUMNS]
            _save(frame, target, fmt)
            total += len(frame)
            cursor = chunk_end

        return {"symbol": symbol, "ticks": total, "out": str(out_dir)}
    finally:
        mt5.shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="XAUUSDm")
    parser.add_argument("--start", required=True, help="UTC start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="UTC end date YYYY-MM-DD")
    parser.add_argument("--out", default="data/ticks", help="Output directory")
    parser.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    args = parser.parse_args(argv)

    result = export(
        args.symbol, _parse_date(args.start), _parse_date(args.end), Path(args.out), args.format
    )
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
