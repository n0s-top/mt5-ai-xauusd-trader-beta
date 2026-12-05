"""One-command M15 backtest pipeline: M1 download -> resample -> backtest.

Time-saving path: download M1 once (HistData or MT5), resample to M15, then run
the M15 backtest. Tick data is only needed for realistic slippage/execution.

Usage:
    python scripts/run_m15_pipeline.py --period 2025 --symbol XAUUSD
    python scripts/run_m15_pipeline.py --period 202511 --source mt5 --skip-backtest
    python scripts/run_m15_pipeline.py --skip-download --input data/bars/XAUUSD_M15.parquet

Steps are executed as subprocesses so each stage keeps its own CLI/venv.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PY = sys.executable


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"Step failed (code {result.returncode}): {' '.join(cmd)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", default="2025", help="HistData period YYYY or YYYYMM")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--source", choices=["histdata", "mt5"], default="histdata")
    parser.add_argument("--timeframe", default="15min")
    parser.add_argument("--input", help="M1 CSV/Parquet (skips download if set)")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-backtest", action="store_true")
    args = parser.parse_args(argv)

    out_bar = Path("data/bars") / f"{args.symbol}_{args.timeframe}.parquet"
    m1_input = Path(args.input) if args.input else Path("reports/market_data/histdata/history.csv")

    if not args.skip_download and not args.input:
        if args.source == "histdata":
            _run([PY, "scripts/download_market_data.py", "--sources", "histdata",
                  "--histdata-periods", args.period])
        else:
            _run([PY, "scripts/download_market_data.py", "--sources", "mt5"])

    _run([PY, "scripts/resample_m15.py", "--input", str(m1_input),
          "--timeframe", args.timeframe, "--out", str(out_bar)])

    if not args.skip_backtest:
        _run([PY, "main.py", "--mode", "backtest", "--symbol", args.symbol, "--algo", "ensemble"])

    print(f"Done. M15 bars -> {out_bar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
