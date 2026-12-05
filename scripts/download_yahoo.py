"""Download OHLC history from Yahoo Finance (no API key).

Works for many symbols; for gold use ``GC=F`` (COMEX futures, XAUUSD proxy)
or ``XAUUSD=X`` when available. Free, but read-only and best-effort.

Usage:
    python scripts/download_yahoo.py --symbol GC=F --range 1y --interval 1d \
        --out data/multi/GC=F_daily.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={range}&interval={interval}"


def download(symbol: str, rng: str, interval: str, out: Path) -> dict:
    url = CHART.format(symbol=symbol, range=rng, interval=interval)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    payload = json.loads(urllib.request.urlopen(req, timeout=30).read())
    result = payload["chart"]["result"][0]
    stamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]

    rows = []
    for i, t in enumerate(stamps):
        o, h, lo, c, v = (quote["open"][i], quote["high"][i], quote["low"][i],
                          quote["close"][i], quote["volume"][i])
        if None in (o, h, lo, c):
            continue
        ts = datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        rows.append((ts, o, h, lo, c, v or 0))

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "open", "high", "low", "close", "volume"])
        w.writerows(rows)
    return {"symbol": symbol, "bars": len(rows), "out": str(out)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="GC=F")
    p.add_argument("--range", default="1y", help="1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,max")
    p.add_argument("--interval", default="1d", help="1d,1h,15m,5m,1m")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    out = Path(args.out) if args.out else Path("data/multi") / f"{args.symbol.replace('=', '_')}_{args.interval}.csv"
    print(download(args.symbol, args.range, args.interval, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
