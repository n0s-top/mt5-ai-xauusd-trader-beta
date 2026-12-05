"""Build a clean, split dataset from raw OHLC: quality report + resample + time split.

Usage:
    python scripts/build_dataset.py --input data/multi/GC=F_1h.csv --out data/dataset
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.data.quality import assess_quality

PY = sys.executable


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="data/dataset")
    p.add_argument("--minutes", type=int, default=1, help="Input bar duration (minutes)")
    p.add_argument("--timeframes", default="5,15", help="Resample targets (minutes)")
    p.add_argument("--splits", default="0.7,0.15,0.15", help="train,val,test fractions")
    args = p.parse_args(argv)

    in_path = Path(args.input)
    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    quality = assess_quality(df, minutes=args.minutes)
    (out / "quality.json").write_text(json.dumps(quality, indent=2))
    print("quality:", json.dumps(quality))

    base = in_path.stem
    for tf in [t.strip() for t in args.timeframes.split(",") if t.strip()]:
        target = out / f"{base}_{tf}min.parquet"
        subprocess.run([PY, "scripts/resample_m15.py", "--input", str(in_path),
                        "--timeframe", f"{tf}min", "--out", str(target)], check=True)
        bars = pd.read_parquet(target)
        n = len(bars)
        a, b, _ = (float(x) for x in args.splits.split(","))
        i1, i2 = int(n * a), int(n * (a + b))
        for name, sl in (("train", slice(0, i1)), ("val", slice(i1, i2)), ("test", slice(i2, n))):
            bars.iloc[sl].to_parquet(out / f"{base}_{tf}min_{name}.parquet", index=False)
        print(f"{tf}min: {n} bars -> train={i1} val={i2-i1} test={n-i2}")

    print(f"Dataset written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
