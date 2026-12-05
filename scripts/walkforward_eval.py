"""Purged walk-forward + Deflated Sharpe + PBO evaluation for the trend-regime strategy.

Usage:
    python scripts/walkforward_eval.py --bars data/multi/GC=F_1h.csv \
        --train 2000 --test 500 --embargo 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.research.purged_walk_forward import walk_forward_splits
from src.research.stats import deflated_sharpe, probability_of_overfitting
from src.strategies.trend_regime import trend_regime_target


def _metrics(returns: np.ndarray, periods: int) -> dict:
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return {"sharpe": 0.0, "pf": 0.0, "win": 0.0, "dd": 0.0, "total": 0.0}
    std = r.std(ddof=1)
    sharpe = float(r.mean() / std * np.sqrt(periods)) if std > 0 else 0.0
    wins = r[r > 0].sum()
    losses = -r[r < 0].sum()
    pf = float(wins / losses) if losses > 0 else (float("inf") if wins > 0 else 0.0)
    eq = np.cumprod(1.0 + r)
    dd = float((np.maximum.accumulate(eq) - eq).max() / np.maximum.accumulate(eq).max()) if eq.size else 0.0
    return {
        "sharpe": sharpe,
        "pf": pf,
        "win": float((r > 0).mean()),
        "dd": dd,
        "total": float(eq[-1] - 1.0),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bars", required=True)
    p.add_argument("--train", type=int, default=2000)
    p.add_argument("--test", type=int, default=500)
    p.add_argument("--embargo", type=int, default=50)
    p.add_argument("--periods", type=int, default=252)
    args = p.parse_args(argv)

    path = Path(args.bars)
    bars = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    close = bars["close"].to_numpy(float)
    high = bars["high"].to_numpy(float) if "high" in bars.columns else close
    low = bars["low"].to_numpy(float) if "low" in bars.columns else close
    ret = pd.Series(close).pct_change().fillna(0.0).to_numpy()

    grid = [(f, s) for f in (10, 20, 30) for s in (40, 60, 100)]
    names, series = [], []
    for fast, slow in grid:
        tgt = trend_regime_target(close, high, low, fast=fast, slow=slow,
                                  trend_win=max(slow * 4, 200), periods=args.periods)
        series.append(tgt * ret)
        names.append(f"EMA{fast}/{slow}")

    mat = np.column_stack(series)
    valid = ~np.isnan(mat).any(axis=1)
    mat = mat[valid]

    sharpes = np.array([_metrics(mat[:, j], args.periods)["sharpe"] for j in range(mat.shape[1])])
    best = int(np.argmax(sharpes))
    trial_var = float(np.var(sharpes))

    dsr = deflated_sharpe(mat[:, best], n_trials=len(grid), trial_sharpe_variance=trial_var,
                          periods=args.periods)
    pbo = probability_of_overfitting(mat, n_splits=8)

    # Purged walk-forward OOS (stitched test folds) for the best config.
    splits = walk_forward_splits(mat.shape[0], train=args.train, test=args.test,
                                 embargo=args.embargo)
    oos = np.concatenate([mat[te, best] for _, te in splits]) if splits else np.array([])

    full = _metrics(mat[:, best], args.periods)
    oos_m = _metrics(oos, args.periods)

    print(f"configs={len(grid)}  bars={mat.shape[0]}  best={names[best]}")
    print(f"full   : sharpe={full['sharpe']:.2f} pf={full['pf']:.2f} "
          f"win={full['win']:.1%} maxDD={full['dd']:.1%} total={full['total']:.1%}")
    print(f"OOS    : sharpe={oos_m['sharpe']:.2f} pf={oos_m['pf']:.2f} "
          f"win={oos_m['win']:.1%} maxDD={oos_m['dd']:.1%} total={oos_m['total']:.1%} "
          f"trades_periods={oos.size}")
    print(f"DeflatedSharpe={dsr:.3f}  PBO={pbo:.3f}  "
          f"(PBO>0.5 = likely overfit; DSR>0.95 = significant)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
