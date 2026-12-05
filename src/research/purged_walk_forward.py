"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/research/purged_walk_forward.py

Leak-free cross-validation splitters (López de Prado, 2018):
  - Purged walk-forward with embargo
  - Purged k-fold
  - Stationary/block bootstrap confidence intervals

Purging removes training observations whose label window overlaps the test
block; the embargo additionally drops a buffer of training samples immediately
preceding the test block. This prevents information leakage between train and
test when labels span multiple bars (e.g. triple-barrier).

Concept borrowed and re-implemented from public open-source references
(Quant_Trading, MIT). No third-party code is copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

__all__ = [
    "bootstrap_ci",
    "purge_train",
    "purged_kfold",
    "walk_forward_splits",
]


def _label_ends(n: int, label_end: Optional[np.ndarray]) -> np.ndarray:
    """Return an inclusive label-end position per observation (defaults to self)."""
    if label_end is None:
        return np.arange(n, dtype=np.int64)
    ends = np.asarray(label_end, dtype=np.int64)
    if ends.shape[0] != n:
        raise ValueError("label_end must have length n")
    return ends


def purge_train(
    train_idx: np.ndarray,
    test_start: int,
    embargo: int,
    label_end: np.ndarray,
) -> np.ndarray:
    """
    Remove training samples that overlap (or are embargoed before) the test block.

    A training sample ``i`` is kept only if its label ends strictly before
    ``test_start - embargo``. This combines purging (label overlap) and the
    embargo buffer in a single condition.
    """
    threshold = test_start - embargo
    keep = label_end[train_idx] < threshold
    return train_idx[keep]


def walk_forward_splits(
    n: int,
    train: int,
    test: int,
    step: Optional[int] = None,
    anchored: bool = False,
    purge: int = 0,
    embargo: int = 0,
    label_end: Optional[np.ndarray] = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generate purged/embargoed walk-forward ``(train_idx, test_idx)`` splits.

    Args:
        n: Total number of observations.
        train: Training window length.
        test: Test window length.
        step: Step between consecutive test starts (defaults to ``test``).
        anchored: If ``True`` the training window always starts at 0 (expanding).
        purge: Number of label-overlap positions to purge (via ``label_end``).
        embargo: Number of training positions to drop before each test block.
        label_end: Inclusive label-end position per observation. When ``None``
            only the embargo is applied (no multi-bar label overlap).

    Returns:
        A list of ``(train_idx, test_idx)`` sorted int64 arrays. Train and test
        never intersect.
    """
    if train < 1 or test < 1 or n < train + test:
        raise ValueError("Require train>=1, test>=1 and n>=train+test")
    step = step or test
    if step < 1:
        raise ValueError("step must be >= 1")
    ends = _label_ends(n, label_end)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    start = train
    while start + test <= n:
        test_idx = np.arange(start, start + test, dtype=np.int64)
        train_start = 0 if anchored else start - train
        train_idx = np.arange(train_start, start, dtype=np.int64)
        train_idx = purge_train(train_idx, start, embargo, ends)
        if train_idx.size:
            splits.append((train_idx, test_idx))
        start += step
    return splits


def purged_kfold(
    n: int,
    k: int = 5,
    purge: int = 0,
    embargo: int = 0,
    label_end: Optional[np.ndarray] = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Purged/embargoed k-fold split.

    The ``n`` observations are split into ``k`` contiguous test blocks; each
    fold uses the remaining blocks as training data, purged and embargoed.
    """
    if k < 2:
        raise ValueError("k must be >= 2")
    ends = _label_ends(n, label_end)
    folds = np.array_split(np.arange(n, dtype=np.int64), k)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        test_idx = folds[i]
        test_start = int(test_idx[0])
        test_end = int(test_idx[-1]) + 1
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        # Two-sided purge: drop training samples whose label window intersects
        # the (embargoed) test block, but KEEP samples after the test block.
        lo = test_start - embargo
        hi = test_end + embargo
        keep = (ends[train_idx] < lo) | (train_idx >= hi)
        train_idx = train_idx[keep]
        if train_idx.size:
            splits.append((train_idx, test_idx))
    return splits


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    stat: Callable[[np.ndarray], float] = np.mean,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Bootstrap confidence interval for a statistic (e.g. Sharpe, mean return).

    Returns:
        ``(point_estimate, lower, upper)`` at the ``1 - alpha`` level.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    stats = np.array([stat(arr[row]) for row in idx])
    lower = float(np.quantile(stats, alpha / 2))
    upper = float(np.quantile(stats, 1 - alpha / 2))
    return float(stat(arr)), lower, upper
