"""Tests for purged walk-forward / k-fold splitters and bootstrap CI."""

from __future__ import annotations

import numpy as np

from src.research.purged_walk_forward import (
    bootstrap_ci,
    purged_kfold,
    walk_forward_splits,
)


def test_walk_forward_shapes_and_no_overlap():
    splits = walk_forward_splits(n=100, train=40, test=20)
    assert splits, "expected at least one split"
    for train_idx, test_idx in splits:
        assert train_idx.dtype == np.int64 and test_idx.dtype == np.int64
        assert len(test_idx) == 20
        # No intersection between train and test.
        assert np.intersect1d(train_idx, test_idx).size == 0


def test_embargo_shrinks_training_set():
    base = walk_forward_splits(n=100, train=40, test=20, embargo=0)
    embargoed = walk_forward_splits(n=100, train=40, test=20, embargo=5)
    assert len(embargoed[0][0]) == len(base[0][0]) - 5


def test_purge_removes_label_overlap():
    n = 60
    # Labels span 3 bars (label_end = index + 3).
    label_end = np.arange(n) + 3
    splits = walk_forward_splits(n=n, train=30, test=10, label_end=label_end)
    for train_idx, test_idx in splits:
        test_start = int(test_idx[0])
        # Every kept training label ends strictly before the test block.
        assert (label_end[train_idx] < test_start).all()


def test_purged_kfold_covers_all_observations():
    n = 100
    splits = purged_kfold(n=n, k=5)
    covered = np.sort(np.concatenate([te for _, te in splits]))
    assert np.array_equal(covered, np.arange(n))


def test_bootstrap_ci_returns_bounds():
    rng = np.random.default_rng(0)
    values = rng.normal(0.01, 0.02, size=500)
    point, lower, upper = bootstrap_ci(values, n_boot=300)
    assert lower <= point <= upper
