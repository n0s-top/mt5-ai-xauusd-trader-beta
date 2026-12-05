"""
MT5 AI/ML Trading Bot - Enterprise Edition
src/research/stats.py

Overfitting-aware performance statistics (Bailey & López de Prado):
  - Deflated Sharpe Ratio (DSR): Sharpe adjusted for the number of trials.
  - Probability of Backtest Overfitting (PBO) via Combinatorially Symmetric
    Cross-Validation (CSCV).

These guard against selecting a strategy that only looks good in-sample.
Concept re-implemented from public references (Aurum, AFML). No code copied.

Author : triqbit
License: MIT
"""

from __future__ import annotations

import math
from itertools import combinations
from statistics import NormalDist

import numpy as np

__all__ = ["deflated_sharpe", "probability_of_overfitting", "sharpe_ratio"]

_NORM = NormalDist()


def sharpe_ratio(returns: np.ndarray, periods: int = 252) -> float:
    """Annualized Sharpe of a per-period return series (risk-free = 0)."""
    arr = np.asarray(returns, dtype=float)
    if arr.size < 2:
        return 0.0
    std = arr.std(ddof=1)
    if std <= 1e-12:
        return 0.0
    return float(arr.mean() / std * math.sqrt(periods))


def deflated_sharpe(
    returns: np.ndarray,
    n_trials: int = 1,
    trial_sharpe_variance: float = 0.0,
    periods: int = 252,
) -> float:
    """
    Deflated Sharpe Ratio in [0, 1].

    Args:
        returns: Per-period returns of the selected strategy.
        n_trials: Number of strategy configurations tried (>= 1).
        trial_sharpe_variance: Variance of the trial Sharpes (0 if unknown).
        periods: Annualization factor.

    Returns:
        Probability that the observed Sharpe is not due to luck (DSR).
    """
    arr = np.asarray(returns, dtype=float)
    n = arr.size
    if n < 3:
        return 0.0
    std = arr.std(ddof=1)
    if std <= 1e-12:
        return 0.0
    sr = arr.mean() / std  # per-period Sharpe
    skew = float(((arr - arr.mean()) ** 3).mean() / std**3)
    kurt = float(((arr - arr.mean()) ** 4).mean() / std**4)  # non-excess

    # Expected maximum Sharpe under N independent trials.
    if n_trials > 1 and trial_sharpe_variance > 0:
        e_max = math.sqrt(trial_sharpe_variance) * (
            (1 - 0.5772156649) * _NORM.inv_cdf(1 - 1 / n_trials)
            + 0.5772156649 * _NORM.inv_cdf(1 - 1 / (n_trials * math.e))
        )
    else:
        e_max = 0.0

    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    z = (sr - e_max) * math.sqrt(n - 1) / denom
    return float(_NORM.cdf(z))


def probability_of_overfitting(
    returns_matrix: np.ndarray,
    n_splits: int = 8,
) -> float:
    """
    Probability of Backtest Overfitting via CSCV.

    Args:
        returns_matrix: Shape ``(n_observations, n_strategies)`` of per-period
            returns for each strategy configuration.
        n_splits: Number of CSCV blocks (even, >= 4).

    Returns:
        PBO in [0, 1]. High (> 0.5) means the in-sample best tends to
        underperform out-of-sample.
    """
    mat = np.asarray(returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("returns_matrix must be 2-D with >= 2 strategies")
    if n_splits < 4 or n_splits % 2 != 0:
        raise ValueError("n_splits must be even and >= 4")
    n = mat.shape[0]
    if n < n_splits:
        raise ValueError("not enough observations for n_splits")

    blocks = np.array_split(np.arange(n), n_splits)
    n_strats = mat.shape[1]
    half = n_splits // 2
    under = 0
    total = 0
    for combo in combinations(range(n_splits), half):
        test_idx = np.concatenate([blocks[i] for i in combo])
        train_idx = np.concatenate([blocks[i] for i in range(n_splits) if i not in combo])
        is_sr = np.array([sharpe_ratio(mat[train_idx, j]) for j in range(n_strats)])
        best = int(np.argmax(is_sr))
        oos_sr = np.array([sharpe_ratio(mat[test_idx, j]) for j in range(n_strats)])
        # OOS rank of the IS-best strategy (0 = worst).
        rank = int(np.sum(oos_sr < oos_sr[best]))
        if rank < n_strats // 2:
            under += 1
        total += 1
    return float(under / total) if total else 0.0
