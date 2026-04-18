"""Fold strategies for cross-validation of calibration models.

All functions are pure (no I/O) and return a list of (train_indices, test_indices)
tuples where indices are integer positions into the input array (not date values).

Strategies
----------
walk_forward
    train = [t-window, t-1], test = t.  Strictly causal.
leave_one_year_out
    For each calendar year present in the data, hold that year out as test
    and train on all other years.  Standard climatological CV.
rolling_expanding
    Like walk_forward but the training window grows: train = [0, t-1], test = t.
k_fold_by_regime
    Group samples by regime label, then k-fold split each regime group and
    recombine.  Ensures each fold contains a representative mix of regimes.

All strategies guarantee no overlap between train and test sets within a fold.
"""

from __future__ import annotations

import numpy as np


def walk_forward(
    dates: np.ndarray,
    window_days: int = 30,
    step_days: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Walk-forward splits: train [t-window, t-1], test t.

    Args:
        dates: Sorted array of date ordinals or integers, shape (N,).
        window_days: Size of the rolling training window in days.
        step_days: Number of days to advance the test window each fold.

    Returns:
        List of (train_idx, test_idx) tuples.  train_idx contains all
        indices whose date falls in [test_date - window_days, test_date - 1].
    """
    dates = np.asarray(dates)
    unique_dates = np.unique(dates)
    if len(unique_dates) <= window_days:
        raise ValueError(
            f"Not enough unique dates ({len(unique_dates)}) for window {window_days}"
        )

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    test_dates = unique_dates[window_days::step_days]

    for test_date in test_dates:
        train_mask = (dates >= test_date - window_days) & (dates < test_date)
        test_mask = dates == test_date
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))

    return folds


def leave_one_year_out(
    years: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-year-out splits.

    Args:
        years: Integer year for each sample, shape (N,).

    Returns:
        List of (train_idx, test_idx) — one fold per unique year.
    """
    years = np.asarray(years)
    unique_years = np.unique(years)
    if len(unique_years) < 2:
        raise ValueError("Need at least 2 unique years for leave-one-year-out CV.")

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for year in unique_years:
        test_mask = years == year
        train_mask = ~test_mask
        if train_mask.sum() == 0:
            continue
        folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))

    return folds


def rolling_expanding(
    dates: np.ndarray,
    min_train_days: int = 30,
    step_days: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rolling-expanding splits: train = [0, t-1], test = t.

    The training window grows with each fold (no max size limit).

    Args:
        dates: Sorted array of date ordinals, shape (N,).
        min_train_days: Minimum number of unique training dates before first fold.
        step_days: Number of days to advance the test window each fold.

    Returns:
        List of (train_idx, test_idx) tuples.
    """
    dates = np.asarray(dates)
    unique_dates = np.unique(dates)
    if len(unique_dates) <= min_train_days:
        raise ValueError(
            f"Not enough unique dates ({len(unique_dates)}) for min_train_days={min_train_days}"
        )

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    test_dates = unique_dates[min_train_days::step_days]

    for test_date in test_dates:
        train_mask = dates < test_date
        test_mask = dates == test_date
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))

    return folds


def k_fold_by_regime(
    regime_labels: np.ndarray,
    k: int = 5,
    shuffle: bool = True,
    random_seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold cross-validation stratified by regime label.

    Each fold contains a proportional mix of all regimes (stratified).
    Regimes with fewer than k samples are pooled into a single fold.

    Args:
        regime_labels: String or integer regime label per sample, shape (N,).
        k: Number of folds.
        shuffle: Whether to shuffle within each regime before splitting.
        random_seed: RNG seed for reproducibility.

    Returns:
        List of k (train_idx, test_idx) tuples.
    """
    labels = np.asarray(regime_labels)
    n = len(labels)
    rng = np.random.default_rng(random_seed)

    # Assign a fold index to each sample, stratified by regime.
    fold_assignments = np.full(n, -1, dtype=int)
    unique_regimes = np.unique(labels)

    for regime in unique_regimes:
        mask = labels == regime
        indices = np.where(mask)[0]
        if shuffle:
            rng.shuffle(indices)
        # Assign folds cyclically.
        for i, idx in enumerate(indices):
            fold_assignments[idx] = i % k

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in range(k):
        test_mask = fold_assignments == fold
        train_mask = (fold_assignments >= 0) & ~test_mask
        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue
        folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))

    return folds


def make_folds(
    dates: np.ndarray,
    years: np.ndarray,
    regime_labels: np.ndarray | None = None,
    strategy: str = "walk_forward",
    window_days: int = 30,
    k: int = 5,
    min_train_days: int = 30,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Dispatch to the correct fold strategy.

    Args:
        dates: Date ordinals, shape (N,).
        years: Integer years, shape (N,).
        regime_labels: Optional regime labels (required for k_fold_by_regime).
        strategy: One of "walk_forward", "leave_one_year_out",
            "rolling_expanding", "k_fold_by_regime".
        window_days: Training window (walk_forward only).
        k: Number of folds (k_fold_by_regime only).
        min_train_days: Min training days (rolling_expanding only).

    Returns:
        List of (train_idx, test_idx) tuples.
    """
    if strategy == "walk_forward":
        return walk_forward(dates, window_days=window_days)
    if strategy == "leave_one_year_out":
        return leave_one_year_out(years)
    if strategy == "rolling_expanding":
        return rolling_expanding(dates, min_train_days=min_train_days)
    if strategy == "k_fold_by_regime":
        if regime_labels is None:
            raise ValueError("regime_labels required for k_fold_by_regime")
        return k_fold_by_regime(regime_labels, k=k)
    raise ValueError(f"Unknown fold strategy: {strategy!r}")
