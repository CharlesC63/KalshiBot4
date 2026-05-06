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


def walk_forward_train_test_slide(
    dates: np.ndarray,
    train_days: int = 30,
    test_days: int = 7,
    slide_days: int = 7,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Walk-forward folds with a configurable train and test window.

    Fold k:
      train = unique dates [k*slide, k*slide + train_days)
      test  = unique dates [k*slide + train_days, k*slide + train_days + test_days)

    The first fold starts at the earliest date; the last fold is the last
    index where train_days + test_days fits inside the date span.
    Returns indices into the input ``dates`` array.

    Args:
        dates: Sorted array of date ordinals or integers, shape (N,). Need
            not be unique; multiple samples may share a date.
        train_days: Size of the training window measured in *unique dates*.
        test_days: Size of the test window measured in *unique dates*.
        slide_days: Number of unique-date positions to advance between folds.

    Returns:
        List of (train_idx, test_idx) tuples.  ``train_idx`` and ``test_idx``
        are 1-D integer arrays of positions into ``dates``.  If the unique-
        date count is smaller than ``train_days + test_days``, returns ``[]``.
    """
    if train_days <= 0 or test_days <= 0 or slide_days <= 0:
        raise ValueError(
            "train_days, test_days, slide_days must all be positive integers; "
            f"got train_days={train_days}, test_days={test_days}, slide_days={slide_days}"
        )

    dates = np.asarray(dates)
    unique_dates = np.unique(dates)
    n_unique = len(unique_dates)

    if n_unique < train_days + test_days:
        return []

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    k = 0
    while True:
        train_start = k * slide_days
        train_end = train_start + train_days  # exclusive
        test_end = train_end + test_days  # exclusive
        if test_end > n_unique:
            break

        train_date_set = unique_dates[train_start:train_end]
        test_date_set = unique_dates[train_end:test_end]

        train_mask = np.isin(dates, train_date_set)
        test_mask = np.isin(dates, test_date_set)
        folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))

        k += 1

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
    train_days: int = 30,
    test_days: int = 7,
    slide_days: int = 7,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Dispatch to the correct fold strategy.

    Args:
        dates: Date ordinals, shape (N,).
        years: Integer years, shape (N,).
        regime_labels: Optional regime labels (required for k_fold_by_regime).
        strategy: One of "walk_forward", "walk_forward_train_test_slide",
            "leave_one_year_out", "rolling_expanding", "k_fold_by_regime".
        window_days: Training window (walk_forward only).
        k: Number of folds (k_fold_by_regime only).
        min_train_days: Min training days (rolling_expanding only).
        train_days: Train window (walk_forward_train_test_slide only).
        test_days: Test window (walk_forward_train_test_slide only).
        slide_days: Slide between folds (walk_forward_train_test_slide only).

    Returns:
        List of (train_idx, test_idx) tuples.
    """
    if strategy == "walk_forward":
        return walk_forward(dates, window_days=window_days)
    if strategy == "walk_forward_train_test_slide":
        return walk_forward_train_test_slide(
            dates,
            train_days=train_days,
            test_days=test_days,
            slide_days=slide_days,
        )
    if strategy == "leave_one_year_out":
        return leave_one_year_out(years)
    if strategy == "rolling_expanding":
        return rolling_expanding(dates, min_train_days=min_train_days)
    if strategy == "k_fold_by_regime":
        if regime_labels is None:
            raise ValueError("regime_labels required for k_fold_by_regime")
        return k_fold_by_regime(regime_labels, k=k)
    raise ValueError(f"Unknown fold strategy: {strategy!r}")
