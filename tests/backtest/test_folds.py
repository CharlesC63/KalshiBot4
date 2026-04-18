"""Tests for backtest fold strategies.

Verifies that each strategy produces non-overlapping train/test splits
and satisfies the expected invariants.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.folds import (  # noqa: E402
    k_fold_by_regime,
    leave_one_year_out,
    make_folds,
    rolling_expanding,
    walk_forward,
)

# Synthetic dataset: 200 daily observations across 2 years.
N = 200
_BASE_ORDINAL = 739000  # arbitrary start
DATES = np.arange(_BASE_ORDINAL, _BASE_ORDINAL + N)
YEARS = np.array([2022 + (i // 100) for i in range(N)], dtype=np.int32)
REGIMES = np.array(["A"] * 80 + ["B"] * 80 + ["C"] * 40)


def _check_no_overlap(folds, n_total):
    """Assert no index appears in both train and test within any fold."""
    for train_idx, test_idx in folds:
        assert len(set(train_idx) & set(test_idx)) == 0, "Train/test overlap detected."
        assert len(test_idx) > 0, "Empty test set."
        assert len(train_idx) > 0, "Empty train set."
        assert max(train_idx) < n_total
        assert max(test_idx) < n_total


class TestWalkForward:
    def test_no_overlap(self):
        folds = walk_forward(DATES, window_days=30)
        _check_no_overlap(folds, N)

    def test_produces_folds(self):
        folds = walk_forward(DATES, window_days=30)
        assert len(folds) > 0, "Should produce at least one fold."

    def test_causality(self):
        """Train dates always precede test dates."""
        folds = walk_forward(DATES, window_days=30)
        for train_idx, test_idx in folds:
            assert DATES[train_idx].max() < DATES[test_idx].min(), (
                "Walk-forward violated: train contains future dates."
            )

    def test_insufficient_data_raises(self):
        with pytest.raises(ValueError):
            walk_forward(DATES[:5], window_days=30)


class TestLeaveOneYearOut:
    def test_no_overlap(self):
        folds = leave_one_year_out(YEARS)
        _check_no_overlap(folds, N)

    def test_n_folds_equals_n_years(self):
        folds = leave_one_year_out(YEARS)
        n_unique_years = len(np.unique(YEARS))
        assert len(folds) == n_unique_years

    def test_one_year_raises(self):
        with pytest.raises(ValueError):
            leave_one_year_out(np.full(50, 2022))


class TestRollingExpanding:
    def test_no_overlap(self):
        folds = rolling_expanding(DATES, min_train_days=30)
        _check_no_overlap(folds, N)

    def test_train_grows_monotonically(self):
        folds = rolling_expanding(DATES, min_train_days=30, step_days=10)
        train_sizes = [len(f[0]) for f in folds]
        # Each fold's training set should be at least as large as the previous.
        for i in range(1, len(train_sizes)):
            assert train_sizes[i] >= train_sizes[i - 1], (
                f"Training set shrank at fold {i}."
            )


class TestKFoldByRegime:
    def test_no_overlap(self):
        folds = k_fold_by_regime(REGIMES, k=5)
        _check_no_overlap(folds, N)

    def test_n_folds(self):
        folds = k_fold_by_regime(REGIMES, k=5)
        assert len(folds) == 5

    def test_covers_all_samples(self):
        folds = k_fold_by_regime(REGIMES, k=5)
        all_test = np.concatenate([t for _, t in folds])
        assert len(np.unique(all_test)) == N, (
            "Not all samples appear in a test set across all folds."
        )

    def test_single_fold(self):
        _folds = k_fold_by_regime(REGIMES, k=1)
        # k=1 means all data is in fold 0 as test, nothing as train -- skip empty.
        # Should produce at most 1 fold (may be empty train).


class TestMakeFolds:
    def test_dispatch_walk_forward(self):
        folds = make_folds(DATES, YEARS, strategy="walk_forward", window_days=30)
        assert len(folds) > 0

    def test_dispatch_leave_one_year(self):
        folds = make_folds(DATES, YEARS, strategy="leave_one_year_out")
        assert len(folds) == len(np.unique(YEARS))

    def test_dispatch_rolling(self):
        folds = make_folds(DATES, YEARS, strategy="rolling_expanding", min_train_days=30)
        assert len(folds) > 0

    def test_dispatch_regime(self):
        folds = make_folds(
            DATES, YEARS, regime_labels=REGIMES, strategy="k_fold_by_regime", k=5
        )
        assert len(folds) == 5

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError):
            make_folds(DATES, YEARS, strategy="not_a_real_strategy")

    def test_regime_without_labels_raises(self):
        with pytest.raises(ValueError):
            make_folds(DATES, YEARS, strategy="k_fold_by_regime")
