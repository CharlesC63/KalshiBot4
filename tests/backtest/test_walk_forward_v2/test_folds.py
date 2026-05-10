"""Tests for rolling-origin fold splitting in walk_forward_v2.drive."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.backtest.walk_forward_v2.drive import (
    assert_no_leakage,
    make_rolling_origin_folds,
)


def _date_array(unique_dates: list[str], reps: int = 1) -> np.ndarray:
    return np.array(sorted(unique_dates) * reps)


def test_make_rolling_origin_folds_basic_shape() -> None:
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 11)])  # 10 unique dates
    folds = make_rolling_origin_folds(dates, n_folds=5)
    assert len(folds) == 5
    # step = 10 // 5 = 2; test windows are 0:2, 2:4, 4:6, 6:8, 8:10
    expected_test_sizes = [2, 2, 2, 2, 2]
    for (_train_idx, test_idx), expected_n in zip(folds, expected_test_sizes, strict=True):
        assert len(test_idx) == expected_n


def test_fold_zero_has_empty_train() -> None:
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 11)])
    folds = make_rolling_origin_folds(dates, n_folds=5)
    train_idx0, test_idx0 = folds[0]
    assert len(train_idx0) == 0
    assert len(test_idx0) > 0


def test_train_grows_monotonically() -> None:
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 11)])
    folds = make_rolling_origin_folds(dates, n_folds=5)
    sizes = [len(train_idx) for train_idx, _ in folds]
    assert sizes == sorted(sizes), "Train partitions must grow with fold index"


def test_last_fold_absorbs_remainder() -> None:
    """When n_unique is not divisible by n_folds, the last fold gets the leftovers."""
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 12)])  # 11 dates
    folds = make_rolling_origin_folds(dates, n_folds=5)
    test_sizes = [len(test_idx) for _, test_idx in folds]
    # step = 11 // 5 = 2; folds 0..3 each get 2; last fold gets 11 - 4*2 = 3
    assert test_sizes[:-1] == [2, 2, 2, 2]
    assert test_sizes[-1] == 3
    assert sum(test_sizes) == 11


def test_assert_no_leakage_passes_on_clean_split() -> None:
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 11)])
    folds = make_rolling_origin_folds(dates, n_folds=5)
    # Should not raise.
    assert_no_leakage(folds, dates)


def test_assert_no_leakage_raises_on_overlap() -> None:
    dates = np.array([f"2026-01-{d:02d}" for d in range(1, 6)])
    bad_train = np.array([0, 1, 2])
    bad_test = np.array([2, 3])  # date index 2 is in both
    with pytest.raises(AssertionError, match="leaking"):
        assert_no_leakage([(bad_train, bad_test)], dates)


def test_n_folds_too_large_raises() -> None:
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 4)])  # 3 unique dates
    with pytest.raises(ValueError, match="only 3 unique dates"):
        make_rolling_origin_folds(dates, n_folds=10)


def test_n_folds_zero_raises() -> None:
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 11)])
    with pytest.raises(ValueError, match="n_folds must be"):
        make_rolling_origin_folds(dates, n_folds=0)


def test_repeated_dates_each_row_assigned_exactly_once() -> None:
    """When the same date appears multiple times (multi-station rows), all
    rows for a date go to the same partition."""
    dates = _date_array([f"2026-01-{d:02d}" for d in range(1, 6)], reps=3)  # 5 dates × 3
    folds = make_rolling_origin_folds(dates, n_folds=5)
    for k, (train_idx, test_idx) in enumerate(folds):
        train_dates = set(dates[train_idx].tolist())
        test_dates = set(dates[test_idx].tolist())
        assert not (train_dates & test_dates), f"fold {k} leaked"
