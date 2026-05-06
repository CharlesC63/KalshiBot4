"""Tests for ``walk_forward_train_test_slide`` (§4.2).

Validates the 30/7/7 walk-forward fold generator that ensures:

* Each fold's training window is exactly ``train_days`` unique dates.
* Each fold's test window is exactly ``test_days`` unique dates immediately
  following the train window (no leakage, no overlap).
* Folds slide by ``slide_days`` unique dates between successive folds.
* Short histories that cannot fit even one (train+test) span yield no folds.

These tests use ``numpy.datetime64('D')`` arrays so day arithmetic is exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.backtest.folds import walk_forward_train_test_slide


def _make_consecutive_dates(n: int, start: str = "2026-01-01") -> np.ndarray:
    """Return ``n`` consecutive np.datetime64[D] dates starting at ``start``."""
    start_d = np.datetime64(start, "D")
    return np.array([start_d + np.timedelta64(i, "D") for i in range(n)])


def test_basic_30_7_7_produces_correct_folds():
    """Synthetic 100 unique consecutive days → 10 folds of (30 train, 7 test)."""
    dates = _make_consecutive_dates(100)

    folds = walk_forward_train_test_slide(
        dates, train_days=30, test_days=7, slide_days=7
    )

    expected_n_folds = (100 - 30 - 7) // 7 + 1  # = 10
    assert expected_n_folds == 10
    assert len(folds) == expected_n_folds

    for k, (train_idx, test_idx) in enumerate(folds):
        train_dates = np.unique(dates[train_idx])
        test_dates = np.unique(dates[test_idx])
        assert len(train_dates) == 30, f"fold {k}: train has {len(train_dates)} unique dates, expected 30"
        assert len(test_dates) == 7, f"fold {k}: test has {len(test_dates)} unique dates, expected 7"
        # No overlap between train and test date sets.
        assert len(set(train_dates) & set(test_dates)) == 0


def test_train_test_no_overlap_or_leakage():
    """No fold may have any date appear in both train and test, and max(train) < min(test)."""
    dates = _make_consecutive_dates(100)

    folds = walk_forward_train_test_slide(
        dates, train_days=30, test_days=7, slide_days=7
    )
    assert len(folds) > 0

    for k, (train_idx, test_idx) in enumerate(folds):
        train_dates = set(dates[train_idx].tolist())
        test_dates = set(dates[test_idx].tolist())
        assert train_dates.isdisjoint(test_dates), f"fold {k}: train/test date overlap"
        assert max(train_dates) < min(test_dates), f"fold {k}: train max >= test min"


def test_test_window_immediately_follows_train():
    """For each fold, the test window starts exactly 1 day after the train ends."""
    dates = _make_consecutive_dates(100)

    folds = walk_forward_train_test_slide(
        dates, train_days=30, test_days=7, slide_days=7
    )
    one_day = np.timedelta64(1, "D")

    for k, (train_idx, test_idx) in enumerate(folds):
        train_max = np.max(dates[train_idx])
        test_min = np.min(dates[test_idx])
        assert (test_min - train_max) == one_day, (
            f"fold {k}: gap between train_max ({train_max}) and test_min ({test_min}) "
            f"is {test_min - train_max}, expected 1 day"
        )


def test_slide_advances_correctly():
    """Across consecutive folds, train start advances by exactly slide_days days."""
    dates = _make_consecutive_dates(100)

    folds = walk_forward_train_test_slide(
        dates, train_days=30, test_days=7, slide_days=7
    )
    assert len(folds) >= 2
    seven_days = np.timedelta64(7, "D")

    for k in range(len(folds) - 1):
        train_idx_k = folds[k][0]
        train_idx_k1 = folds[k + 1][0]
        train_min_k = np.min(dates[train_idx_k])
        train_min_k1 = np.min(dates[train_idx_k1])
        assert (train_min_k1 - train_min_k) == seven_days, (
            f"fold {k}->{k+1}: train start advanced by {train_min_k1 - train_min_k}, "
            f"expected {seven_days}"
        )


def test_short_history_yields_no_folds():
    """A 35-day history with train=30, test=7 cannot fit a single fold."""
    dates = _make_consecutive_dates(35)

    folds = walk_forward_train_test_slide(
        dates, train_days=30, test_days=7, slide_days=7
    )
    assert folds == []


def test_invalid_args_raise():
    """Non-positive window sizes are rejected."""
    dates = _make_consecutive_dates(50)
    with pytest.raises(ValueError):
        walk_forward_train_test_slide(dates, train_days=0, test_days=7, slide_days=7)
    with pytest.raises(ValueError):
        walk_forward_train_test_slide(dates, train_days=30, test_days=-1, slide_days=7)
    with pytest.raises(ValueError):
        walk_forward_train_test_slide(dates, train_days=30, test_days=7, slide_days=0)
