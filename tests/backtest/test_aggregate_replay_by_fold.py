"""Tests for ``aggregate_replay_by_fold`` (§4.2).

Validates per-fold aggregation of a synthetic replay-results DataFrame:

* Fold assignment uses ``fill_ts.date()`` (UTC) — not ``settlement_date`` or
  any other field.
* Per-fold test PnL sums to total PnL across all kept rows that fall in
  *any* fold's test window.
* Folds with zero (or fewer than ``min_trades_for_support``) trades are
  flagged via ``insufficient_support``.
* Brier score is computed from ``p_yes_model`` vs ``is_winner`` (boolean).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.backtest.aggregate_replay_by_fold import aggregate_replay_by_fold


def _make_replay_frame(
    n_days: int = 60,
    fills_per_day: int = 4,
    start: str = "2026-01-01",
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic kept-only replay frame with all columns the aggregator reads."""
    rng = np.random.default_rng(seed)
    rows = []
    start_ts = pd.Timestamp(start, tz="UTC")
    for d in range(n_days):
        day_ts = start_ts + pd.Timedelta(days=d)
        for k in range(fills_per_day):
            ts = day_ts + pd.Timedelta(hours=8 + k)
            p_yes = float(rng.uniform(0.05, 0.95))
            edge = float(rng.uniform(-0.10, 0.30))
            is_win = bool(rng.random() < p_yes)
            pnl = float(rng.normal(0.1, 1.5))
            rows.append(
                {
                    "fill_id": f"f{d:03d}-{k}",
                    "ticker": "KXHIGHNY-26X-T70",
                    "station": ["KNYC", "KMDW", "KLAX", "KMIA"][k % 4],
                    "settlement_date": (day_ts + pd.Timedelta(days=1)).date().isoformat(),
                    "fill_ts": ts,
                    "side": "yes",
                    "action": "buy",
                    "p_yes_model": p_yes,
                    "p_market": float(np.clip(p_yes - edge, 0.01, 0.99)),
                    "edge": edge,
                    "pnl_net_fees_dollars": pnl,
                    "is_winner": is_win,
                    "dropped_reason": None,
                }
            )
    return pd.DataFrame(rows)


def test_fold_assignment_uses_fill_ts_date():
    """Fold dates must be derived from ``fill_ts.date()`` (UTC)."""
    df = _make_replay_frame(n_days=60, fills_per_day=4)

    per_fold, summary = aggregate_replay_by_fold(
        df, train_days=30, test_days=7, slide_days=7
    )

    # 60 unique dates → ⌊(60-30-7)/7⌋ + 1 = 4 folds.
    assert len(per_fold) == 4
    # Train start of fold 0 should be earliest fill_ts.date().
    earliest = pd.to_datetime(df["fill_ts"], utc=True).dt.date.min().isoformat()
    assert per_fold.iloc[0]["train_start"] == earliest
    # Train and test windows must have train_end + 1 day == test_start.
    for _, row in per_fold.iterrows():
        train_end = pd.Timestamp(row["train_end"]).date()
        test_start = pd.Timestamp(row["test_start"]).date()
        assert (test_start - train_end).days == 1


def test_per_fold_metrics_sum_to_total():
    """Sum of per-fold test-window PnL == total PnL of rows in ANY fold's test window.

    With ``slide_days == test_days``, every kept row whose fill_date falls in
    a [train_end, train_end+test_days) window is counted in exactly one fold's
    test set, so the sum equals total PnL of those rows.
    """
    df = _make_replay_frame(n_days=60, fills_per_day=4)
    per_fold, _ = aggregate_replay_by_fold(
        df, train_days=30, test_days=7, slide_days=7
    )

    # Identify the union of test windows across folds.
    test_dates: set = set()
    for _, row in per_fold.iterrows():
        ts = pd.Timestamp(row["test_start"]).date()
        te = pd.Timestamp(row["test_end"]).date()
        d = ts
        while d <= te:
            test_dates.add(d)
            d = d + pd.Timedelta(days=1).to_pytimedelta() if hasattr(pd.Timedelta(days=1), "to_pytimedelta") else d + pd.Timedelta(days=1)
    # Re-use a simpler date increment.
    expected = df.copy()
    expected["fill_date"] = pd.to_datetime(expected["fill_ts"], utc=True).dt.tz_convert("UTC").dt.date
    expected_pnl = expected.loc[expected["fill_date"].isin(test_dates), "pnl_net_fees_dollars"].sum()

    summed = per_fold["pnl_test_total"].sum()
    assert summed == pytest.approx(float(expected_pnl), rel=1e-9, abs=1e-9)


def test_insufficient_support_marked():
    """A fold whose test window has fewer than ``min_trades_for_support`` trades is flagged.

    Strategy: build 60 unique consecutive days with 4 fills/day everywhere
    EXCEPT the first fold's test window (days 30..36) which gets only 1
    fill/day → 7 trades total. With ``min_trades_for_support=10`` that fold
    must be flagged ``insufficient_support``; with the default of 5 it must
    NOT be flagged (sanity check that the threshold is honored).
    """
    df = _make_replay_frame(n_days=60, fills_per_day=4)
    df["_d"] = pd.to_datetime(df["fill_ts"], utc=True).dt.tz_convert("UTC").dt.date
    sparse_start = df["_d"].min() + pd.Timedelta(days=30).to_pytimedelta()
    sparse_end = df["_d"].min() + pd.Timedelta(days=36).to_pytimedelta()
    sparse_mask = (df["_d"] >= sparse_start) & (df["_d"] <= sparse_end)
    # In sparse window, keep only the first fill (k=0, station==KNYC) per day.
    sparse_part = df[sparse_mask].groupby("_d", as_index=False).head(1)
    dense_part = df[~sparse_mask]
    df2 = pd.concat([dense_part, sparse_part], ignore_index=True).drop(columns=["_d"])
    df2 = df2.sort_values("fill_ts").reset_index(drop=True)

    # Threshold high enough to flag the sparse fold.
    per_fold, _ = aggregate_replay_by_fold(
        df2, train_days=30, test_days=7, slide_days=7,
        min_trades_for_support=10,
    )
    assert per_fold.iloc[0]["n_trades_test"] == 7
    assert bool(per_fold.iloc[0]["insufficient_support"]) is True

    # Default threshold (5): sparse fold has 7 trades, NOT flagged.
    per_fold_default, _ = aggregate_replay_by_fold(
        df2, train_days=30, test_days=7, slide_days=7
    )
    assert per_fold_default.iloc[0]["n_trades_test"] == 7
    assert bool(per_fold_default.iloc[0]["insufficient_support"]) is False

    # An empty replay frame yields zero folds and a clean empty summary.
    empty = df2.iloc[0:0]
    per_fold_empty, summary_empty = aggregate_replay_by_fold(
        empty, train_days=30, test_days=7, slide_days=7
    )
    assert len(per_fold_empty) == 0
    assert summary_empty["total_folds"] == 0
    assert summary_empty["folds_with_sufficient_support"] == 0


def test_brier_computed_from_p_yes_model_and_is_winner():
    """Verify Brier formula: mean( (p_yes - y)^2 ) on a known small case."""
    # Construct a frame with exactly 37 unique consecutive days and the SAME
    # p_yes / is_winner pattern on every test row, so we can hand-compute Brier.
    # 30 train + 7 test → exactly 1 fold.
    rows = []
    start = pd.Timestamp("2026-01-01", tz="UTC")
    for d in range(37):
        ts = start + pd.Timedelta(days=d, hours=12)
        rows.append(
            {
                "fill_id": f"a{d:02d}",
                "ticker": "KXHIGHNY-26X-T70",
                "station": "KNYC",
                "settlement_date": (ts + pd.Timedelta(days=1)).date().isoformat(),
                "fill_ts": ts,
                "side": "yes",
                "action": "buy",
                "p_yes_model": 0.7,
                "p_market": 0.5,
                "edge": 0.2,
                "pnl_net_fees_dollars": 1.0,
                # Test rows (last 7 days) alternate winner/loser for known Brier.
                "is_winner": (d >= 30 and (d - 30) % 2 == 0),
                "dropped_reason": None,
            }
        )
    df = pd.DataFrame(rows)
    per_fold, _ = aggregate_replay_by_fold(
        df, train_days=30, test_days=7, slide_days=7
    )
    assert len(per_fold) == 1

    # Test window: 7 rows, p_yes=0.7. is_winner pattern (d-30)%2==0:
    # d=30,31,32,33,34,35,36 → True,False,True,False,True,False,True
    # 4 True, 3 False.
    # Brier = (4*(0.7-1)^2 + 3*(0.7-0)^2) / 7
    #       = (4*0.09 + 3*0.49) / 7 = (0.36 + 1.47) / 7 = 1.83 / 7 = 0.2614285...
    expected = (4 * (0.7 - 1) ** 2 + 3 * (0.7 - 0) ** 2) / 7
    assert per_fold.iloc[0]["brier_test"] == pytest.approx(expected, rel=1e-9, abs=1e-12)
    # Sanity: hit rate should be 4/7.
    assert per_fold.iloc[0]["hit_rate_test"] == pytest.approx(4 / 7, rel=1e-9)
