"""§4.2 — Aggregate ``replay_results.parquet`` by walk-forward fold.

Consumes the §4.1b PnL replay output and the §4.2 walk-forward
``train=30 / test=7 / slide=7`` fold strategy, then emits per-fold metrics
that drive §4.3 backtest gates (a)–(d).

Usage
-----

    python scripts/backtest/aggregate_replay_by_fold.py \\
        --replay data/backtest/results/section4_replay/replay_results.parquet \\
        --train-days 30 --test-days 7 --slide-days 7 \\
        --output data/backtest/results/section4_replay/per_fold_metrics.parquet \\
        --summary data/backtest/results/section4_replay/per_fold_summary.json

Per-fold parquet schema (one row per fold)
------------------------------------------

* ``fold_idx`` — 0-based fold index.
* ``train_start``, ``train_end`` — inclusive ISO date strings of the train window.
* ``test_start``, ``test_end`` — inclusive ISO date strings of the test window.
* ``n_trades_train`` — kept replay rows whose ``fill_ts.date()`` falls in train.
* ``n_trades_test`` — kept replay rows whose ``fill_ts.date()`` falls in test.
* ``n_winners_test`` — count of test rows with ``is_winner == True``.
* ``hit_rate_test`` — winners / (winners + losers) on the test window.
* ``pnl_test_total``, ``pnl_test_mean``, ``pnl_test_std`` — using
  ``pnl_net_fees_dollars`` over the test window.
* ``n_edge_ge_005_test`` — test trades with ``edge >= 0.05``.
* ``hit_rate_edge_ge_005_test`` — hit rate on the edge≥0.05 subset.
* ``brier_test`` — Brier score from ``p_yes_model`` vs ``is_winner`` on test.
* ``per_station`` — JSON-encoded mapping of station -> {n_trades, hit_rate,
  pnl_total, pnl_mean} on the test window.
* ``insufficient_support`` — True iff ``n_trades_test < 5``.

Summary JSON schema
-------------------

* ``total_folds`` — number of folds emitted.
* ``folds_with_sufficient_support`` — folds with ``n_trades_test >= 5``.
* ``mean_hit_rate_edge_ge_005`` / ``median_hit_rate_edge_ge_005`` — across
  *sufficient-support* folds (NaN-skipped).
* ``mean_pnl_per_fold`` / ``median_pnl_per_fold`` — across sufficient folds.
* ``sharpness_pnl_stdev`` — stdev of per-fold ``pnl_test_total`` across
  sufficient folds.
* ``reliability_table`` — list of dicts {``bin_lower``, ``bin_upper``,
  ``n``, ``mean_p_yes_model``, ``empirical_hit_rate``} aggregated over **all**
  test rows across **all** folds (10 equal-width bins on [0,1]).
* ``folds_meeting_section_4_3_gate_a_precondition`` — list of fold_idx with
  ``n_trades_test >= 30``; gate (a) requires at least 3 such folds.

Inputs are NEVER modified.  Read-only consumption of replay parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make ``scripts.backtest.folds`` importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.backtest.folds import walk_forward_train_test_slide  # noqa: E402


# ---------------------------------------------------------------------------
# Core aggregation
# ---------------------------------------------------------------------------


def _coerce_is_winner(s: pd.Series) -> pd.Series:
    """Return an int8 series: 1 (True), 0 (False), -1 (missing/None)."""
    out = np.full(len(s), -1, dtype=np.int8)
    bool_mask = s.apply(lambda v: isinstance(v, (bool, np.bool_)) and v is not None)
    # cast carefully — values can be Python bool or numpy bool
    for i, v in enumerate(s.values):
        if isinstance(v, (bool, np.bool_)):
            out[i] = 1 if bool(v) else 0
    return pd.Series(out, index=s.index, dtype=np.int8)


def _hit_rate(is_winner_int: np.ndarray) -> float:
    """Hit rate = winners / (winners+losers); returns NaN if denom=0."""
    valid = is_winner_int >= 0
    denom = int(valid.sum())
    if denom == 0:
        return float("nan")
    return float((is_winner_int == 1).sum()) / denom


def _brier(p_yes: np.ndarray, is_winner_int: np.ndarray) -> float:
    """Mean Brier score over rows with valid is_winner.

    Brier = mean( (p_yes - y)^2 ) where y in {0,1}.
    """
    valid = (is_winner_int >= 0) & np.isfinite(p_yes)
    if not valid.any():
        return float("nan")
    p = p_yes[valid].astype(float)
    y = is_winner_int[valid].astype(float)
    return float(np.mean((p - y) ** 2))


def _per_station_breakdown(test_df: pd.DataFrame) -> dict:
    """Per-station {n_trades, hit_rate, pnl_total, pnl_mean} on test slice."""
    out: dict[str, dict] = {}
    if test_df.empty:
        return out
    for station, sub in test_df.groupby("station", dropna=False):
        iw = _coerce_is_winner(sub["is_winner"]).to_numpy()
        out[str(station)] = {
            "n_trades": int(len(sub)),
            "hit_rate": _hit_rate(iw),
            "pnl_total": float(sub["pnl_net_fees_dollars"].sum()),
            "pnl_mean": float(sub["pnl_net_fees_dollars"].mean())
            if len(sub) > 0
            else float("nan"),
        }
    return out


def _reliability_table(p_yes: np.ndarray, is_winner_int: np.ndarray, n_bins: int = 10) -> list[dict]:
    """10-bin reliability table on [0,1].

    For each bin: {bin_lower, bin_upper, n, mean_p_yes_model, empirical_hit_rate}.
    """
    valid = (is_winner_int >= 0) & np.isfinite(p_yes)
    p = p_yes[valid]
    y = is_winner_int[valid].astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out: list[dict] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        n = int(mask.sum())
        if n == 0:
            mean_p = float("nan")
            emp = float("nan")
        else:
            mean_p = float(p[mask].mean())
            emp = float(y[mask].mean())
        out.append(
            {
                "bin_lower": float(lo),
                "bin_upper": float(hi),
                "n": n,
                "mean_p_yes_model": mean_p,
                "empirical_hit_rate": emp,
            }
        )
    return out


def aggregate_replay_by_fold(
    replay_df: pd.DataFrame,
    train_days: int = 30,
    test_days: int = 7,
    slide_days: int = 7,
    min_trades_for_support: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Aggregate ``replay_df`` into per-fold metrics + a global summary.

    Args:
        replay_df: ``replay_results.parquet`` already loaded as a DataFrame.
            Only rows with ``dropped_reason`` null are used.
        train_days, test_days, slide_days: forwarded to
            ``walk_forward_train_test_slide``.
        min_trades_for_support: ``n_trades_test`` strictly below this is
            flagged ``insufficient_support``.

    Returns:
        (per_fold_df, summary_dict).
    """
    # Keep only rows that actually traded (dropped_reason is null).
    if "dropped_reason" in replay_df.columns:
        kept = replay_df[replay_df["dropped_reason"].isna()].copy()
    else:
        kept = replay_df.copy()

    if kept.empty:
        empty = pd.DataFrame(
            columns=[
                "fold_idx",
                "train_start",
                "train_end",
                "test_start",
                "test_end",
                "n_trades_train",
                "n_trades_test",
                "n_winners_test",
                "hit_rate_test",
                "pnl_test_total",
                "pnl_test_mean",
                "pnl_test_std",
                "n_edge_ge_005_test",
                "hit_rate_edge_ge_005_test",
                "brier_test",
                "per_station",
                "insufficient_support",
            ]
        )
        return empty, {
            "total_folds": 0,
            "folds_with_sufficient_support": 0,
            "mean_hit_rate_edge_ge_005": float("nan"),
            "median_hit_rate_edge_ge_005": float("nan"),
            "mean_pnl_per_fold": float("nan"),
            "median_pnl_per_fold": float("nan"),
            "sharpness_pnl_stdev": float("nan"),
            "reliability_table": [],
            "folds_meeting_section_4_3_gate_a_precondition": [],
            "params": {
                "train_days": train_days,
                "test_days": test_days,
                "slide_days": slide_days,
                "min_trades_for_support": min_trades_for_support,
            },
        }

    # Use ``fill_ts.date()`` (UTC) as the date axis.
    fill_ts = pd.to_datetime(kept["fill_ts"], utc=True)
    fill_dates = fill_ts.dt.tz_convert("UTC").dt.date.to_numpy()
    # Convert to np.datetime64('D') for fold arithmetic.
    fill_dates_dt = np.array(
        [np.datetime64(d, "D") for d in fill_dates], dtype="datetime64[D]"
    )
    kept = kept.assign(_fill_date=fill_dates_dt)

    # Generate folds on per-row dates (not on unique-dates array directly,
    # because walk_forward_train_test_slide indexes back into the input).
    folds = walk_forward_train_test_slide(
        fill_dates_dt,
        train_days=train_days,
        test_days=test_days,
        slide_days=slide_days,
    )

    # Pull arrays once.
    p_yes_all = kept["p_yes_model"].to_numpy(dtype=float, na_value=np.nan)
    edge_all = kept["edge"].to_numpy(dtype=float, na_value=np.nan)
    pnl_all = kept["pnl_net_fees_dollars"].to_numpy(dtype=float, na_value=np.nan)
    iw_int_all = _coerce_is_winner(kept["is_winner"]).to_numpy()

    rows: list[dict] = []
    all_test_p_yes: list[np.ndarray] = []
    all_test_iw: list[np.ndarray] = []

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_dates_in_fold = np.unique(fill_dates_dt[train_idx]) if len(train_idx) else np.array([], dtype="datetime64[D]")
        test_dates_in_fold = np.unique(fill_dates_dt[test_idx]) if len(test_idx) else np.array([], dtype="datetime64[D]")

        train_start = str(train_dates_in_fold.min()) if train_dates_in_fold.size else ""
        train_end = str(train_dates_in_fold.max()) if train_dates_in_fold.size else ""
        test_start = str(test_dates_in_fold.min()) if test_dates_in_fold.size else ""
        test_end = str(test_dates_in_fold.max()) if test_dates_in_fold.size else ""

        test_df = kept.iloc[test_idx]
        n_trades_train = int(len(train_idx))
        n_trades_test = int(len(test_idx))

        if n_trades_test == 0:
            hit_rate_test = float("nan")
            n_winners_test = 0
            pnl_total = 0.0
            pnl_mean = float("nan")
            pnl_std = float("nan")
            n_edge_ge_005_test = 0
            hr_edge = float("nan")
            brier = float("nan")
            per_station = {}
        else:
            iw_test = iw_int_all[test_idx]
            n_winners_test = int((iw_test == 1).sum())
            hit_rate_test = _hit_rate(iw_test)

            pnl_test = pnl_all[test_idx]
            pnl_total = float(np.nansum(pnl_test))
            pnl_mean = float(np.nanmean(pnl_test))
            pnl_std = float(np.nanstd(pnl_test, ddof=0)) if n_trades_test > 0 else float("nan")

            edge_test = edge_all[test_idx]
            edge_mask = np.isfinite(edge_test) & (edge_test >= 0.05)
            n_edge_ge_005_test = int(edge_mask.sum())
            if n_edge_ge_005_test == 0:
                hr_edge = float("nan")
            else:
                hr_edge = _hit_rate(iw_test[edge_mask])

            p_yes_test = p_yes_all[test_idx]
            brier = _brier(p_yes_test, iw_test)

            per_station = _per_station_breakdown(test_df)

            all_test_p_yes.append(p_yes_test)
            all_test_iw.append(iw_test)

        rows.append(
            {
                "fold_idx": fold_idx,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "n_trades_train": n_trades_train,
                "n_trades_test": n_trades_test,
                "n_winners_test": n_winners_test,
                "hit_rate_test": hit_rate_test,
                "pnl_test_total": pnl_total,
                "pnl_test_mean": pnl_mean,
                "pnl_test_std": pnl_std,
                "n_edge_ge_005_test": n_edge_ge_005_test,
                "hit_rate_edge_ge_005_test": hr_edge,
                "brier_test": brier,
                "per_station": json.dumps(per_station),
                "insufficient_support": bool(n_trades_test < min_trades_for_support),
            }
        )

    per_fold_df = pd.DataFrame(rows)

    # ---- Summary JSON ----
    if per_fold_df.empty:
        sufficient = per_fold_df
    else:
        sufficient = per_fold_df[~per_fold_df["insufficient_support"]]

    if all_test_p_yes:
        p_concat = np.concatenate(all_test_p_yes)
        iw_concat = np.concatenate(all_test_iw)
        rel_table = _reliability_table(p_concat, iw_concat, n_bins=10)
    else:
        rel_table = []

    def _safe_mean(s: pd.Series) -> float:
        return float(s.dropna().mean()) if not s.dropna().empty else float("nan")

    def _safe_median(s: pd.Series) -> float:
        return float(s.dropna().median()) if not s.dropna().empty else float("nan")

    gate_a_folds = (
        per_fold_df.loc[per_fold_df["n_trades_test"] >= 30, "fold_idx"].astype(int).tolist()
        if not per_fold_df.empty
        else []
    )

    summary = {
        "total_folds": int(len(per_fold_df)),
        "folds_with_sufficient_support": int(len(sufficient)),
        "mean_hit_rate_edge_ge_005": _safe_mean(sufficient["hit_rate_edge_ge_005_test"])
        if not sufficient.empty
        else float("nan"),
        "median_hit_rate_edge_ge_005": _safe_median(sufficient["hit_rate_edge_ge_005_test"])
        if not sufficient.empty
        else float("nan"),
        "mean_pnl_per_fold": _safe_mean(sufficient["pnl_test_total"])
        if not sufficient.empty
        else float("nan"),
        "median_pnl_per_fold": _safe_median(sufficient["pnl_test_total"])
        if not sufficient.empty
        else float("nan"),
        "sharpness_pnl_stdev": float(sufficient["pnl_test_total"].std(ddof=0))
        if len(sufficient) >= 1
        else float("nan"),
        "reliability_table": rel_table,
        "folds_meeting_section_4_3_gate_a_precondition": gate_a_folds,
        "params": {
            "train_days": train_days,
            "test_days": test_days,
            "slide_days": slide_days,
            "min_trades_for_support": min_trades_for_support,
        },
    }
    return per_fold_df, summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    p.add_argument("--replay", required=True, type=Path,
                   help="Path to replay_results.parquet (§4.1b output).")
    p.add_argument("--train-days", type=int, default=30)
    p.add_argument("--test-days", type=int, default=7)
    p.add_argument("--slide-days", type=int, default=7)
    p.add_argument("--output", required=True, type=Path,
                   help="Per-fold metrics parquet output path.")
    p.add_argument("--summary", required=True, type=Path,
                   help="Summary JSON output path.")
    p.add_argument("--min-trades-for-support", type=int, default=5)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    df = pd.read_parquet(args.replay)
    per_fold, summary = aggregate_replay_by_fold(
        df,
        train_days=args.train_days,
        test_days=args.test_days,
        slide_days=args.slide_days,
        min_trades_for_support=args.min_trades_for_support,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    per_fold.to_parquet(args.output, index=False)

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    # Replace NaN/Inf with None so the JSON is parseable by strict consumers.
    def _clean(o):
        if isinstance(o, float):
            return o if np.isfinite(o) else None
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        return o
    with args.summary.open("w") as f:
        json.dump(_clean(summary), f, indent=2, default=str)

    # Console banner.
    print(f"[aggregate_replay_by_fold] folds: {summary['total_folds']}, "
          f"sufficient-support: {summary['folds_with_sufficient_support']}")
    print(f"[aggregate_replay_by_fold] mean hit rate (edge>=0.05): "
          f"{summary['mean_hit_rate_edge_ge_005']}")
    print(f"[aggregate_replay_by_fold] median hit rate (edge>=0.05): "
          f"{summary['median_hit_rate_edge_ge_005']}")
    print(f"[aggregate_replay_by_fold] mean per-fold PnL: "
          f"{summary['mean_pnl_per_fold']}")
    print(f"[aggregate_replay_by_fold] median per-fold PnL: "
          f"{summary['median_pnl_per_fold']}")
    print(f"[aggregate_replay_by_fold] §4.3 gate-(a) folds (n_trades_test>=30): "
          f"{summary['folds_meeting_section_4_3_gate_a_precondition']}")
    print(f"[aggregate_replay_by_fold] wrote {args.output}")
    print(f"[aggregate_replay_by_fold] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
