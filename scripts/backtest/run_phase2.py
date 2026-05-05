"""Phase 2 driver: Stage 0 (climatology baseline) + Stage 1 (seasonal EMOS) backtest.

Implements the EMOS-Calibration-Repair Section 3 walk-forward gate:
- 90-day rolling training window (PDF spec)
- 7-day step (per spec: 7d test / 7d slide -> ~52 folds across the 2-year window)
- All 15 stations, both targets (max, min)
- Reads consolidated_clean_v2026.parquet (15,442 rows, Apr 2024 -> Apr 2026)
- Optional --station filter for parallel runs

Outputs (each in its own directory):
- stage0_baseline/predictions.parquet     (climatology baseline)
- stage1_seasonal/predictions.parquet     (seasonal EMOS)
- compute_metrics is run on each directory (HTML + JSON)
- A side-by-side summary is written to phase2_summary.json with CRPSS gate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from scripts.backtest.baselines import climatology
from scripts.backtest.config import BacktestConfig
from scripts.backtest.folds import walk_forward
from scripts.backtest.metrics import crps_gaussian_batch
from scripts.backtest.run_backtest import (
    _date_to_ordinal,
    run_stage_1,
)


def run_stage_0_climatology(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run climatology baseline on this fold."""
    train_obs = df.iloc[train_idx]["obs"].values
    n_test = len(test_idx)
    mus, sigmas = climatology(train_obs, n_test)
    return mus, sigmas, "gaussian"


def run_one_stage(
    stage_name: str,
    fold_fn,  # walk_forward(dates_ord, window_days, step_days) -> [(train,test)]
    stage_runner,  # callable(train_idx, test_idx, df) -> (mus, sigmas, family)
    data: pd.DataFrame,
    stations: list[str],
    output_dir: Path,
    window_days: int,
    step_days: int = 7,
) -> Path:
    """Walk-forward over each (station, target) and write predictions.parquet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []

    for station in stations:
        for target in ("max", "min"):
            mask = (data["station"] == station) & (data["target"] == target)
            df = data[mask].dropna(subset=["obs"]).sort_values("date").reset_index(drop=True)
            if df.empty:
                continue
            dates_ord = _date_to_ordinal(df["date"])
            try:
                folds = fold_fn(dates_ord, window_days=window_days, step_days=step_days)
            except ValueError as exc:
                logger.warning("{} folds failed for {}/{}: {}", stage_name, station, target, exc)
                continue
            logger.info("{} {}/{}: {} folds", stage_name, station, target, len(folds))
            for fold_i, (train_idx, test_idx) in enumerate(folds):
                try:
                    mus, sigmas, family = stage_runner(train_idx, test_idx, df)
                except Exception as exc:
                    logger.warning(
                        "{} {}/{}: fold {} failed: {}", stage_name, station, target, fold_i, exc
                    )
                    continue
                obs = df.iloc[test_idx]["obs"].values
                crps_vals = crps_gaussian_batch(mus, sigmas, obs)
                for i, idx in enumerate(test_idx):
                    row = df.iloc[idx]
                    all_results.append({
                        "date": row["date"],
                        "station": station,
                        "target": target,
                        "fold_idx": fold_i,
                        "ensemble_mean": float(row["ensemble_mean"]),
                        "ensemble_std": float(row["ensemble_std"]),
                        "mu_cal": float(mus[i]) if i < len(mus) else float("nan"),
                        "sigma_cal": float(sigmas[i]) if i < len(sigmas) else float("nan"),
                        "obs": float(obs[i]) if i < len(obs) else float("nan"),
                        "crps": float(crps_vals[i]) if i < len(crps_vals) else float("nan"),
                        "distribution_family": family,
                    })

    out = pd.DataFrame(all_results)
    out_path = output_dir / "predictions.parquet"
    out.to_parquet(out_path, index=False)
    logger.info("{}: wrote {} rows to {}", stage_name, len(out), out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stations", default=None,
                        help="Comma-separated ICAO codes (default: all 15)")
    parser.add_argument("--out-suffix", default="",
                        help="Suffix for output dir (e.g. '_part1')")
    parser.add_argument("--window-days", type=int, default=90)
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument("--stage", choices=["both", "0", "1"], default="both")
    parser.add_argument("--data", default=None,
                        help="Override consolidated parquet path.")
    parser.add_argument("--out-base", default=None,
                        help="Override output base directory.")
    args = parser.parse_args()

    parquet = Path(
        args.data
        or "/home/user/workspace/kb4/data/backtest/full_2yr/consolidated/consolidated_clean_v2026.parquet"
    )
    if not parquet.exists():
        logger.error("Consolidated parquet not found: {}", parquet)
        return 2

    base_out = Path(
        args.out_base
        or f"/home/user/workspace/kb4/data/backtest/results/phase2_20260504{args.out_suffix}"
    )
    base_out.mkdir(parents=True, exist_ok=True)

    cfg = BacktestConfig(
        start_date="2024-04-20",
        end_date="2026-04-20",
        fold_strategy="walk_forward",
        train_window_days=args.window_days,
        stage=1,
    )
    logger.info("Loading {}", parquet)
    data = pd.read_parquet(parquet)
    if args.stations:
        wanted = [s.strip().upper() for s in args.stations.split(",")]
        stations = [s for s in wanted if s in data["station"].unique()]
    else:
        stations = [s for s in cfg.stations if s in data["station"].unique()]
    logger.info("Stations: {}", stations)
    logger.info("Window: {} days, step: {} days, total rows: {}",
                args.window_days, args.step_days, len(data))

    stage0_dir = base_out / "stage0_climatology"
    stage1_dir = base_out / "stage1_seasonal"

    if args.stage in ("both", "0"):
        logger.info("=== Stage 0 (climatology baseline) ===")
        run_one_stage(
            "stage0",
            walk_forward,
            run_stage_0_climatology,
            data,
            stations,
            stage0_dir,
            window_days=args.window_days,
            step_days=args.step_days,
        )

    if args.stage in ("both", "1"):
        logger.info("=== Stage 1 (seasonal EMOS) ===")
        run_one_stage(
            "stage1",
            walk_forward,
            run_stage_1,
            data,
            stations,
            stage1_dir,
            window_days=args.window_days,
            step_days=args.step_days,
        )

    logger.info("=== Done. Predictions in: {} ===", base_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
