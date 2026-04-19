"""Backtest runner CLI.

Loads data, assembles folds, fits the specified calibration stage on
train folds, predicts on test folds, and writes results to Parquet.

Usage
-----
::

    python scripts/backtest/run_backtest.py \\
        --stage 1 \\
        --fold-strategy walk_forward \\
        --station KNYC \\
        --start 2022-01-01 --end 2024-12-31 \\
        --output-dir data/backtest/results/stage1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.backtest.config import BacktestConfig
from scripts.backtest.folds import make_folds
from scripts.backtest.metrics import crps_gaussian_batch


def _date_to_ordinal(dates: pd.Series) -> np.ndarray:
    """Convert ISO date strings to integer ordinals for fold generation."""
    return np.array(
        [pd.Timestamp(d).toordinal() for d in dates], dtype=np.int64
    )


def _date_to_year(dates: pd.Series) -> np.ndarray:
    return np.array([int(str(d)[:4]) for d in dates], dtype=np.int32)


def _date_to_doy(dates: pd.Series) -> np.ndarray:
    return np.array([pd.Timestamp(d).timetuple().tm_yday for d in dates], dtype=np.int32)


def run_stage_1(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit Stage 1 Seasonal EMOS on train, predict on test."""
    from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal, predict_seasonal

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]

    try:
        params = fit_seasonal(
            ensemble_mean=train["ensemble_mean"].values,
            ensemble_std=train["ensemble_std"].values,
            doy=_date_to_doy(train["date"]),
            observations=train["obs"].values,
            station=df["station"].iloc[0] if "station" in df.columns else "",
            target=df["target"].iloc[0] if "target" in df.columns else "",
        )
    except ValueError as exc:
        logger.warning("Stage 1 fit failed: {}; using identity params.", exc)
        from kalshibot4.shared.models import EMOSParamsV2
        params = EMOSParamsV2()

    mus, sigmas = [], []
    test_doy = _date_to_doy(test["date"])
    for _i, (mu_e, sig_e, doy_i) in enumerate(
        zip(test["ensemble_mean"].values, test["ensemble_std"].values, test_doy, strict=False)
    ):
        mu, sigma = predict_seasonal(float(mu_e), float(sig_e), int(doy_i), params)
        mus.append(mu)
        sigmas.append(sigma)
    family = getattr(params, "distribution_family", "gaussian") or "gaussian"
    return np.array(mus), np.array(sigmas), family


def run_stage_2(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit Stage 2 Microclimate EMOS (falls back to seasonal for non-overlap stations)."""
    from kalshibot4.shared.calibration.v2.microclimate import (
        fit_microclimate,
        predict_microclimate,
    )

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    station = df["station"].iloc[0] if "station" in df.columns else ""

    try:
        params = fit_microclimate(
            ensemble_mean=train["ensemble_mean"].values,
            ensemble_std=train["ensemble_std"].values,
            doy=_date_to_doy(train["date"]),
            observations=train["obs"].values,
            station=station,
            feature_data=None,  # no extra covariates in offline mode
            target=df["target"].iloc[0] if "target" in df.columns else "",
        )
    except ValueError as exc:
        logger.warning("Stage 2 fit failed: {}; using identity params.", exc)
        from kalshibot4.shared.models import EMOSParamsV2
        params = EMOSParamsV2()

    mus, sigmas = [], []
    test_doy = _date_to_doy(test["date"])
    for mu_e, sig_e, doy_i in zip(
        test["ensemble_mean"].values, test["ensemble_std"].values, test_doy, strict=False
    ):
        mu, sigma = predict_microclimate(float(mu_e), float(sig_e), int(doy_i), params)
        mus.append(mu)
        sigmas.append(sigma)
    family = getattr(params, "distribution_family", "gaussian") or "gaussian"
    return np.array(mus), np.array(sigmas), family


def run_stage_n(
    stage: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Dispatch to the correct stage runner."""
    if stage == 1:
        return run_stage_1(train_idx, test_idx, df)
    if stage == 2:
        return run_stage_2(train_idx, test_idx, df)
    # Stages 3–5: fall back to Stage 2 in offline/fixture mode
    # (full stage 3–5 require live atmospheric covariates).
    logger.info("Stage {}: using Stage 2 as proxy in offline/fixture mode.", stage)
    return run_stage_2(train_idx, test_idx, df)


def run_backtest(config: BacktestConfig) -> None:
    """Execute the full backtest pipeline for one config."""
    if config.offline and config.fixture_path and config.fixture_path.exists():
        data = pd.read_parquet(config.fixture_path)
    else:
        logger.error(
            "No data source available. Use --offline with --fixture, or "
            "run backfill_obs.py + backfill_ensembles.py first."
        )
        return

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    stations = config.stations
    if "station" in data.columns:
        stations = [s for s in stations if s in data["station"].unique()]

    for station in stations:
        for target in ["max", "min"]:
            mask = (data["station"] == station) & (data["target"] == target)
            df = data[mask].sort_values("date").reset_index(drop=True)
            if df.empty:
                continue

            logger.info("Running stage {} for {}/{}", config.stage, station, target)

            dates_ord = _date_to_ordinal(df["date"])
            years = _date_to_year(df["date"])

            try:
                folds = make_folds(
                    dates=dates_ord,
                    years=years,
                    strategy=config.fold_strategy,
                    window_days=config.train_window_days,
                )
            except ValueError as exc:
                logger.warning("Fold generation failed for {}/{}: {}", station, target, exc)
                continue

            for fold_i, (train_idx, test_idx) in enumerate(folds):
                try:
                    mus, sigmas, family = run_stage_n(config.stage, train_idx, test_idx, df)
                except Exception as exc:
                    logger.warning("Stage {} failed for fold {}: {}", config.stage, fold_i, exc)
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

    if all_results:
        result_df = pd.DataFrame(all_results)
        out_path = output_dir / "predictions.parquet"
        result_df.to_parquet(out_path, index=False)
        logger.info("Saved {} predictions to {}", len(result_df), out_path)
    else:
        logger.warning("No predictions generated.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KB4 backtest for a single stage.")
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--station", default=None)
    parser.add_argument("--fold-strategy", default="walk_forward")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--output-dir", default="data/backtest/results/stage1")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fixture", default=None)
    args = parser.parse_args()

    config = BacktestConfig(
        start_date=args.start,
        end_date=args.end,
        fold_strategy=args.fold_strategy,
        output_dir=Path(args.output_dir),
        stage=args.stage,
        offline=args.offline,
        fixture_path=Path(args.fixture) if args.fixture else None,
    )
    if args.station:
        config.stations = [s.strip().upper() for s in args.station.split(",")]

    run_backtest(config)


if __name__ == "__main__":
    main()
