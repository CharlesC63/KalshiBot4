"""Nightly CI regression check for backtest CRPS.

Compares the current stage's mean CRPS from a results parquet against a
frozen baseline JSON.  Exits with a non-zero status code if the regression
exceeds 1% (configurable).

Usage
-----
::

    python scripts/backtest/ci_check.py \\
        --results-dir data/backtest/results/stage1 \\
        --frozen-baseline scripts/backtest/baselines/frozen_2023_2024.json

Exit codes
----------
0 — CRPS within acceptable bounds (no regression).
1 — CRPS regression exceeds threshold.
2 — Input data missing or malformed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.backtest.metrics import crps_gaussian_batch

DEFAULT_REGRESSION_THRESHOLD = 0.01  # 1%


def load_results(results_dir: Path) -> pd.DataFrame:
    pred_path = results_dir / "predictions.parquet"
    if not pred_path.exists():
        logger.error("No predictions.parquet found in {}", results_dir)
        sys.exit(2)
    return pd.read_parquet(pred_path)


def load_frozen_baseline(baseline_path: Path) -> dict:
    if not baseline_path.exists():
        logger.warning(
            "Frozen baseline {} not found; skipping regression check. "
            "Generate with: python scripts/backtest/ci_check.py --write-baseline ...",
            baseline_path,
        )
        return {}
    with baseline_path.open() as f:
        return json.load(f)


def compute_current_crps(df: pd.DataFrame) -> dict[str, float]:
    """Compute mean CRPS per station/target and overall."""
    valid = df.dropna(subset=["mu_cal", "sigma_cal", "obs"])
    if valid.empty:
        return {}

    result: dict[str, float] = {}
    for station in valid["station"].unique():
        for target in valid["target"].unique():
            mask = (valid["station"] == station) & (valid["target"] == target)
            s = valid[mask]
            crps_vals = crps_gaussian_batch(
                s["mu_cal"].values, s["sigma_cal"].values, s["obs"].values
            )
            result[f"{station}/{target}"] = float(np.mean(crps_vals))

    all_crps = crps_gaussian_batch(
        valid["mu_cal"].values, valid["sigma_cal"].values, valid["obs"].values
    )
    result["overall"] = float(np.mean(all_crps))
    return result


def check_regression(
    current: dict[str, float],
    baseline: dict[str, float],
    threshold: float = DEFAULT_REGRESSION_THRESHOLD,
) -> bool:
    """Return True if current CRPS is within acceptable bounds of baseline.

    A *lower* CRPS is better, so regression = current > baseline * (1 + threshold).
    """
    all_ok = True
    for key, base_crps in baseline.items():
        cur_crps = current.get(key)
        if cur_crps is None:
            logger.warning("Key {} not found in current results; skipping.", key)
            continue
        rel_change = (cur_crps - base_crps) / max(base_crps, 1e-9)
        if rel_change > threshold:
            logger.error(
                "CRPS REGRESSION: {} current={:.4f} baseline={:.4f} delta={:+.2%} "
                "(threshold={:.1%})",
                key, cur_crps, base_crps, rel_change, threshold,
            )
            all_ok = False
        else:
            logger.info(
                "OK: {} current={:.4f} baseline={:.4f} delta={:+.2%}",
                key, cur_crps, base_crps, rel_change,
            )
    return all_ok


def write_baseline(current: dict[str, float], baseline_path: Path) -> None:
    """Write current CRPS as the new frozen baseline."""
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    with baseline_path.open("w") as f:
        json.dump(current, f, indent=2)
    logger.info("Wrote frozen baseline to {}", baseline_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="CI regression check for backtest CRPS.")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument(
        "--frozen-baseline",
        default="scripts/backtest/baselines/frozen_2023_2024.json",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLD,
        help="Max allowed relative CRPS increase (default 0.01 = 1%%)",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Write current CRPS as the new frozen baseline and exit 0.",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    baseline_path = Path(args.frozen_baseline)

    df = load_results(results_dir)
    current = compute_current_crps(df)

    if not current:
        logger.error("No valid predictions found in {}", results_dir)
        sys.exit(2)

    logger.info("Current CRPS: {}", current)

    if args.write_baseline:
        write_baseline(current, baseline_path)
        sys.exit(0)

    baseline = load_frozen_baseline(baseline_path)
    if not baseline:
        logger.warning("No frozen baseline found; writing current as baseline.")
        write_baseline(current, baseline_path)
        sys.exit(0)

    ok = check_regression(current, baseline, threshold=args.threshold)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
