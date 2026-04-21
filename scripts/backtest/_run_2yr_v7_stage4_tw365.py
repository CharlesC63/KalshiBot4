"""v0.7 Stage 4 EMOS-GB @ tw=365 on 2yr data (NEW — only possible at 2yr).

Hypothesis: at tw=180 GBM memorized folds catastrophically. At tw=365
(one full seasonal cycle per fold) the 50-tree x 31-leaf capacity is
smaller relative to sample size and the model must generalize across
seasons. min_samples raised to 200 to match the larger folds.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Point microclimate loader at the 2yr tree BEFORE importing run_backtest.
import scripts.backtest.run_backtest as rb  # noqa: E402
rb.MICROCLIMATE_ROOT = Path(__file__).resolve().parents[2] / "data" / "backtest" / "full_2yr" / "microclimate"

from kalshibot4.shared.calibration.v2.gbm import GBMConfig  # noqa: E402
from scripts.backtest.config import BacktestConfig  # noqa: E402
from scripts.backtest.run_backtest import run_backtest  # noqa: E402

DATA = ROOT / "data" / "backtest" / "full_2yr" / "consolidated" / "consolidated_clean.parquet"
OUT = ROOT / "data" / "backtest" / "results" / "stage4_full_2yr_v7_tw365"

STATIONS = ["KNYC", "KMDW", "KMIA", "KLAX", "KDEN"]


def main() -> int:
    print(f"[v7-2yr] data   = {DATA}", flush=True)
    print(f"[v7-2yr] output = {OUT}", flush=True)
    print(f"[v7-2yr] MICROCLIMATE_ROOT = {rb.MICROCLIMATE_ROOT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # Full seasonal cycle per fold. Larger samples_per_fold -> can raise
    # min_samples without triggering EMOS fallback.
    gbm_cfg = GBMConfig(min_samples=200, n_estimators=50)
    cfg = BacktestConfig(
        stations=STATIONS,
        fold_strategy="walk_forward",
        train_window_days=365,
        output_dir=OUT,
        stage=4,
        offline=True,
        fixture_path=DATA,
        gbm_config=gbm_cfg,
    )
    print(f"[v7-2yr] config = {cfg}", flush=True)

    run_backtest(cfg)
    print("[v7-2yr] DONE", flush=True)

    pred = OUT / "predictions.parquet"
    print(f"[v7-2yr] predictions exists: {pred.exists()} size={pred.stat().st_size if pred.exists() else 0}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        print(f"[v7-2yr] FATAL: {e}", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(rc)
