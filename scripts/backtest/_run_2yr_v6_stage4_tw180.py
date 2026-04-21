"""v0.6 Stage 4 EMOS-GB @ tw=180 on 2yr data.

Rerun of v0.6 on the expanded training set. v0.6 on 1yr was +143.49%
catastrophic overfitting (50 trees x 31 leaves memorizing 180-sample
folds). With 2yr of data: same fold size, but the broader test
distribution may expose whether GBM CAN fit when it has more diverse
training folds to learn from across the full year's walk-forward.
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
OUT = ROOT / "data" / "backtest" / "results" / "stage4_full_2yr_v6_tw180"

STATIONS = ["KNYC", "KMDW", "KMIA", "KLAX", "KDEN"]


def main() -> int:
    print(f"[v6-2yr] data   = {DATA}", flush=True)
    print(f"[v6-2yr] output = {OUT}", flush=True)
    print(f"[v6-2yr] MICROCLIMATE_ROOT = {rb.MICROCLIMATE_ROOT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # Same GBM config as 1yr v0.6 so differences are attributable to data.
    gbm_cfg = GBMConfig(min_samples=100, n_estimators=50)
    cfg = BacktestConfig(
        stations=STATIONS,
        fold_strategy="walk_forward",
        train_window_days=180,
        output_dir=OUT,
        stage=4,
        offline=True,
        fixture_path=DATA,
        gbm_config=gbm_cfg,
    )
    print(f"[v6-2yr] config = {cfg}", flush=True)

    run_backtest(cfg)
    print("[v6-2yr] DONE", flush=True)

    pred = OUT / "predictions.parquet"
    print(f"[v6-2yr] predictions exists: {pred.exists()} size={pred.stat().st_size if pred.exists() else 0}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        print(f"[v6-2yr] FATAL: {e}", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(rc)
