"""Stage 4 EMOS-GB backtest (PROVISIONAL_v0.6) \u2014 tw=180, overlap-5.

Hypothesis: linear microclimate EMOS (Stage 2 / v0.5b) shows mean/median
divergence \u2014 medians improve, means regress. That pattern suggests
non-linear covariate interactions that gradient boosting can capture but
linear EMOS cannot. Stage 4 uses LightGBM (``fit_gbm``/``predict_gbm``)
to model the residual \u03bc/\u03c3 surface.

Config rationale:
- ``train_window_days=180`` matches v0.5b so the comparison is apples-to-
  apples; only the model family differs.
- ``GBMConfig(min_samples=100)`` \u2014 the default 500 was sized for 2yr
  training windows; at tw=180 we have ~180 samples/fold, which is plenty
  for 50 boosting rounds over 4\u20135 covariates but below the legacy
  threshold. Without this override every fold silently falls back to
  microclimate EMOS.
- ``n_estimators=50`` \u2014 deliberate underfit on a small-feature regime;
  200 rounds will memorize the training fold at this sample count.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kalshibot4.shared.calibration.v2.gbm import GBMConfig  # noqa: E402
from scripts.backtest.config import BacktestConfig  # noqa: E402
from scripts.backtest.run_backtest import run_backtest  # noqa: E402

DATA = ROOT / "data" / "backtest" / "full_1yr" / "consolidated" / "consolidated_clean.parquet"
OUT = ROOT / "data" / "backtest" / "results" / "stage4_full_1yr_v6_tw180"

STATIONS = ["KNYC", "KMDW", "KMIA", "KLAX", "KDEN"]


def main() -> int:
    print(f"[v6] data   = {DATA}", flush=True)
    print(f"[v6] output = {OUT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # tw=180 gives ~180 samples/fold, well below the default min_samples=500
    # which was sized for multi-year training windows. Drop it to 100 so the
    # GBM actually fits instead of falling back to microclimate EMOS.
    # n_estimators=50 is a deliberate underfit on the small-sample regime.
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
    print(f"[v6] config = {cfg}", flush=True)

    run_backtest(cfg)
    print("[v6] DONE", flush=True)

    pred = OUT / "predictions.parquet"
    print(
        f"[v6] predictions exists: {pred.exists()} "
        f"size={pred.stat().st_size if pred.exists() else 0}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        print(f"[v6] FATAL: {e}", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(rc)
