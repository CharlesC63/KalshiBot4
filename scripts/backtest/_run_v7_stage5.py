"""Stage 5 non-Gaussian EMOS backtest (PROVISIONAL_v0.7).

- stage=5, walk-forward, tw=90
- Overlap-5 stations only (KNYC/KMDW/KMIA/KLAX/KDEN)
- Default ``NonGaussianConfig`` gates non-Gaussian fitting to KDEN + KLAX
  only. KNYC/KMDW/KMIA will fall back to Gaussian seasonal EMOS inside
  ``fit_non_gaussian`` — this is expected behaviour for the default config.
  To extend coverage, pass a custom ``NonGaussianConfig(stations=[...])``
  through ``run_stage_5``.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.backtest.config import BacktestConfig  # noqa: E402
from scripts.backtest.run_backtest import run_backtest  # noqa: E402

DATA = ROOT / "data" / "backtest" / "full_1yr" / "consolidated" / "consolidated_clean.parquet"
OUT = ROOT / "data" / "backtest" / "results" / "stage5_full_1yr_v7_overlap5"

# Overlap-5 only — same rationale as the v5 / v6 drivers. KDEN + KLAX will
# actually fit a skewed-logistic NGR; the other three fall back to Gaussian
# seasonal EMOS per the default ``NonGaussianConfig``.
STATIONS = ["KNYC", "KMDW", "KMIA", "KLAX", "KDEN"]


def main() -> int:
    print(f"[v7] data   = {DATA}", flush=True)
    print(f"[v7] output = {OUT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = BacktestConfig(
        stations=STATIONS,
        fold_strategy="walk_forward",
        train_window_days=90,
        output_dir=OUT,
        stage=5,
        offline=True,
        fixture_path=DATA,
    )
    print(f"[v7] config = {cfg}", flush=True)

    run_backtest(cfg)
    print("[v7] DONE", flush=True)

    pred = OUT / "predictions.parquet"
    print(
        f"[v7] predictions exists: {pred.exists()} "
        f"size={pred.stat().st_size if pred.exists() else 0}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        print(f"[v7] FATAL: {e}", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(rc)
