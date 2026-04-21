"""v0.3 Stage 1 seasonal EMOS @ tw=180 on 2yr data.

Hypothesis: the extra training data from 2yr backfill makes a doubled
window competitive or better than tw=90, because each fold now has 180
samples to estimate the 10-parameter seasonal EMOS.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.backtest.config import BacktestConfig  # noqa: E402
from scripts.backtest.run_backtest import run_backtest  # noqa: E402

DATA = ROOT / "data" / "backtest" / "full_2yr" / "consolidated" / "consolidated_clean.parquet"
OUT = ROOT / "data" / "backtest" / "results" / "stage1_full_2yr_v3_tw180"

STATIONS = [
    "KATL", "KBOS", "KDCA", "KDEN", "KDFW", "KHOU", "KLAS", "KLAX",
    "KMDW", "KMIA", "KMSP", "KNYC", "KPHX", "KSEA", "KSFO",
]


def main() -> int:
    print(f"[v3-2yr-tw180] data   = {DATA}", flush=True)
    print(f"[v3-2yr-tw180] output = {OUT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = BacktestConfig(
        stations=STATIONS,
        fold_strategy="walk_forward",
        train_window_days=180,
        output_dir=OUT,
        stage=1,
        offline=True,
        fixture_path=DATA,
    )
    print(f"[v3-2yr-tw180] config = {cfg}", flush=True)

    run_backtest(cfg)
    print("[v3-2yr-tw180] DONE", flush=True)

    pred = OUT / "predictions.parquet"
    print(f"[v3-2yr-tw180] predictions exists: {pred.exists()} size={pred.stat().st_size if pred.exists() else 0}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        print(f"[v3-2yr-tw180] FATAL: {e}", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(rc)
