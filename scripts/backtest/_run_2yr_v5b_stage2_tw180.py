"""v0.5b Stage 2 microclimate EMOS @ tw=180 on 2yr data.

Rerun of v0.5b on the expanded training set. v0.5b on 1yr was +3.02%
vs v0.3 overlap-5 with per-station signal mixed (KMIA -9.4% improvement,
KDEN +9.8% regression). Does more data close the gap or flip the sign?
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

from scripts.backtest.config import BacktestConfig  # noqa: E402
from scripts.backtest.run_backtest import run_backtest  # noqa: E402

DATA = ROOT / "data" / "backtest" / "full_2yr" / "consolidated" / "consolidated_clean.parquet"
OUT = ROOT / "data" / "backtest" / "results" / "stage2_full_2yr_v5b_tw180"

STATIONS = ["KNYC", "KMDW", "KMIA", "KLAX", "KDEN"]


def main() -> int:
    print(f"[v5b-2yr] data   = {DATA}", flush=True)
    print(f"[v5b-2yr] output = {OUT}", flush=True)
    print(f"[v5b-2yr] MICROCLIMATE_ROOT = {rb.MICROCLIMATE_ROOT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = BacktestConfig(
        stations=STATIONS,
        fold_strategy="walk_forward",
        train_window_days=180,
        output_dir=OUT,
        stage=2,
        offline=True,
        fixture_path=DATA,
    )
    print(f"[v5b-2yr] config = {cfg}", flush=True)

    run_backtest(cfg)
    print("[v5b-2yr] DONE", flush=True)

    pred = OUT / "predictions.parquet"
    print(f"[v5b-2yr] predictions exists: {pred.exists()} size={pred.stat().st_size if pred.exists() else 0}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        print(f"[v5b-2yr] FATAL: {e}", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(rc)
