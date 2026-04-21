"""v0.3 Stage 1 seasonal EMOS @ tw=90 on 2yr data — overlap-5 stations only (apples-to-apples vs v5b/v6/v7)."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.backtest.config import BacktestConfig  # noqa: E402
from scripts.backtest.run_backtest import run_backtest  # noqa: E402

DATA = ROOT / "data" / "backtest" / "full_2yr" / "consolidated" / "consolidated_clean.parquet"
OUT = ROOT / "data" / "backtest" / "results" / "stage1_full_2yr_v3_tw90_o5"

STATIONS = ["KDEN", "KLAX", "KMDW", "KMIA", "KNYC"]


def main() -> int:
    print(f"[v3-2yr-o5] data   = {DATA}", flush=True)
    print(f"[v3-2yr-o5] output = {OUT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = BacktestConfig(
        stations=STATIONS,
        fold_strategy="walk_forward",
        train_window_days=90,
        output_dir=OUT,
        stage=1,
        offline=True,
        fixture_path=DATA,
    )
    print(f"[v3-2yr-o5] config = {cfg}", flush=True)

    run_backtest(cfg)
    print("[v3-2yr-o5] DONE", flush=True)

    pred = OUT / "predictions.parquet"
    print(f"[v3-2yr-o5] predictions exists: {pred.exists()} size={pred.stat().st_size if pred.exists() else 0}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:
        print(f"[v3-2yr-o5] FATAL: {e}", flush=True)
        traceback.print_exc()
        rc = 1
    sys.exit(rc)
