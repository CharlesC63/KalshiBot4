"""Stage 4 EMOS-GB backtest (PROVISIONAL_v0.6).

- stage=4, walk-forward, tw=90
- Overlap-5 stations only (KNYC/KMDW/KMIA/KLAX/KDEN)
- When LightGBM is not installed (current env default), every fold will
  fall back to microclimate EMOS inside ``fit_gbm`` — log the fallback
  via the existing EMOS_STAGE_FALLBACK_TOTAL Prometheus counter and
  compare CRPS head-to-head against the v5 Stage 2 champion.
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
OUT = ROOT / "data" / "backtest" / "results" / "stage4_full_1yr_v6_overlap5"

# Overlap-5 only, same rationale as v5: the other 10 stations have no
# feature module, so Stage 4 would collapse to seasonal-only with no
# differential signal vs. the v0.3 champion.
STATIONS = ["KNYC", "KMDW", "KMIA", "KLAX", "KDEN"]


def main() -> int:
    print(f"[v6] data   = {DATA}", flush=True)
    print(f"[v6] output = {OUT}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    cfg = BacktestConfig(
        stations=STATIONS,
        fold_strategy="walk_forward",
        train_window_days=90,
        output_dir=OUT,
        stage=4,
        offline=True,
        fixture_path=DATA,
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
