"""Driver: run the v1.5 EMOS fitter on the 5-year consolidated parquet.

Imports the v1.5 fitter scaffold (scripts/backtest/v1_5/fit_emos_v1_5.py)
without modifying it. Overrides the station list to the 6 in-scope
KB4-v1.5 stations and writes artifacts under:

    /home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5/

DOES NOT modify v1 emos.py, v1 section4_gap_emos_fit.py, or any
do-not-touch path. DOES NOT touch the v1 artifact directory at
data/backtest/results/stage1_live_source_d1_refit/params_to_ship/.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import date
from pathlib import Path

# Ensure the kb4 repo and the v1.5 scripts dir are on sys.path.
REPO = Path("/home/user/workspace/kb4")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "backtest" / "v1_5"))

# Import the v1.5 scaffold (NOT modified).
from fit_emos_v1_5 import (  # noqa: E402
    DataSource,
    TARGETS,
    fit_all,
    load_local_consolidated,
    write_artifacts,
    _make_logger,
)

# Stations in v1.5 scope (per SCOPE_KEEP_MATRIX.json).
V1_5_STATIONS: tuple[str, ...] = ("KNYC", "KMDW", "KMIA", "KDEN", "KLAX", "KPHL")

CONSOLIDATED = Path("/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet")
OUTPUT_DIR = Path("/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5")
TRAIN_START = "2020-09-23"
TRAIN_END = "2025-12-31"


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log = _make_logger(OUTPUT_DIR / "fit.log")
    log.info("v1.5 driver start: stations=%s window=%s..%s", V1_5_STATIONS, TRAIN_START, TRAIN_END)

    df = load_local_consolidated(CONSOLIDATED, start=TRAIN_START, end=TRAIN_END)
    log.info("loaded consolidated: rows=%d date_min=%s date_max=%s",
             len(df), str(df["date"].min().date()), str(df["date"].max().date()))

    for s in V1_5_STATIONS:
        for t in TARGETS:
            n = int(((df["station"] == s) & (df["target"] == t)).sum())
            log.info("group %s/%s n=%d", s, t, n)

    fitted_date = date.today().isoformat()
    fits = fit_all(df, fitted_date=fitted_date, stations=V1_5_STATIONS, targets=TARGETS, logger=log)
    log.info("fit_all complete: %d artifacts", len(fits))

    if not fits:
        log.error("no fits produced; refusing to write artifacts")
        return 4

    source = DataSource(mode="local_consolidated", path=str(CONSOLIDATED))
    write_artifacts(
        fits, OUTPUT_DIR,
        train_start=TRAIN_START, train_end=TRAIN_END,
        source=source, logger=log,
    )

    # Also write a simple per-(station,target) summary for the report.
    summary = {}
    for (st, tg), payload in sorted(fits.items()):
        summary[f"{st}/{tg}"] = {
            "training_n": payload.get("training_n"),
            "crps_score": payload.get("crps_score"),
            "coefficients": payload.get("coefficients"),
        }
    (OUTPUT_DIR / "summary_for_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    log.info("wrote summary_for_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
