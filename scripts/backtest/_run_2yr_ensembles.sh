#!/usr/bin/env bash
# Driver: 2-year Open-Meteo historical-forecast ensemble backfill.
#
# Phase 1 ensemble features for training. Uses the Pro
# historical-forecast endpoint (supports multi-year windows) with three
# models so that ensemble_std is well-defined.
#
# Window:    2024-04-20 .. 2026-04-20 (inclusive)
# Stations:  15 KB4 core ICAOs
# Models:    gfs_seamless, ecmwf_ifs025, icon_seamless
# Output:    data/backtest/full_2yr/ensembles/ensembles.parquet
# Log:       data/backtest/full_2yr/logs/ensembles.log
#
# Idempotent: per-(station, window) checkpoints inside the script.

set -euo pipefail

if [[ -f .env.local ]]; then
    set -o allexport
    # shellcheck disable=SC1091
    source .env.local
    set +o allexport
fi

STATIONS="KNYC,KMDW,KHOU,KPHX,KDFW,KDEN,KATL,KLAX,KSFO,KMIA,KBOS,KSEA,KDCA,KMSP,KLAS"
START="2024-04-20"
END="2026-04-20"
MODELS="gfs_seamless,ecmwf_ifs025,icon_seamless"
OUTPUT="data/backtest/full_2yr/ensembles/ensembles.parquet"
LOG="data/backtest/full_2yr/logs/ensembles.log"

mkdir -p "$(dirname "$OUTPUT")" "$(dirname "$LOG")"

PYTHON="${PYTHON:-.venv/bin/python}"

echo "[_run_2yr_ensembles] stations=$STATIONS window=$START..$END models=$MODELS -> $OUTPUT" | tee -a "$LOG"

"$PYTHON" scripts/backtest/backfill_ensembles.py \
    --provider historical-forecast \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --models "$MODELS" \
    --output "$OUTPUT" \
    2>&1 | tee -a "$LOG"
