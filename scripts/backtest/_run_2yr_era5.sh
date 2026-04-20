#!/usr/bin/env bash
# Driver: 2-year ERA5 reanalysis backfill via Open-Meteo archive.
#
# Phase 1 reanalysis covariates (plus obs fallback). The Open-Meteo
# archive endpoint is ~100x faster than raw CDS and skips the CDS queue;
# it falls back to CDS transparently if OPEN_METEO_API_KEY is unset.
#
# Window:    2024-04-20 .. 2026-04-20 (inclusive)
# Stations:  15 KB4 core ICAOs
# Output:    data/backtest/full_2yr/era5/ (partitioned by station)
# Log:       data/backtest/full_2yr/logs/era5.log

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
OUTPUT="data/backtest/full_2yr/era5/"
LOG="data/backtest/full_2yr/logs/era5.log"
PROVIDER="${ERA5_PROVIDER:-open-meteo-archive}"

mkdir -p "$OUTPUT" "$(dirname "$LOG")"

PYTHON="${PYTHON:-.venv/bin/python}"

echo "[_run_2yr_era5] stations=$STATIONS window=$START..$END provider=$PROVIDER -> $OUTPUT" | tee -a "$LOG"

"$PYTHON" scripts/backtest/backfill_era5.py \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output "$OUTPUT" \
    --provider "$PROVIDER" \
    2>&1 | tee -a "$LOG"
