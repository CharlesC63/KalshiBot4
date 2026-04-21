#!/usr/bin/env bash
# Driver: 2-year Open-Meteo microclimate covariate backfill.
#
# Per-station microclimate features (land-use / elevation / soil
# adjacency) used as Stage 4 covariates.
#
# Window:    2024-04-20 .. 2026-04-20 (inclusive)
# Stations:  15 KB4 core ICAOs
# Output:    data/backtest/full_2yr/microclimate/ (partitioned per existing convention)
# Log:       data/backtest/full_2yr/logs/microclimate.log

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
OUTPUT_ROOT="data/backtest/full_2yr/microclimate"
LOG="data/backtest/full_2yr/logs/microclimate.log"

mkdir -p "$OUTPUT_ROOT" "$(dirname "$LOG")"

PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONPATH="${PYTHONPATH:-}${PYTHONPATH:+:}."

echo "[_run_2yr_microclimate] stations=$STATIONS window=$START..$END -> $OUTPUT_ROOT" | tee -a "$LOG"

"$PYTHON" scripts/backtest/backfill_microclimate.py \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output-root "$OUTPUT_ROOT" \
    2>&1 | tee -a "$LOG"
