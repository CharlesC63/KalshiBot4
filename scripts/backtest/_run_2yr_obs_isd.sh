#!/usr/bin/env bash
# Driver: 2-year NOAA ISD observations backfill for the full_2yr/ tree.
#
# Ground truth for Phase 1 training. ISD has unlimited history via the
# public `noaa-isd-pds` S3 bucket, so the 2-year window is well inside
# its coverage envelope (unlike Synoptic, which capped the 1yr run).
#
# Window:    2024-04-20 .. 2026-04-20 (inclusive, UTC)
# Stations:  15 KB4 core ICAOs (see scripts/backtest/full_2yr/README.md)
# Output:    data/backtest/full_2yr/obs/obs.parquet (single file)
# Log:       data/backtest/full_2yr/logs/obs_isd.log
#
# The ISD backfill is idempotent: it uses per-(station, year) checkpoints
# so re-running the script resumes where it left off.

set -euo pipefail

# Load credentials / API keys if present. Never echo values.
if [[ -f .env.local ]]; then
    set -o allexport
    # shellcheck disable=SC1091
    source .env.local
    set +o allexport
fi

STATIONS="KNYC,KMDW,KHOU,KPHX,KDFW,KDEN,KATL,KLAX,KSFO,KMIA,KBOS,KSEA,KDCA,KMSP,KLAS"
START="2024-04-20"
END="2026-04-20"
OUTPUT="data/backtest/full_2yr/obs/obs.parquet"
LOG="data/backtest/full_2yr/logs/obs_isd.log"

mkdir -p "$(dirname "$OUTPUT")" "$(dirname "$LOG")"

PYTHON="${PYTHON:-.venv/bin/python}"

echo "[_run_2yr_obs_isd] stations=$STATIONS window=$START..$END -> $OUTPUT" | tee -a "$LOG"

"$PYTHON" scripts/backtest/backfill_obs.py \
    --provider isd \
    --stations "$STATIONS" \
    --start "$START" \
    --end "$END" \
    --output "$OUTPUT" \
    2>&1 | tee -a "$LOG"
