#!/usr/bin/env bash
# Sequential runner for the 1yr backfill phases A→G.
# Logs each phase to $OUT/_logs/phase_<name>.log with a final
# $OUT/_logs/phase_<name>.exitcode file so the outer watcher can tell
# which phase is live.
set -u   # no -e: we WANT the script to keep going and emit sentinel files

cd "$(dirname "$0")/../.."   # → repo root

# Env already exported by caller
OUT="${OUT:-data/backtest/full_1yr}"
LOGS="$OUT/_logs"
mkdir -p "$LOGS" "$OUT"/{obs,nbm,gefs,era5,kalshi_historical,consolidated}

PY=/home/user/workspace/kb4/.venv/bin/python

# $STATIONS is comma-separated (e.g. "KNYC,KMDW,..."). Most backfill scripts accept the
# CSV directly, but backfill_gribstream_nbm.py and backfill_gribstream_gefs.py use
# argparse nargs="+" and need space-separated positional tokens. STATIONS_SPACE below
# is the CSV split on commas into separate words; it MUST be passed unquoted on those
# two calls so the shell performs word-splitting into individual argv entries.
STATIONS_SPACE="${STATIONS//,/ }"

run_phase() {
    local name="$1"; shift
    local log="$LOGS/phase_${name}.log"
    local exitf="$LOGS/phase_${name}.exitcode"
    echo "[$(date -u +%FT%TZ)] START phase $name" | tee -a "$LOGS/run_phases.log"
    date -u +%FT%TZ > "$LOGS/phase_${name}.start"
    "$@" > "$log" 2>&1
    local rc=$?
    echo "$rc" > "$exitf"
    date -u +%FT%TZ > "$LOGS/phase_${name}.end"
    echo "[$(date -u +%FT%TZ)] END   phase $name rc=$rc" | tee -a "$LOGS/run_phases.log"
    if [ "$rc" -ne 0 ]; then
        echo "[$(date -u +%FT%TZ)] ABORT chain at $name" | tee -a "$LOGS/run_phases.log"
        exit "$rc"
    fi
}

# Phase A — NOAA ISD obs (unsigned S3, HTTPS fallback). Synoptic+IEM kept in-tree but deprecated for this run.
run_phase A "$PY" scripts/backtest/backfill_obs.py \
    --provider isd \
    --isd-station-mapping data/isd_station_mapping.csv \
    --stations "$STATIONS" --start "$START" --end "$END" \
    --output "$OUT/obs.parquet"

# Phase B — GribStream NBM (nargs="+" — $STATIONS_SPACE is intentionally unquoted)
# shellcheck disable=SC2086  # word-splitting is required here
run_phase B "$PY" scripts/backtest/backfill_gribstream_nbm.py \
    --stations $STATIONS_SPACE --start "$START" --end "$END" \
    --output "$OUT/nbm.parquet"

# Phase C — GribStream GEFS (nargs="+" — $STATIONS_SPACE is intentionally unquoted)
# shellcheck disable=SC2086
run_phase C "$PY" scripts/backtest/backfill_gribstream_gefs.py \
    --stations $STATIONS_SPACE --start "$START" --end "$END" \
    --output "$OUT/gefs.parquet"

# Phase D — ERA5 via Open-Meteo Pro archive (merged #57). --output is a DIRECTORY.
run_phase D "$PY" scripts/backtest/backfill_era5.py \
    --provider open-meteo-archive \
    --stations "$STATIONS" --start "$START" --end "$END" \
    --output "$OUT/era5"

# Phase E — Kalshi historical
run_phase E "$PY" scripts/backtest/backfill_kalshi_historical.py \
    --stations "$STATIONS" --start "$START" --end "$END" \
    --out "$OUT/kalshi_historical/"

# Phase F — Assembly
run_phase F "$PY" scripts/backtest/assemble_backtest_dataset.py \
    --stations "$STATIONS" --start "$START" --end "$END" \
    --output-dir "$OUT/consolidated/" --skip-live-if-cached

# Phase G — Baseline reseed (captured in a separate log, not auto-committed)
run_phase G "$PY" scripts/backtest/run_backtest.py \
    --stage 1 \
    --data "$OUT/consolidated/consolidated_clean.parquet" \
    --save-baseline scripts/backtest/baseline_refs/v1_stage1.json

echo "[$(date -u +%FT%TZ)] ALL PHASES COMPLETE" | tee -a "$LOGS/run_phases.log"
