# Stage 4 — EMOS v1.5 fit drivers

This directory holds the **Stage 4** drivers that produced the v1.5
artifacts shipped under `models/emos_v1_5/`. The actual fitter
(`scripts/backtest/v1_5/fit_emos_v1_5.py`) is the scaffold from PR #115
and is **not** modified by Stage 4.

## Files

* `build_consolidated_v1_5.py` — preprocessor that reads raw
  member-level GEFSv12 parquet and IEM/ASOS daily CSV from
  `s3://kalshibot4-staging/training_samples/_5yr_ingestion/`, applies
  the canonical daily reduction (per-member daily max/min in local TZ,
  then mean+std across 31 members — same as the v1
  `kb4_audit/gefs_daily_reduce.py` reduction), and writes a
  v1-schema-compatible consolidated parquet:

      /home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet

  columns: `station, target, date, ensemble_mean, ensemble_std, obs`

* `run_fit_v1_5.py` — driver that imports the (unmodified) v1.5 fitter
  scaffold and calls `fit_all(...)` with the in-scope 6-station list
  from `SCOPE_KEEP_MATRIX.json`. Writes artifacts to
  `/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5/`.

## Run

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_DEFAULT_REGION=us-east-1

# 1. Aggregate raw GEFS members → daily (station, target) ensemble stats.
python3 scripts/backtest/v1_5/stage4/build_consolidated_v1_5.py

# 2. Fit Stage-1 Seasonal NGR per (station, target). Writes to
#    /home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5/.
python3 scripts/backtest/v1_5/stage4/run_fit_v1_5.py
```

## Do-not-touch boundary

These drivers do not modify any of the following (per the v1.5 hard
constraints):

* `src/kalshibot4/shared/calibration/emos.py`
* `scripts/backtest/section4_gap_emos_fit.py`
* `src/kalshibot4/shared/alpha/signals/emos_edge.py`
* `src/kalshibot4/shared/risk/conviction.py`
* the v1 artifact path `data/backtest/results/stage1_live_source_d1_refit/params_to_ship/`
* the v1.5 fitter scaffold `scripts/backtest/v1_5/fit_emos_v1_5.py`
