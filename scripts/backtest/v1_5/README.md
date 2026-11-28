# EMOS v1.5 — 5-Year Recalibration Scaffold

**Status:** scaffold built and validated; **NOT YET EXECUTED** against the
5-year data (waiting on GEFSv12 + ERA5 + Kalshi historical S3 ingestion
to complete — ETA ~10h as of this commit).

## Purpose

Root-cause fix for **calibration #1** in the KB4 backtest gap-set:
extend the EMOS Stage-1 (Seasonal NGR) training window from **1 year**
to **5 years** so the seasonal harmonics see multiple full-cycle DOY
coverages. Same functional form as v1; only the data window and the
artifact directory change.

> NOTE: bias_correction patch (calibration #2) is intentionally **skipped**
> per stage-4 plan — the user prefers the 5-year refit to over-fitting a
> calibration adjustment that this refit may render unnecessary.

## What this directory contains

| File | Purpose |
|---|---|
| `V1_FORM_NOTES.md` | Read-only reverse-engineering notes — exact math, optimiser, bounds, σ-floor, ridge penalties, and JSON schema reproduced from v1. |
| `fit_emos_v1_5.py` | The v1.5 fitter (CLI). Functionally identical to v1; new data loader (S3 5yr ingestion) and new output dir (`models/emos_v1_5/`). |
| `validate_v1_5_against_v1.py` | Equivalence harness — runs both v1-reference and v1.5 fits on the SAME 1-year frame and asserts coefficients match within ε=1e-6. |
| `README.md` | This file. |

## How to run

### 1. Validation harness (always available)

Proves byte-for-byte equivalence to v1 on the 1-year v1 input. Executed
as part of every commit; current result: **PASS 30/30** with ε=1e-6.

```
cd /home/user/workspace/kb4
python scripts/backtest/v1_5/validate_v1_5_against_v1.py
# expected: "PASS — 30/30 (station,target) pairs equivalent within ε=1e-06"
```

### 2. Tests

```
pytest tests/scripts/backtest/v1_5/ -v
# 10/10 pass — covers loader, schema, end-to-end smoke, dry-run.
```

### 3. Dry-run against the in-flight S3 ingestion

Validates the loader path; reports row counts per (station, target);
exits without fitting. Safe to run while ingestion is still landing.

```
python scripts/backtest/v1_5/fit_emos_v1_5.py \
    --source-mode s3_5yr_ingestion \
    --start 2020-09-23 --end 2025-12-31 \
    --output-dir models/emos_v1_5/ \
    --dry-run
# writes models/emos_v1_5/dry_run_summary.json + fit.log
```

### 4. Full 5-year fit (run only AFTER ingestion completes)

```
python scripts/backtest/v1_5/fit_emos_v1_5.py \
    --source-mode s3_5yr_ingestion \
    --start 2020-09-23 --end 2025-12-31 \
    --output-dir models/emos_v1_5/
# writes 30× <STATION>_<target>.json + manifest.json + fit.log
```

### 5. Smoke fit on the 1-year local data (sanity)

```
python scripts/backtest/v1_5/fit_emos_v1_5.py \
    --source-mode local_consolidated \
    --local-path data/backtest/full_1yr/consolidated/consolidated.parquet \
    --start 1900-01-01 --end 2999-12-31 \
    --output-dir /tmp/emos_v1_5_smoke
```

## Output paths

* Per-(station, target) JSONs:
  `models/emos_v1_5/<STATION>_<target>.json` — schema-identical to v1.
* Manifest: `models/emos_v1_5/manifest.json`
* Log: `models/emos_v1_5/fit.log`

## DO-NOT-TOUCH boundary

These v1 source files are READ-ONLY for the v1.5 work:

| File | Role |
|---|---|
| [`scripts/backtest/section4_gap_emos_fit.py`](../section4_gap_emos_fit.py) | v1 fitter wrapper. Path lives on the `section4-backtest-gate` branch (kept intact). |
| [`src/kalshibot4/shared/calibration/emos.py`](../../../src/kalshibot4/shared/calibration/emos.py) | v1 runtime predictor. |
| [`src/kalshibot4/shared/alpha/signals/emos_edge.py`](../../../src/kalshibot4/shared/alpha/signals/emos_edge.py) | EMOS-edge alpha signal (live trading path). Path lives on `working-baseline-20260504`. |
| [`src/kalshibot4/shared/risk/conviction.py`](../../../src/kalshibot4/shared/risk/conviction.py) | Conviction / decision logic — `MAX_EDGE_ABS=0.20`, `mid_prob<0.15`, fee logic. |

`git diff main -- scripts/backtest/section4_gap_emos_fit.py
src/kalshibot4/shared/calibration/emos.py
src/kalshibot4/shared/alpha/signals/emos_edge.py
src/kalshibot4/shared/risk/conviction.py` is **empty** on `emos-v1.5`.

## Stage status

| Stage | Status |
|---|---|
| Branch `emos-v1.5` created off `main` | ✅ |
| `V1_FORM_NOTES.md` (read-only docs) | ✅ |
| `fit_emos_v1_5.py` (CLI + S3 + local loaders) | ✅ |
| `validate_v1_5_against_v1.py` (PASS 30/30) | ✅ |
| Tests (10/10 PASS) | ✅ |
| Draft PR opened | ✅ |
| 5-year ingestion complete | ⏳ in flight (~10h ETA) |
| 5-year fit executed | ⏳ blocked on ingestion |
| Runtime swap to v1.5 artifacts | ⏳ deferred — separate stage |

The only difference between v1 and v1.5 once we run the 5-year fit will
be the input window. Math, optimiser, bounds, σ-floor, output schema —
all identical (proven by the validation harness).
