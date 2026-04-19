# KB4 Backtest Framework

> **Running a full 1-year backfill?** See
> [`run_full_backfill.md`](./run_full_backfill.md) for the end-to-end,
> copy-pasteable runbook covering obs → NBM → GEFS → ERA5 → Kalshi →
> assembly, with expected wall-clock per phase. The GribStream-based
> NBM/GEFS path (PR #44) means a full 1yr run for 15 stations now fits
> in a single foreground session.

A walk-forward / cross-validation harness for evaluating KB4 calibration
stages on held-out historical data.

## Data Sources

| Source | URL | Notes |
|--------|-----|-------|
| IEM ASOS archive | https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py | Hourly ASOS observations; 1-minute data available for some stations |
| Open-Meteo Historical Forecast API | https://historical-forecast-api.open-meteo.com/v1/forecast | Hindcast archive of NWP model output; requires `OPEN_METEO_API_KEY` |
| NBM (GribStream) | https://gribstream.com/ | **Default** NBM backfill; single HTTPS POST, ~100× faster than raw grib2 (see `backfill_gribstream_nbm.py`, PR #44) |
| NBM (raw grib2, fallback) | `s3://noaa-nbm-grib2-pds` | **Deprecated** but retained (see `backfill_nbm.py`, issue #45); used only for GribStream outages, air-gapped runs, provenance |
| Kalshi orderbook snapshots | S3 prefix `kalshi_orderbooks/` | Internal; requires AWS credentials |

### NBM source (GribStream vs. raw grib2)

NBM forecasts can be pulled two ways:

1. **GribStream (default, preferred)** — `scripts/backtest/backfill_gribstream_nbm.py`.
   One HTTPS POST against the GribStream service returns station-extracted
   temperatures as CSV/parquet. Live-benchmarked at 1 yr × 15 stations × 2 m TMP
   in ~96 s / ~6.9 MB.
2. **Raw grib2 (deprecated, fallback)** — `scripts/backtest/backfill_nbm.py`.
   Iterates over per-cycle / per-lead CONUS core grib2 files in the public
   `noaa-nbm-grib2-pds` S3 bucket (~180 MB per lead-hour). Emits a
   `DeprecationWarning` on import. Retained as a safety net for GribStream
   outages, air-gapped environments, and provenance audits.

The orchestrator (`assemble_backtest_dataset.py`) selects the source via
`--nbm-source {gribstream,raw-grib2}` (default `gribstream`). Full
operator runbook: see issue #32.

### AIFS / AI-GFS Archive Gap

The Open-Meteo historical-forecast archive **does not include AI-GFS or
AIFS members** for dates prior to late 2023.  Backtest ensemble statistics
for earlier dates are derived from the non-AI model ensemble only.  This
is noted in the code with `# AIFS_GAP` comments.

## Usage

### Stage 1 full backtest (2022–2024, walk-forward, all stations)

```bash
cd /path/to/kb4

# 1. Backfill ASOS observations
python scripts/backtest/backfill_obs.py \
    --stations KNYC,KMDW,KMIA,KLAX,KDEN \
    --start 2022-01-01 --end 2024-12-31 \
    --output data/backtest/obs.parquet

# 2. Backfill ensemble hindcasts
python scripts/backtest/backfill_ensembles.py \
    --stations KNYC,KMDW,KMIA,KLAX,KDEN \
    --start 2022-01-01 --end 2024-12-31 \
    --output data/backtest/ensembles.parquet

# 3. Run Stage 1 backtest
python scripts/backtest/run_backtest.py \
    --stage 1 \
    --fold-strategy walk_forward \
    --start 2022-01-01 --end 2024-12-31 \
    --output-dir data/backtest/results/stage1

# 4. Compute metrics and report
python scripts/backtest/compute_metrics.py \
    --input-dir data/backtest/results/stage1 \
    --output-dir data/backtest/reports/stage1
```

### Offline mode (fixtures only, no network)

```bash
python scripts/backtest/backfill_obs.py \
    --offline \
    --fixture tests/backtest/fixtures/tiny_backtest.parquet \
    --output /tmp/obs.parquet
```

### CI nightly regression check

```bash
python scripts/backtest/ci_check.py \
    --results-dir data/backtest/results/stage1 \
    --frozen-baseline scripts/backtest/baselines/frozen_2023_2024.json
```
Exits non-zero if mean CRPS regresses by more than 1% vs the frozen baseline.

### v1 exit-gate baseline + `compare_to_baseline.py`

The `.github/workflows/nightly.yml` workflow runs `run_backtest.py` +
`compute_metrics.py` on the committed tiny fixture every morning and
compares the resulting `metrics.json` to the v1 baseline stored in
`scripts/backtest/baseline_refs/` (note: **`baseline_refs/`**, not
`baselines/` — `baselines.py` already owns the latter name).

```bash
python scripts/backtest/compare_to_baseline.py \
    --metrics /tmp/backtest_nightly/report/metrics.json \
    --baseline scripts/backtest/baseline_refs/v1_stage1.json \
    --tolerance-crps 0.05 \
    --tolerance-brier 0.02
```

Exits `1` with a per-metric diff on stderr if any tracked value drifts
beyond tolerance. Pass `--update` (manual only, never in CI) to rewrite
the baseline JSON with the current run. See
`scripts/backtest/baseline_refs/v1_stage1_README.md` for the baseline's
provenance and tolerance rationale.

## Output files

| File | Content |
|------|---------|
| `results/{stage}/predictions.parquet` | date, station, target, mu_cal, sigma_cal, obs, crps |
| `reports/{stage}/metrics.json` | CRPS, CRPSS, Brier scores, PIT chi-squared |
| `reports/{stage}/report.html` | Full HTML report with embedded charts |

## Architecture notes

- All network calls support `--offline` / `--fixture` flags so the test
  suite runs without internet.
- IEM requests are rate-limited to 1 request/second per station.
- Results are written as Parquet (columnar) for efficient downstream slicing.
- P&L simulation uses Kelly fractions with configurable slippage haircut
  (default 20%) and does not require live Kalshi connectivity.
