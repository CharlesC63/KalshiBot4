# `assemble_backtest_dataset.py` — Phase 1 data-assembly orchestrator

`scripts/backtest/assemble_backtest_dataset.py` runs each Phase 1 backfill
(ERA5, NBM, HF-ASOS, Open-Meteo ensembles, IEM observations, GOES-16 marine,
Kalshi historical markets) as an isolated subprocess, merges the daily
ensemble + observation outputs into a single consolidated parquet that
`run_backtest.py` can consume, and writes an `assembly_report.json`
describing what was assembled, how long each source took, and any gaps.

The orchestrator is **invocation-only** — it never imports backfill
internals and never mutates their output schemas. If a backfill changes
its CLI surface, only the corresponding `SourceSpec` in the orchestrator
needs updating.

## Output layout

```
<output-dir>/
├── ensembles/ensembles.parquet            # [station, date, target, ensemble_mean, ensemble_std]
├── obs/obs.parquet                        # [station, date, target, obs]
├── hf_asos/station=.../date=.../data.parquet
├── era5/station=.../year=.../month=.../data.parquet
├── nbm/station=.../issue_date=.../cycle=.../data.parquet
├── goes/station=KLAX/year=.../month=.../data.parquet      # KLAX-only
├── kalshi_historical/station=.../YYYY-MM/data.parquet
├── logs/<source>.log                      # subprocess stdout+stderr per source
├── consolidated.parquet                   # ensembles ⋈ obs on (station, date, target)
└── assembly_report.json                   # per-source status + wall-clock + gaps
```

The consolidated parquet is what `run_backtest.py --fixture` reads. Its
schema is the minimal set `run_backtest.py` needs:

```
station | target | date | ensemble_mean | ensemble_std | obs
```

Missing rows (e.g., no obs for a station-day) are preserved as NaN and
logged into `assembly_report.json["consolidated"]["gaps"]` rather than
failing the run.

## 60-day validation run (KNYC, KLAX, KDEN)

This is the exact sequence the PR `VALIDATION_RESULTS.md` was produced with.

```bash
# 1. Load credentials (never echoed to logs).
set -a && source .env.local && set +a

# 2. Full assembly: ~60 min budget wall-clock total, 20 min cap per source.
python scripts/backtest/assemble_backtest_dataset.py \
    --stations KNYC,KLAX,KDEN \
    --start 2024-07-01 --end 2024-08-29 \
    --output-dir data/backtest/validation_60d \
    --per-source-timeout-s 1200

# 3. Backtest on the consolidated parquet (Stage 1, walk-forward folds).
python scripts/backtest/run_backtest.py \
    --stage 1 \
    --fold-strategy walk_forward \
    --station KNYC,KLAX,KDEN \
    --start 2024-07-01 --end 2024-08-29 \
    --offline \
    --fixture data/backtest/validation_60d/consolidated.parquet \
    --output-dir data/backtest/validation_60d/results

# 4. Metrics + HTML report.
python scripts/backtest/compute_metrics.py \
    --input-dir data/backtest/validation_60d/results \
    --output-dir data/backtest/validation_60d/report
```

## Useful flags

| Flag | Default | Purpose |
|---|---|---|
| `--stations KNYC,KLAX,KDEN` | (required) | Comma-separated ICAO codes |
| `--start 2024-07-01` | (required) | Inclusive start date |
| `--end 2024-08-29` | (required) | Inclusive end date |
| `--output-dir PATH` | (required) | Root of the assembled dataset |
| `--skip-live-if-cached` | on | Skip any source whose sentinel output already exists |
| `--only ensembles,obs` | *all* | Run only the named sources (comma-separated) |
| `--dry-run` | off | Print the plan and exit without running subprocesses |
| `--per-source-timeout-s` | 1200 | Per-source wall-clock cap (hard kill); 20 min per brief |

`--skip-live-if-cached` is ON by default — re-running the orchestrator is
cheap and idempotent. Delete a subdirectory under `--output-dir` to force
its source to re-run.

## Credentials

Credentials are loaded from `.env.local` via `python-dotenv`. Never logged,
never committed. Required env vars per source:

| Source | Required env |
|---|---|
| `ensembles` | `OPEN_METEO_API_KEY` |
| `obs` | *(none — IEM is open)* |
| `hf_asos` | `SYNOPTIC_TOKEN` |
| `era5` | `~/.cdsapirc` (or `CDS_API_KEY`) |
| `nbm` | *(none — GribStream is open; raw-grib2 fallback uses unsigned S3)* |
| `goes` | *(unsigned S3)* |
| `kalshi_historical` | `KALSHI_API_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH` |

If a required env var is missing, the source is marked
`skipped:no-credentials` in `assembly_report.json` — the rest of the run
continues unaffected.

## Report schema

`assembly_report.json` follows the shape spec'd in
`EXIT_GATE_DATA_BRIEF.md`:

```json
{
  "run_utc": "2026-04-19T...",
  "window": {"start": "2024-07-01", "end": "2024-08-29"},
  "stations": ["KNYC", "KLAX", "KDEN"],
  "sources": {
    "ensembles":  {"status": "ok",      "rows": 360, "wall_s": 12.4, "log": "logs/ensembles.log"},
    "obs":        {"status": "ok",      "rows": 360, "wall_s": 18.1, "log": "logs/obs.log"},
    "hf_asos":    {"status": "...", ...},
    "era5":       {"status": "...", ...},
    "nbm":        {"status": "...", ...},
    "goes":       {"status": "...", ...},
    "kalshi_historical": {"status": "...", ...}
  },
  "consolidated": {"rows": 360, "path": "consolidated.parquet", "gaps": [...]},
  "backtest_run": {}
}
```

Per-source `status` is one of `ok`, `partial`, `error`, `timeout`,
`cached`, `skipped`, or `skipped:no-credentials`. `cached` means the
output was already present and the subprocess was not re-run.

## Offline unit tests

`tests/backtest/test_assemble_backtest_dataset.py` exercises the plan
builder, the only/skip-cached filters, the consolidator schema, gap
reporting, and the `assembly_report.json` shape — all with zero
subprocesses, zero network, zero credential reads.

```bash
python -m pytest tests/backtest/test_assemble_backtest_dataset.py -q
```
