# Phase 1 Exit Gate — 60-day data-assembly validation

End-to-end live run of `scripts/backtest/assemble_backtest_dataset.py`
followed by `run_backtest.py` + `compute_metrics.py`.

## Run parameters

| Field | Value |
|---|---|
| Stations | `KNYC`, `KLAX`, `KDEN` |
| Window | `2024-07-01` → `2024-08-29` (60 days) |
| Output root | `data/backtest/validation_60d/` |
| Per-source wall-clock cap | 1200 s (20 min) |
| Total assembly wall-clock | ~44 min (2 sources capped at 20 min each) |
| Backtest + metrics wall-clock | ~10 s |

## Per-source status (from `assembly_report.json`)

| Source | Status | Rows | Wall-clock | Notes |
|---|---|---:|---:|---|
| `ensembles`          | **partial**                   | 0     | 2.9 s    | Open-Meteo returned HTTP 400 for all 3 stations — `"models=ensemble_mean"` is not a valid model id on `historical-forecast-api`. Pre-existing bug in `backfill_ensembles.py`; out of scope to patch. |
| `obs`                | **ok**                        | 118   | 4.5 s    | KNYC succeeded; KLAX/KDEN hit IEM HTTP 429 immediately. IP remained rate-limited for the rest of the run (retries confirmed). |
| `hf_asos`            | **skipped:no-credentials**    | 0     | 0.0 s    | `SYNOPTIC_TOKEN` not present in `.env.local`. |
| `era5`               | **timeout**                   | 120   | 1200.0 s | CDS queue times ~8-9 min per station-year; KNYC + KLAX completed, KDEN queued but killed at the 20-min cap. |
| `nbm`                | **timeout**                   | 2880  | 1200.0 s | All 3 stations × first 10 days of the window completed; remaining 50 days killed at the 20-min cap. Many f064–f071 GRIB2 objects return 404 (pre-existing upstream gaps). |
| `goes`               | **ok**                        | 60    | 59.4 s   | KLAX-only by design; full 60-day coverage. |
| `kalshi_historical`  | **ok** *(after re-run)*       | 0     | 0.5 s    | Needed `secrets/kalshi_private_key.pem` to be present in the worktree (copied in). The script ran to completion but 0 settled markets matched the 60-day summer window for `KXHIGH{NY,LAX,DEN}` series. |

## Consolidation

| Field | Value |
|---|---|
| Total rows (outer-join) | 266 |
| Clean rows (all 3 of `ensemble_mean`, `ensemble_std`, `obs` non-NaN) | 52 |
| Unique overlap dates per `(station, target)` | 13 for `KNYC/*` and `KLAX/*`; 0 for `KDEN/*` |

Consolidator fallbacks that fired (all logged in
`assembly_report.json["consolidated"]["gaps"]`):

- Empty `ensembles.parquet` → derived `(ensemble_mean, ensemble_std)` from
  NBM forecasts (78 rows across 10 issue-days × 2 targets × 3 stations).
- `obs.parquet` covers only KNYC → ERA5 `t_high_f`/`t_low_f` promoted as
  obs truth for KNYC and KLAX (240 rows; KDEN has no ERA5 rows).

## Backtest metrics (headline)

The full pipeline ran end-to-end:

- `run_backtest.py --stage 1 --fold-strategy walk_forward` produced
  `data/backtest/validation_60d/results/predictions.parquet` (120 rows).
- `compute_metrics.py` produced
  `data/backtest/validation_60d/report/metrics.json` and a valid
  `report.html`.

**Headline CRPS: NaN** (insufficient overlap between ensemble and obs
columns for any fold). Breakdown:

| Metric | Overall |
|---|---|
| CRPS | NaN (n=0 valid predictions) |
| Bias | NaN |
| MAE | NaN |
| Sharpness | NaN |
| Brier @ 32°F / 70°F / 80°F / 90°F | NaN / NaN / NaN / NaN |

Root cause: `folds.walk_forward` requires > 30 unique training dates per
`(station, target)`, but the clean overlap is 13 dates. Every fold fit
returns identity params; every predicted `(mu, sigma)` for `ensemble_mean
= NaN` rows is NaN, which cascades through CRPS. `run_backtest.py` is
working as designed — the consolidated input simply doesn't have enough
overlapping rows for Stage 1 to fit.

## Top 3 issues / follow-ups

1. **`backfill_ensembles.py` is using an invalid Open-Meteo `models`
   parameter.** All 3 stations 400'd in 2.9 s of wall-clock. This is the
   #1 blocker for a non-NaN headline CRPS — once fixed, the consolidated
   parquet will populate `ensemble_mean`/`std` for the full 60-day window
   instead of only the 10 NBM-derived days. *Not patched here by scope
   lock; tracked for a follow-up PR.*
2. **IEM ASOS rate-limiting is aggressive.** A single `backfill_obs.py`
   run for 3 stations triggered a ≥30-min IP block. A
   per-station-with-sleep wrapper (or a paid archive mirror) would make
   this resilient. *Consolidator ERA5 fallback is already in place.*
3. **ERA5 CDS queue is slow enough to consume 20-min cap after 2
   stations.** Per-source cap needs to be either (a) raised to 30 min
   for ERA5 specifically, or (b) ERA5 needs to be pre-cached in CI. The
   orchestrator correctly surfaces this as `timeout` rather than
   failing the whole run.

## Artefacts

The bulky raw per-source partitions (`nbm/`, `era5/`, etc., ~407 MB
total, dominated by NBM GRIB-derived hourly rows) are excluded from
version control via `.gitignore`. The small summary artefacts are
committed:

```
data/backtest/validation_60d/
├── consolidated.parquet          # 266 rows × 6 cols — the run_backtest input
├── assembly_report.json          # per-source status + gaps + backtest summary
├── results/predictions.parquet   # 120 rows from run_backtest.py
└── report/
    ├── metrics.json              # compute_metrics.py output
    └── report.html               # jinja2-rendered HTML report (empty metrics)
```

To regenerate the full dataset locally:

```bash
python scripts/backtest/assemble_backtest_dataset.py \
    --stations KNYC,KLAX,KDEN \
    --start 2024-07-01 --end 2024-08-29 \
    --output-dir data/backtest/validation_60d
```

Re-running is idempotent — `--skip-live-if-cached` (on by default) will
re-use any per-source outputs already on disk. Delete a subdirectory to
force that source to re-run.

## Quality gates

- `ruff check scripts/backtest/assemble_backtest_dataset.py tests/backtest/test_assemble_backtest_dataset.py` — **clean**
- `mypy scripts/backtest/assemble_backtest_dataset.py tests/backtest/test_assemble_backtest_dataset.py` — **clean**
- `pytest` full suite — **693 passed, 1 skipped** (baseline 684/1 + 9 new tests in
  `tests/backtest/test_assemble_backtest_dataset.py`)
- No secrets in diff
