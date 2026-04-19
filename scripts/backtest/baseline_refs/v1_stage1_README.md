# v1 Stage 1 baseline

## ⚠️ Status: PROVISIONAL_v0

These numbers were seeded from a 90-day fixture (`tests/backtest/fixtures/tiny_backtest.parquet`), which is below the ≥30-date-per-fold minimum for Stage 1 EMOS. The fitter falls back to identity params on this fixture, so the metrics are **structurally placeholder values, not a real Stage 1 reference**.

Reseed from the real 2yr backfill (tracked in [#32](https://github.com/CharlesC63/KalshiBot4/issues/32)) once that lands — and after [#29](https://github.com/CharlesC63/KalshiBot4/issues/29) (restore SYNOPTIC_TOKEN), [#30](https://github.com/CharlesC63/KalshiBot4/issues/30) (fix `backfill_ensembles.py` Open-Meteo model id), [#31](https://github.com/CharlesC63/KalshiBot4/issues/31) (IEM rate-limit / Synoptic fallback) are resolved.

**Do not rely on these numbers for regression decisions until reseeded.**

---

`v1_stage1.json` is the regression baseline used by the nightly CI
workflow (`.github/workflows/nightly.yml`) and by `compare_to_baseline.py`.

> **Directory name.** The folder is `scripts/backtest/baseline_refs/`
> (not `baselines/`) to avoid colliding with the existing
> `scripts/backtest/baselines.py` module. Keep this naming.

## What this baseline represents

Stage 1 seasonal EMOS performance on the committed tiny fixture
(`tests/backtest/fixtures/tiny_backtest.parquet`) for the KNYC max/min
targets, using the `walk_forward` fold strategy with a 30-day training
window. The fixture covers 2023-06-01 → 2023-08-29 (90 days × 2 targets
= 180 rows for KNYC; only 120 of those land in test folds and so
contribute to metrics).

Tracked metrics:

| Scope | Metric | Tolerance | Rationale |
|---|---|---|---|
| `overall.crps` | fractional | **+5 %** | CRPS moves smoothly with calibration quality; a 5 % bump is a clear signal without being flaky under fixture randomness. |
| `overall.brier` | absolute | **+0.02** | Brier is bounded [0, 1]; 0.02 is ~2 percentage points of squared-probability error, well above numerical noise but well below any real regression. |
| `by_station_target.<key>.crps` | fractional | **+5 %** | Same logic as overall CRPS, applied per (station, target) when the baseline lists it. |

`overall.brier` is stored as the mean of `brier_scores` across all
configured strike thresholds. `compare_to_baseline.py` falls back to the
same calculation when a fresh `metrics.json` reports `brier_scores`
instead of a single scalar.

## How the numbers were generated

```bash
# From repo root:
PYTHONPATH=. python scripts/backtest/run_backtest.py \
    --stage 1 --fold-strategy walk_forward \
    --station KNYC --start 2023-06-01 --end 2023-08-29 \
    --offline --fixture tests/backtest/fixtures/tiny_backtest.parquet \
    --output-dir /tmp/backtest_nightly_seed

PYTHONPATH=. python scripts/backtest/compute_metrics.py \
    --input-dir /tmp/backtest_nightly_seed \
    --output-dir /tmp/backtest_nightly_seed/report
```

The resulting `/tmp/backtest_nightly_seed/report/metrics.json` was then
condensed into the baseline JSON (keeping `overall`, per-station CRPS,
and a scalar Brier).

## Provisional!

**These numbers are PROVISIONAL.** They come from a 90-day, single-
station fixture and were seeded purely to exercise the nightly
pipeline. In Stage-1 mode the runner reports *"Insufficient training
samples"* for every fold and falls back to identity EMOS params, so the
CRPS/Brier here reflect the raw ensemble rather than a real calibrated
forecast. They will be replaced by real numbers in a follow-up PR once
the full 2-year backfill lands (see the sibling "data assembly exit
gate" PR).

Until then the tolerances above may feel loose; that is intentional —
we want the nightly to fail on true regressions, not on the noise of a
tiny fixture.

## How to refresh the baseline

Run the pipeline, inspect the new numbers, then:

```bash
PYTHONPATH=. python scripts/backtest/compare_to_baseline.py \
    --metrics /tmp/backtest_nightly_seed/report/metrics.json \
    --baseline scripts/backtest/baseline_refs/v1_stage1.json \
    --update
```

`--update` overwrites the JSON with a git-friendly layout
(`indent=2`, sorted keys, trailing newline). The `baseline_id`,
`created_utc`, `source`, `stage`, `station_filter`, `date_range`,
`fold_strategy`, and `tolerances` fields are preserved — only the
`overall` and `by_station_target` metric blocks are rewritten. Review
the diff, then commit.

**Never pass `--update` in CI.**
