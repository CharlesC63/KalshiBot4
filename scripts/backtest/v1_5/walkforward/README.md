# EMOS v1.5 walk-forward harness (Stage 5)

Forecast-skill walk-forward harness for the KB4 EMOS v1 vs v1.5
recalibration. **Read-only with respect to the v1 source files** — see the
"Do-not-touch boundary" section below.

## Purpose

Stage 4 (`scripts/backtest/v1_5/fit_emos_v1_5.py`) produced a v1.5 fitter
that is byte-equivalent to v1 on the original 1-year input. Stage 5
asks: *does the v1.5 model, fit on 5 years of GEFSv12 data, generalise
better than v1 across genuinely different summer-temperature regimes?*

This harness answers that question by:

1. fitting v1.5 on each fold's training window (or reusing pre-built
   artifacts via `--skip-fit`),
2. predicting the held-out test window using the SHARED runtime
   predictor (`kalshibot4.shared.calibration.v2.seasonal.predict_seasonal`)
   for both v1 and v1.5 coefficients,
3. computing CRPS, Brier-by-decile, prediction-interval coverage, and
   the 0.0-0.1 decile diagnostic per fold,
4. emitting a per-fold metrics JSON, an aggregate `summary.csv`, and a
   `COMPARISON.md` / `COMPARISON.json` with a Stage-7 verdict.

**No swap. No merge.** The harness is gated by the Stage 7 program; this
PR ships the *measurement code* only.

## Prerequisites

* **Stage 4** must have run on the 5-year ingestion (or be invoked here).
  Either:
  * point `--v1-5-models-root` at an existing artifact directory and pass
    `--skip-fit`, or
  * let the runner shell out to `python -m scripts.backtest.v1_5.fit_emos_v1_5`
    per fold (default).
* **v1 artifacts**: by default the runner reads the existing v1
  `EMOSParamsV2` JSONs at `data/emos_params_v2/`. Override with
  `--v1-models-root`. v1 source is *never* modified.
* **Test data**: either `--local-data-root <dir>` containing
  `consolidated.parquet` (schema:
  `station, target, date, ensemble_mean, ensemble_std, obs`) or, omit
  it and the runner falls back to the S3 5-year ingestion path used by
  the Stage 4 fitter (boto3 / AWS creds required).

## Files

```
scripts/backtest/v1_5/walkforward/
├── folds.yaml              # 5 mandatory folds + 1 optional
├── run_walkforward.py      # fit + predict + metrics per fold
├── compare_v1_v15.py       # summary.csv → COMPARISON.{md,json}
└── README.md               # this file

tests/scripts/backtest/v1_5/walkforward/
└── test_walkforward.py     # 19 unit + smoke tests
```

## How to run

End-to-end (uses S3 5-yr ingestion + refits v1.5 per fold):

```bash
python -m scripts.backtest.v1_5.walkforward.run_walkforward \
    --folds scripts/backtest/v1_5/walkforward/folds.yaml \
    --output-dir models/emos_v1_5/walkforward_results/

python -m scripts.backtest.v1_5.walkforward.compare_v1_v15 \
    --summary models/emos_v1_5/walkforward_results/summary.csv
```

Quick local smoke (pre-fit artifacts + local consolidated parquet):

```bash
python -m scripts.backtest.v1_5.walkforward.run_walkforward \
    --skip-fit \
    --v1-5-models-root models/emos_v1_5 \
    --local-data-root data/backtest/full_5yr/ \
    --output-dir models/emos_v1_5/walkforward_results/

python -m scripts.backtest.v1_5.walkforward.compare_v1_v15 \
    --summary models/emos_v1_5/walkforward_results/summary.csv
```

Single-fold debug:

```bash
python -m scripts.backtest.v1_5.walkforward.run_walkforward \
    --only-fold fold_2021_jja --skip-fit \
    --output-dir /tmp/wf_debug/
```

## Output paths

```
models/emos_v1_5/walkforward_results/
├── summary.csv                     # one row per (fold, variant)
├── run.log
├── COMPARISON.md                   # written by compare_v1_v15.py
├── COMPARISON.json                 # machine-readable verdict
├── fold_2021_jja/
│   ├── v1/metrics.json
│   ├── v1_5/metrics.json
│   └── v1_5/                       # v1.5 fit artifacts (when not --skip-fit)
│       ├── KATL_max.json
│       ├── ...
│       ├── manifest.json
│       └── fit.log
├── fold_2022_jja/
│   └── ...
├── fold_2023_jja/
├── fold_2024_jja/
├── fold_2025_jja/
└── fold_2025_full_year/            # optional
```

## Folds

5 mandatory rolling-origin folds + 1 optional full-year:

| Fold id | Regime | Train end | Test window |
|---|---|---|---|
| `fold_2021_jja` | PNW heat dome 2021 | 2021-05-31 | Jun-Aug 2021 |
| `fold_2022_jja` | TX heat 2022 | 2022-05-31 | Jun-Aug 2022 |
| `fold_2023_jja` | baseline 2023 | 2023-05-31 | Jun-Aug 2023 |
| `fold_2024_jja` | summer 2024 | 2024-05-31 | Jun-Aug 2024 |
| `fold_2025_jja` | summer 2025 | 2025-05-31 | Jun-Aug 2025 |
| `fold_2025_full_year` (optional) | full-year 2025 | 2024-12-31 | Jan-Dec 2025 |

All training windows start at the v1.5 anchor `2020-09-23` (GEFSv12
cutover). Test windows are strictly causal — a fold's test window is
guaranteed to start *after* its train window ends.

## Decision rule for the Stage 7 gate

`COMPARISON.json` reports `v1_5_dominates: bool`. The verdict is
**true** iff ALL THREE conditions hold across the 5 mandatory folds:

* **(a) CRPS wins ≥ 4 / 5** — v1.5's mean CRPS is strictly lower than
  v1's on at least four mandatory folds.
* **(b) No fold regresses by > 5 %** — the worst-case relative CRPS
  delta `(v1.5 − v1) / v1` does not exceed `+0.05` on any mandatory fold.
* **(c) 0.0-0.1 decile diagnostic improves on aggregate** — the median
  absolute (empirical − predicted) delta in the 0.0-0.1 bucket of the
  Brier reliability table is strictly smaller for v1.5 than for v1.

The optional Fold 6 is reported but excluded from the count. It is used
as a tie-breaker only.

**Stage 7 will NOT swap v1 → v1.5 on this verdict alone.** The full
gate also requires the trading-PnL replay from sister harness PR #114
to confirm no PnL regression. This harness ships the *forecast-skill*
half of the dual gate.

## The 0.0-0.1 decile diagnostic

This bucket is the single most informative calibration check for the
KB4 trading bot. The bot's edge filter caps `MAX_EDGE_ABS = 0.20` and
the conviction model treats `mid_prob < 0.15` specially — both regions
that overlap the 0.0-0.1 prediction bucket. v1's signature failure
(commit `7f64a35`, "cold-bias-under-heat") manifests there: when the
model says "5% chance the heat threshold is breached", reality is
closer to 15-20%. That gap goes straight into the bot's `no-side` edge
and produces systematic loss.

`decile_0_to_0_1_diagnostic` reports four numbers per (fold, variant):

* `n` — rows whose predicted breach probability fell in `[0, 0.1)`,
* `mean_p` — mean predicted probability inside the bucket,
* `empirical_hit_rate` — observed breach frequency inside the bucket,
* `delta_empirical_minus_predicted` — `empirical − mean_p`. v1's
  pattern is positive (under-predicting the tail); v1.5 is expected to
  shrink this toward zero.

The decision rule's clause (c) requires v1.5 to do exactly that.

## Do-not-touch boundary

Stage-5 source files are **read-only** with respect to:

* `scripts/backtest/section4_gap_emos_fit.py` (v1 fitter — lives on
  ref `section4-backtest-gate`; this harness only READs the JSON
  artifacts under `data/emos_params_v2/` that v1 produced).
* `src/kalshibot4/shared/calibration/emos.py` (runtime predictor).
* `src/kalshibot4/shared/alpha/signals/emos_edge.py` (alpha signal).
* `src/kalshibot4/shared/risk/conviction.py` (risk model).

The `git diff` between this branch's tip and `main` for these four
paths is empty (or whitespace-only) — verified at PR creation time and
defended by the test suite's contract that the runner only IMPORTS
from `kalshibot4.shared.calibration.v2.seasonal`, not from any of the
above modules.

## Tests

```bash
pytest tests/scripts/backtest/v1_5/walkforward/ -v
```

19 tests exercise: fold-loader schema, closed-form Gaussian CRPS,
Brier-by-decile (well-calibrated → low RMS, miscalibrated → high RMS),
the 0.0-0.1 decile diagnostic, prediction-interval coverage, the
sign-test, the 3-clause decision rule, and an end-to-end smoke (2
folds × 3 stations × 30 days).

## Status

- [x] folds.yaml authored (5 mandatory + 1 optional)
- [x] run_walkforward.py implemented (fit / predict / metrics / CSV)
- [x] compare_v1_v15.py implemented (decision rule + Markdown + JSON)
- [x] tests passing (19/19)
- [ ] **Awaiting** the 5-year ingestion (GEFSv12 + ERA5 + Kalshi
  historical + IEM/ASOS) to complete in S3 — Stage 4 fit cannot run
  end-to-end until then. The harness itself is fully exercised by the
  in-test synthetic corpus and is ready to run as soon as the data
  lands.
- [ ] Stage 7: gate decision (BLOCKED on this harness + sister harness
  PR #114).
