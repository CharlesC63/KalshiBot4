# §4.1a-v2 Recovery — completed 2026-05-06

## Summary

Recovered the §4 EMOS backtest pipeline by generating gap-window predictions
(2026-04-21 → 2026-05-04, 196 rows) via `fit_seasonal`/`predict_seasonal`,
concatenating into the unified parquet, and re-running §4.1b replay, §4.2
walk-forward, and §4.3 phase-4 gate **in BINDING mode** (no `--interim-mode`
flag).

Verdict: **§4.3 overall = FAIL** — gate-(a) PASS, gates (b/c/d) FAIL.

This is the honest binding-mode result. Calibration / Brier-reduction / EV
shortfalls are downstream EMOS-quality issues, not artifacts of the
§4.1a-v2 recovery pipeline.

## Step 1 — gap predictions parquet

Helper: `scripts/backtest/section4_gap_emos_fit.py` (new, ~140 LoC).

For each (station, target) pair in
`data/backtest/section4_gap_fill/consolidated.parquet`:

1. Build training history from Stage-2 microclimate predictions (preferred,
   `n=67` per station-target where present); fall back to Stage-1 seasonal
   (`n=58` for KSEA/KSFO).
2. Fit Stage-1 seasonal EMOS via `fit_seasonal` with `min_samples_factor=5`
   default (50-row floor against 10-param model).
3. Predict on the 14 gap days via `predict_seasonal`.
4. Compute CRPS via `scripts.backtest.metrics.crps_gaussian_batch`.
5. Tag rows with `fold_idx=999` (sentinel) and `distribution_family="gaussian"`.

Output: `data/backtest/results/section4_gap_20260421_20260504/predictions.parquet`
— 196 rows, 0 NaN, mean CRPS = **2.037**.

Per-(station,target) CRPS:

| station | target | src      | n_train | mean CRPS |
| ------- | ------ | -------- | ------- | --------- |
| KDEN    | max    | stage2   | 67      | 1.614     |
| KDEN    | min    | stage2   | 67      | 2.344     |
| KLAX    | max    | stage2   | 67      | 3.498     |
| KLAX    | min    | stage2   | 67      | 1.648     |
| KMDW    | max    | stage2   | 67      | 1.494     |
| KMDW    | min    | stage2   | 67      | 3.483     |
| KMIA    | max    | stage2   | 67      | 1.804     |
| KMIA    | min    | stage2   | 67      | 3.057     |
| KNYC    | max    | stage2   | 67      | 1.088     |
| KNYC    | min    | stage2   | 67      | 2.243     |
| KSEA    | max    | stage1   | 58      | 1.136     |
| KSEA    | min    | stage1   | 58      | 1.290     |
| KSFO    | max    | stage1   | 58      | 3.037     |
| KSFO    | min    | stage1   | 58      | 0.775     |

## Step 2 — concat

`section4_concat_predictions.py` produced unified parquet:

- Before: 1,598 rows, sources `{stage1: 928, stage2: 670}`, dates 2024-07-19 → 2026-04-18.
- After: **1,794 rows**, sources `{stage1: 928, stage2: 670, gap: 196}`,
  dates **2024-07-19 → 2026-05-04**.

## Step 3 — replay (§4.1b)

| metric             | before (interim) | after (recovery) |
| ------------------ | ---------------- | ---------------- |
| total fills        | 5,824            | 5,824            |
| kept               | 4,371            | **4,566** (+195) |
| dropped            | 1,453            | **1,258**        |
| out_of_universe    | 886              | 886              |
| **no_emos**        | **567**          | **342**          |
| no_settlement      | (n/a)            | 30               |
| pnl total          | $1,850.73        | **$1,874.84**    |
| pnl mean per fill  | $0.4234          | $0.4106          |

In the **gap window** (2026-04-21 → 2026-05-04): 225 fills total, 195 kept,
30 `no_settlement`, **0 `no_emos`** — recovery target met.

Remaining 342 `no_emos` are KSEA (191) / KSFO (151) fills on 2026-03-07 →
2026-03-28 (outside §4.1a-v2 gap window — pre-existing coverage gap not
in scope of this recovery).

## Step 4 — walk-forward (§4.2)

`aggregate_replay_by_fold.py --train-days 30 --test-days 7 --slide-days 7`:

- folds = **3** (sufficient-support: 3)
- gate-(a) qualifying folds (`n_trades_test ≥ 30`): [0, 1, 2] (all 3)
- mean hit rate (edge≥0.05): **0.6581**
- median hit rate: **0.7092**
- mean per-fold PnL: $404.55
- median per-fold PnL: $44.49

## Step 5 — §4.3 phase-4 gate (BINDING mode, no `--interim-mode`)

Overall verdict: **FAIL**

| gate                        | verdict | value                          | threshold |
| --------------------------- | ------- | ------------------------------ | --------- |
| gate_a_hit_rate             | PASS    | 0.6169 (401/650 at edge≥0.05)  | ≥ 0.58    |
| gate_b_calibration          | FAIL    | 6/12 deciles within ±2pp       | tol 0.02  |
| gate_c_brier_reduction      | FAIL    | overall 4.40% (1/5 stations)   | ≥ 15%     |
| gate_d_fee_adjusted_ev      | FAIL    | mean=0.0090, lower-2σ=−0.0124  | LCB > 0   |

Mode confirmed: `report_metadata.interim_mode = false`, `fallback_reason = null`,
`n_folds = 3`.

## Step 6 — commit

Files committed:

- `scripts/backtest/section4_gap_emos_fit.py` (new helper)
- `kb4_audit/section4_1a_v2_RECOVERY.md` (this doc)
- `data/backtest/results/section4_gap_20260421_20260504/predictions.parquet`
- `data/backtest/results/section4_unified_predictions.parquet`
- `data/backtest/results/section4_replay/` (refreshed reports)

Constraints respected:

- Did NOT modify v1 fitter, `emos_edge.py`, `conviction.py`,
  `MAX_EDGE_ABS=0.20`, or `mid_prob<0.15`.
- Did NOT touch `kalshibot4.shared.calibration.v2.seasonal` — only called
  its existing `fit_seasonal`/`predict_seasonal` APIs.
- Did NOT auto-merge.

## Blockers / next steps

The §4.3 overall FAIL is a downstream EMOS-quality finding, not a §4.1a-v2
recovery blocker:

- gate_b: bottom decile (p_yes_model ≈ 0.015) shows empirical hit rate
  0.541 — model is dramatically underconfident on `NO` side. Calibrator
  is over-shrinking to the prior mean.
- gate_c: only KDEN beats 15% Brier reduction vs. a naive baseline; KMDW
  is actually worse than naive (negative reduction).
- gate_d: mean EV per fill = $0.0090, but lower 2σ CI = −$0.0124 ⇒ not
  significantly above zero.

These belong in §4.4 (post-gate calibration tightening) — out of scope here.
