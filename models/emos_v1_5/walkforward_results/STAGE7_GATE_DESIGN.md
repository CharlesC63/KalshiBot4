# Stage 7 dual-gate design — EMOS v1 → v1.5 swap decision

This document explains how the Stage 7 decision is structured, *why*
both halves must pass before the calibrator is swapped, and what the
fallback path looks like.

The corresponding code lives in
`scripts/backtest/v1_5/walkforward/stage7_decision.py`. The two input
verdicts come from `compare_v1_v15.py` (forecast-skill, Stage 5) and
`compare_pnl.py` (trading-PnL, Stage 6).

## Why two gates

EMOS recalibration improves the *Gaussian distribution* the bot
emits. That distribution has two downstream consumers:

1. **The forecast-skill consumer** — internal calibration metrics
   (CRPS, Brier-by-decile, prediction-interval coverage) used by
   monitoring, drift detectors, and human review.
2. **The trading consumer** — the bot's edge gate
   (`MAX_EDGE_ABS = 0.20`, `mid_prob ∈ [0.15, 0.85]`,
   `MIN_NET_EDGE = 0.03` after `KALSHI_TAKER_FEE = 0.07`) that turns
   the distribution into orders. Even a strictly *better* CRPS does
   not guarantee that the bot's *PnL* improves: a calibrator can
   shrink CRPS while shifting probability mass into bands that the
   gate filters out, or while shrinking the bot's edge below the
   `MIN_NET_EDGE` threshold across many cells.

A v1 → v1.5 swap that improves the first metric but degrades the
second would be a regression in the **only** business metric that
matters. The Stage 7 dual gate prevents that by requiring both halves
to pass independently.

## Gate (a) — forecast-skill (Stage 5)

`compare_v1_v15.py` evaluates `verdict.v1_5_dominates`. PASS iff:

* CRPS improves on ≥ 4 / 5 mandatory folds.
* No fold regresses by more than 5 % on CRPS.
* The 0.0–0.1 decile diagnostic median |delta| is strictly smaller for
  v1.5 (this is the bucket where v1's `7f64a35` cold-bias-under-heat
  pattern manifests).

Optional Fold 6 (`fold_2025_full_year`) is reported as a tie-breaker
only.

## Gate (b) — trading-PnL replay (Stage 6)

`compare_pnl.py` evaluates `verdict.v1_5_dominates_pnl`. PASS iff:

* Total fold PnL improves on ≥ 4 / 5 mandatory folds.
* No fold regresses by more than 10 % (denominator floored at
  `max(|pnl_v1|, 1)` so the rule remains well-defined for near-zero v1
  PnL).
* Median per-fold Sharpe delta is strictly positive.

The 10 % regression threshold is intentionally **looser** than the 5 %
forecast-skill threshold because the per-fold PnL series has higher
variance than the per-fold CRPS (PnL combines forecast skill with
discrete strike-ladder selection, the gate's reject reasons, and
settlement noise). A 10 % per-fold floor still catches catastrophic
outliers — anything beyond that is a regression strong enough to
signal a real problem rather than fold-to-fold variance.

## Combined decision matrix

| Forecast skill (Stage 5) | Trading PnL (Stage 6) | Recommendation |
|---|---|---|
| **PASS** | **PASS** | `SWAP_TO_V1_5` — DUAL GATE PASS |
| PASS | FAIL | `SHIP_BIAS_CORRECTION_FALLBACK` |
| FAIL | PASS | `SHIP_BIAS_CORRECTION_FALLBACK` |
| FAIL | FAIL | `NO_ACTION` |

### `SWAP_TO_V1_5` (PASS / PASS)

Both gates pass — v1.5 is strictly better on the metrics that matter.
Stage 7 then proceeds with the calibrator swap on a separate PR (NOT
this one — this PR ships the *measurement code* only, per the user's
"NO MERGE" rule).

### `SHIP_BIAS_CORRECTION_FALLBACK` (one gate fails)

Per the user's plan, when EITHER half fails the recommendation is to
ship the targeted `bias_correction` patch instead of the full v1.5
swap. The `bias_correction` patch is a narrow runtime tweak that
addresses v1's `7f64a35` cold-bias-under-heat failure mode WITHOUT
touching the calibrator's structural form. It is much lower-risk than
a full coefficient swap because:

* It only adjusts the runtime mean shift, not the shape of the
  Gaussian.
* It is easy to A/B-test live (single deploy, single revert).
* It does not invalidate any of the bot's downstream caches (Redis
  alpha weights, Prometheus reliability bins, etc.).

The two failure modes lead to the same fallback because in both cases
the *evidence* for a full swap is incomplete: a forecast-skill-only
win could be a calibration improvement that doesn't reach the trader,
and a PnL-only win could be a fold-specific market-mid coincidence
that doesn't generalise.

### `NO_ACTION` (FAIL / FAIL)

Both gates fail — v1.5 is not better than v1 on either dimension.
Investigate (Stage 4 fitter regression? fold corpus contamination?
metric drift?) before any further action. v1 stays in production
unchanged.

## What "PASS" requires of the underlying data

* **Stage 4 fit on full 5-year data** — the v1.5 coefficient artifacts
  must exist for every (station, target) pair in `STATIONS × TARGETS`
  before either Stage 5 or Stage 6 can run. As of this PR, that fit is
  awaiting completion of the 5-year GEFSv12 + ERA5 + Kalshi-historical
  ingestion in `s3://kalshibot4-staging/training_samples/_5yr_ingestion`.
* **Per-fold test data** — `consolidated.parquet` (or the S3-backed
  equivalent) for every fold's test window.
* **Read-only v1 artifacts** — `data/emos_params_v2/` (one JSON per
  station × target). The harness never modifies these.

## Why this PR is a `[DRAFT]` and does not merge

Per the user's hard constraints:

* This PR ships the **measurement code only**. No swap, no production
  config change, no v1 source modification.
* The actual Stage 7 decision will be drawn after both halves run on
  real data (5-year ingestion + Stage 4 fit). The output JSONs are
  what gate the swap PR; *this* PR cannot.
* The draft status documents the "no merge" intent so reviewers know
  this is infrastructure, not deployment.
