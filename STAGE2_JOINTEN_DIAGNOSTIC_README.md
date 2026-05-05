# Stage 2 Microclimate — Joint-Pool + Elastic-Net Experiment (FAILED)

**Branch purpose:** Preserve the joint-pool daily+hourly EMOS + elastic-net experiment
that was run on 2026-05-04/05 and **failed the Phase 3 gate decisively**. Do not merge.

## Council recommendation that produced this branch

Per `kb4_audit/council/seat_quant_ml.md` + `seat_meteorology.md` + `seat_emos_literature.md`:

1. **Schema:** Expose BOTH `{var}` (daily-mean) AND `{var}__h` (hourly slice) in
   `_slice_feature_data`; `build_station_covariates` now constructs an (N, 2K) matrix
   (daily block || hourly-substituted block).
2. **Elastic-net:** Add smooth-L1 (`sqrt(b² + 1e-6)`) + L2 penalty to extra_mu columns
   only. Defaults `lam_extra_l1=0.05`, `lam_extra_l2=0.10`. Constants:
   `_FIX_STAGE2_JOINT_EN_LAM_L1_DEFAULT`, `_FIX_STAGE2_JOINT_EN_LAM_L2_DEFAULT`,
   `_FIX_STAGE2_JOINT_EN_L1_SMOOTH_EPS=1e-6` (in `seasonal.py`).
3. **Bootstrap CRPS CIs:** 7-day moving-block bootstrap (N=2000, seed=20260504) on
   per-day paired CRPS, used in the gate decision.
4. **Stop rule:** `gate_pass = (overall ≥+3%) AND (≥3 pairs ≥+3% with CI excluding 0)`.

## Result — GATE FAIL

Phase 3 run `phase3_20260504_hourly_v2_jointEN/` (full report archived at
`/home/user/workspace/kb4_audit/phase3_20260504_hourly_v2_jointEN_gate_report.json`):

- Overall S1 CRPS: 1.0216
- Overall S2 CRPS: 1.2041
- **Overall improvement: −17.87%** (target ≥+3%)
- **0/10 pairs improved**
- 5/10 pairs have CI95 entirely BELOW 0 (statistically significant degradation)

Per-pair (sorted by improvement, all FAIL):

| Station/target | S1 CRPS | S2 CRPS | Δ% | CI95 | Worse than baseline? |
|---|---|---|---|---|---|
| KDEN/max | 1.27 | 1.32 | −4.5%  | [−14.3, +3.0]   | yes |
| KDEN/min | 1.35 | 1.44 | −6.5%  | [−12.6, +2.4]   | yes |
| KNYC/max | 0.93 | 1.02 | −10.1% | [−31.4, +1.8]   | yes |
| KMDW/min | 0.98 | 1.10 | −11.9% | [−20.3, −4.1]   | **sig worse** |
| KLAX/max | 1.35 | 1.56 | −16.0% | [−42.9, +0.9]   | yes |
| KMIA/min | 0.88 | 1.05 | −18.7% | [−42.7, −8.7]   | **sig worse** |
| KMDW/max | 0.92 | 1.13 | −22.1% | [−46.4, −7.4]   | **sig worse** |
| KLAX/min | 0.88 | 1.09 | −24.3% | [−49.5, −8.2]   | **sig worse** |
| KNYC/min | 1.07 | 1.45 | −35.4% | [−64.3, −12.6]  | **sig worse** |
| KMIA/max | 0.58 | 0.87 | −49.7% | [−84.0, −24.7]  | **sig worse** |

For comparison, prior Phase 3 Run #1 (hourly schema only, no joint-pool, no
elastic-net) was −0.17% overall with 3/10 pairs ≥+3%. **Adding the joint-pool +
elastic-net made things ~100× worse, not better.**

## Likely cause (preliminary diagnosis)

1. **Doubled feature width without enough data per fold.** Even with α=0.5
   elastic-net at λ=0.05/0.10, L-BFGS-B hits `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`
   on most folds (smooth-L1 is slow near zero). The optimizer returns "best so far"
   with non-zero coefficients on noise channels.
2. **Smooth-L1 ε=1e-6 is far too small** to actually drive coefficients to zero —
   it behaves like an L2 penalty in practice. True sparsity requires either a
   hard L1 (subgradient/proximal step) or a much larger ε (1e-3..1e-2) plus
   coordinate descent.
3. **Joint substitution may be redundant with the daily mean.** Hourly slice at
   the target hour and the 24-hour mean are highly correlated — the joint matrix
   is near-rank-deficient and the optimizer can pick arbitrary linear combinations.

## What ships instead

**Stage 1 EMOS in production**, Stage 2 paused. 26/26 Stage 1 pairs in Redis
(`phase2_stage1_promotion_2026_05_04`). Per user instructions:

> "If FAIL: revert to daily-mean baseline (Stage 1), ship Stage 1 alone, log diagnosis"

`r4-stage2-microclimate-fix` working tree is being reverted to remove the
joint-EN code; this branch (`r4-stage2-jointEN-diagnostic-FAILED`) preserves
the experiment for future investigation.

## Files in this branch

- `src/kalshibot4/shared/calibration/v2/seasonal.py` — adds `lam_extra_l1`,
  `lam_extra_l2` to `SeasonalEMOSConfig` + smooth-L1+L2 penalty in `_make_objective`.
- `src/kalshibot4/shared/calibration/v2/features/__init__.py` — `__h` suffix
  detection, doubled-width covariate matrix, `get_joint_feature_names`.
- `src/kalshibot4/shared/calibration/v2/microclimate.py` — extras width
  alignment in `predict_microclimate`.
- `scripts/backtest/run_backtest.py` — `_slice_feature_data` populates BOTH
  daily-mean and hourly slice; `run_stage_2` reads
  `STAGE2_LAM_EXTRA_L1`/`STAGE2_LAM_EXTRA_L2` from env.
- `scripts/backtest/run_phase3.py` — paired 7-day moving-block bootstrap
  (N=2000) for CRPS CIs.

## Run env (for reproduction)

```bash
cd /home/user/workspace/kb4 && set -a; . .env.local; set +a
export AWS_DEFAULT_REGION=us-east-1
export S3_BUCKET=kalshibot4-staging
export PYTHONPATH=/tmp/kb4_match/src:/tmp/kb4_match
export STAGE2_LAM_EXTRA_L1=0.05
export STAGE2_LAM_EXTRA_L2=0.10
export STAGE2_COLD_START_FACTOR=1.0
python scripts/backtest/run_phase3.py \
  --config phase3_20260504_hourly_v2_jointEN
```

## Next experiments worth trying (NOT on this branch)

1. **Daily-mean only + elastic-net** (drop the joint substitution; just regularize
   the original 4 daily extras). Likely cheapest test.
2. **Larger smooth-L1 ε** (1e-3) or proximal gradient with hard L1.
3. **Pre-orthogonalization:** PCA the joint covariate matrix before fitting
   to remove rank deficiency.
4. **Per-station fold-count check:** require ≥150 training samples before
   enabling Stage 2 instead of the current ≥100.
