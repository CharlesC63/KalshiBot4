# Stage 4 — EMOS v1.5 Fit Report

_Generated: 2026-05-10T22:39:39Z_

## Scope

- Functional form: Stage-1 Seasonal NGR (identical to v1; see `scripts/backtest/v1_5/V1_FORM_NOTES.md`).
- Partitioning: per (station, target) where target ∈ {max, min}. **No lead-time bucketing** — lead is encoded via DOY harmonics and ensemble mean/std (matches v1).
- Stations: KNYC, KMDW, KMIA, KDEN, KLAX, KPHL (6, per `kb4_5yr_ingestion/SCOPE_KEEP_MATRIX.json`).
- Train window: **2020-09-23 → 2025-12-31** (5y GEFSv12 cutover).
- Training data: consolidated parquet built from S3 raw ingestion `s3://kalshibot4-staging/training_samples/_5yr_ingestion/{gefs_v12,iem_asos_daily}/` — aggregation matches `kb4_audit/gefs_daily_reduce.py` (per-member daily max/min in local TZ, then mean/std across 31 GEFS members).

## Per-(station, target) sample counts and in-sample CRPS

| station/target | training_n | in-sample CRPS (°F) |
|---|---:|---:|
| KNYC/max | 1926 | 1.9132 |
| KNYC/min | 1926 | 1.3673 |
| KMDW/max | 1926 | 2.2144 |
| KMDW/min | 1926 | 1.7084 |
| KMIA/max | 1926 | 1.0187 |
| KMIA/min | 1926 | 1.3794 |
| KDEN/max | 1461 | 2.3627 |
| KDEN/min | 1461 | 1.8820 |
| KLAX/max | 1461 | 2.0884 |
| KLAX/min | 1461 | 1.4626 |
| KPHL/max | 1926 | 1.9405 |
| KPHL/min | 1926 | 1.5413 |
| **Total** | **21252** | — |

## Coefficients per (station, target)

Note: v1 EMOS naming convention — the runtime predictor `kalshibot4.shared.calibration.emos.predict` exposes the classical (a, b, c, d) parameters as properties on `EMOSParamsV2`: `a = intercept`, `b = mu_slope`, `c = var_intercept`, `d = var_slope`. The seasonal NGR adds 6 more coefficients (4 seasonal harmonics for the mean + 2 for the variance).

| station/target | intercept | mu_slope | sin_doy | cos_doy | sin_doy2 | cos_doy2 | var_intercept | var_slope | var_sin_doy | var_cos_doy |
|---|---|---|---|---|---|---|---|---|---|---|
| KNYC/max | -4.7181 | +1.0265 | +1.3787 | +3.1060 | -0.2909 | -0.3245 | +6.5881 | +2.6568 | +3.6450 | +1.0479 |
| KNYC/min | +3.3401 | +0.9668 | +1.1077 | +0.7346 | +0.2797 | +0.1856 | +4.1837 | +1.0494 | +1.0326 | +1.9338 |
| KMDW/max | -3.7437 | +1.0456 | +1.5815 | +1.2636 | -0.4896 | +0.1634 | +10.1049 | +2.3061 | +3.2840 | -0.3550 |
| KMDW/min | +3.4694 | +0.9679 | +1.0922 | -0.8087 | +0.7344 | +0.6299 | +6.7151 | +1.3839 | -0.1766 | +1.9631 |
| KMIA/max | -4.7128 | +1.0682 | +0.3800 | +0.6425 | -0.0404 | -0.1846 | +0.5945 | +6.4884 | -0.5164 | +0.0833 |
| KMIA/min | +6.5636 | +0.9010 | +0.3733 | -0.0847 | -0.5637 | -0.5593 | +4.6616 | +1.1575 | +0.2320 | +0.8296 |
| KDEN/max | -16.1256 | +1.2180 | +2.3051 | +6.3274 | +0.2627 | +0.0630 | +5.0653 | +6.9648 | +1.4428 | +4.6968 |
| KDEN/min | -0.4462 | +0.9676 | -0.5258 | -2.0578 | -0.0776 | +0.0152 | +8.2754 | +2.2569 | +1.0518 | +5.1481 |
| KLAX/max | +25.6209 | +0.6150 | -1.2688 | +0.6785 | -0.2398 | -0.4665 | +8.9784 | +3.3774 | -2.4692 | +5.3253 |
| KLAX/min | +23.1409 | +0.5663 | -1.6870 | -4.0098 | +0.2397 | -0.7120 | +7.1966 | +1.9446 | -0.2057 | +5.3891 |
| KPHL/max | -0.7403 | +0.9934 | +0.1379 | +1.0184 | -0.6338 | -0.2498 | +5.7645 | +3.1744 | +3.6639 | +1.5802 |
| KPHL/min | +6.9361 | +0.9194 | -0.2291 | -2.3088 | +0.5510 | +0.1635 | +6.1175 | +1.0509 | +0.9860 | +2.6253 |

## Bound pegs (calibration-drift alarm symptom)

Definition: a coefficient is **pegged** when within 1% of either bound (`threshold = _FIX_V2_PRIORS_PEG_THRESHOLD = 0.01`), using the OLD bounds dictionary in `kalshibot4.shared.calibration.v2.seasonal._FIX_V2_PRIORS_OLD_BOUNDS`. This is the same diagnostic that flagged the v1 calibration-drift alarm.

| station/target | coefficient | fitted value | bound side | bound value |
|---|---|---:|---|---:|
| KMIA/max | var_intercept | 0.594509 | LOWER | 0.0100 |

**Total pegs: 1**

**Flag (v1.5 calibration-drift alarm symptom):** `KMIA/max var_intercept` saturated at the EPSILON lower bound (0.01). The fitted value 0.594509 is within 0.29% of the bound floor — `kalshibot4.shared.calibration.v2._bound_check.warn_on_bound_clip` emitted a `bound-clip [seasonal] KMIA/max coef=var_intercept ...` warning at fit time. Likely cause: GEFS ensemble spread alone explains essentially all of the calibrated variance for KMIA daily-max (Miami's daily-max temperature variability is dominated by ensemble forecast spread; the seasonal/intercept variance component collapses toward zero). NOT a swapped-argument bug — only one coefficient pegs and the mean equation is well-inside its bounds. Recommend forwarding to the Stage-5 backtest gate for held-out CRPS comparison vs the v1 KMIA/max artifact before promotion.

## Comparison vs v1 coefficients

**v1 source:** `data/backtest/results/stage1_live_source_d1_refit/params_to_ship/<STATION>_<target>.json` (NOT modified by this stage). KPHL has no v1 artifact (NEW station added in v1.5 scope per the May 2026 update).

Caveat: v1 was fit on a 1-year Open-Meteo multi-model ensemble (n=189 samples; 5 stations × 2 targets — KPHL absent). v1.5 is fit on the 5-year GEFSv12 31-member raw ensemble. The training data sources, ensemble compositions, and windows differ — direct coefficient deltas are informational, not a like-for-like equivalence test. In-sample CRPS is **not** directly comparable because the training sample distributions differ.

| station/target | v1 n | v1.5 n | v1 CRPS | v1.5 CRPS | v1 intercept | v1.5 intercept | v1 mu_slope | v1.5 mu_slope | v1 var_intercept | v1.5 var_intercept | v1 var_slope | v1.5 var_slope |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KNYC/max | 189 | 1926 | 1.3929 | 1.9132 | +2.4820 | -4.7181 | +0.9518 | +1.0265 | +6.1316 | +6.5881 | +0.2641 | +2.6568 |
| KNYC/min | 189 | 1926 | 1.7047 | 1.3673 | +5.9448 | +3.3401 | +0.9500 | +0.9668 | +10.3594 | +4.1837 | +0.3038 | +1.0494 |
| KMDW/max | 189 | 1926 | 1.6300 | 2.2144 | -0.7400 | -3.7437 | +1.0050 | +1.0456 | +5.2898 | +10.1049 | +0.4218 | +2.3061 |
| KMDW/min | 189 | 1926 | 1.5004 | 1.7084 | +5.9056 | +3.4694 | +0.8977 | +0.9679 | +4.1112 | +6.7151 | +1.4696 | +1.3839 |
| KMIA/max | 189 | 1926 | 0.9138 | 1.0187 | +12.1637 | -4.7128 | +0.8866 | +1.0682 | +2.2812 | +0.5945 | +0.2109 | +6.4884 |
| KMIA/min | 189 | 1926 | 1.0159 | 1.3794 | +1.6816 | +6.5636 | +1.0011 | +0.9010 | +3.6848 | +4.6616 | +0.0433 | +1.1575 |
| KDEN/max | 189 | 1461 | 2.2835 | 2.3627 | +5.9313 | -16.1256 | +0.9229 | +1.2180 | +16.8074 | +5.0653 | +0.1086 | +6.9648 |
| KDEN/min | 189 | 1461 | 1.7563 | 1.8820 | -0.1839 | -0.4462 | +1.0150 | +0.9676 | +14.5128 | +8.2754 | +0.0000 | +2.2569 |
| KLAX/max | 189 | 1461 | 1.2572 | 2.0884 | +16.6557 | +25.6209 | +0.7140 | +0.6150 | +8.3662 | +8.9784 | +0.0275 | +3.3774 |
| KLAX/min | 189 | 1461 | 0.6344 | 1.4626 | +11.0970 | +23.1409 | +0.8609 | +0.5663 | +0.9675 | +7.1966 | +0.0301 | +1.9446 |
| KPHL/max | — | 1926 | — | 1.9405 | — | -0.7403 | — | +0.9934 | — | +5.7645 | — | +3.1744 | _(KPHL new — no v1 reference)_ |
| KPHL/min | — | 1926 | — | 1.5413 | — | +6.9361 | — | +0.9194 | — | +6.1175 | — | +1.0509 | _(KPHL new — no v1 reference)_ |

## Artifact paths

- Local: `/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5/<STATION>_<target>.json` (12 files + `manifest.json`)
- S3:    `s3://kalshibot4-staging/artifacts/emos_v1_5/<STATION>_<target>.json` (12 files + `manifest.json`)
- Training data (consolidated): `/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet` (21,252 rows)
- Fit log: `/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5/fit.log`
- v1 vs v1.5 dump: `/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5/v1_vs_v1_5_compare.json`

## Constraint compliance

- `src/kalshibot4/shared/calibration/emos.py` (v1 runtime predictor): **NOT MODIFIED**.
- `scripts/backtest/section4_gap_emos_fit.py` (v1 fitter): **NOT MODIFIED**.
- `src/kalshibot4/shared/alpha/signals/emos_edge.py`: **NOT MODIFIED**.
- `src/kalshibot4/shared/risk/conviction.py`: **NOT MODIFIED**.
- v1 artifact directory `data/backtest/results/stage1_live_source_d1_refit/params_to_ship/`: **READ-ONLY** (used only for comparison).
- ECR image: **NOT TOUCHED**.
- v1.5 fitter scaffold `scripts/backtest/v1_5/fit_emos_v1_5.py`: **NOT MODIFIED** (driver imports unchanged).
- PR #115: branch updated with fit results; PR remains DRAFT, NOT merged.

