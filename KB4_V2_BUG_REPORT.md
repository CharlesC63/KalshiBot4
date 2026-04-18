# KB4 v2 Calibration — Post-Implementation Findings & Bug Report

Compiled 2026-04-18 during the `feature/emos-v2-calibration` integration pass.
Per the scope lock, **nothing below has been fixed in-line** — these are tracked
for follow-up workstreams. The implementing code has zero modifications to
existing production files except the append-only `EMOSParamsV2` in
`src/kalshibot4/shared/models.py` (verified byte-level backward-compatible — see
the smoke run at bottom).

---

## Pre-existing (not introduced by this workstream)

### B1. `tests/shared/test_secrets.py` requires AWS_DEFAULT_REGION to pass
- **Severity:** minor (test-env concern, not production)
- **Repro:** `cd kb4 && python -m pytest tests/shared/test_secrets.py -q` fails with
  `botocore.exceptions.NoRegionError`. Passes when `AWS_DEFAULT_REGION=us-east-1`
  is set.
- **Root cause:** the test constructs a `boto3.client("secretsmanager")` without
  a region and without stubbing the session. In production both Lambdas and
  Fargate get `AWS_DEFAULT_REGION` from the task-def, so prod is fine; this is
  purely a sandbox / local-dev ergonomics issue.
- **Recommended fix (separate PR):** autouse fixture in `tests/shared/conftest.py`
  that sets `AWS_DEFAULT_REGION=us-east-1` when unset, or monkeypatch
  `boto3.client` at the test boundary. **Not fixed here** — outside scope.

### B2. `shared/ingestion/ensemble.py:429` — `RuntimeWarning: Mean of empty slice` on missing-date path
- **Severity:** minor (cosmetic; output is still correct NaN)
- **Repro:** `tests/shared/ingestion/test_ensemble.py::test_compute_grand_ensemble_pdf_missing_date_returns_nan_safe_pdf`
  emits two `RuntimeWarning`s.
- **Root cause:** `np.nanmean` on an all-NaN slice. Can be silenced with
  `np.errstate(all="ignore"):` block or `np.warnings.filterwarnings`.
- **Recommended fix:** suppress warning at the call site; optionally emit a
  structured loguru info record.

---

## Observations from the v2 build (new code, self-contained)

### N1. Stage 5 evaluation path falls back to Gaussian CRPS under-evaluation
- **Severity:** medium (metric bias during backtest interpretation)
- **Where:** `scripts/backtest/compute_metrics.py` and anywhere that computes
  CRPS on an `EMOSParamsV2` with `distribution_family != "gaussian"`.
- **Problem:** the current backtest harness computes CRPS via
  `crps_gaussian_batch(mu, sigma, obs)` using the first-two-moment mapping of
  whatever distribution was actually fit. For skewed-logistic / Student-t this
  is wrong — the *fitted* distribution has more probability mass in the tails
  than the moment-matched Gaussian, which is precisely why Stage 5 exists. So
  Stage 5 looks worse than it is under this evaluation.
- **Recommended fix:** add `crps_non_gaussian(params, obs)` that dispatches on
  `distribution_family` and uses the analytic / Monte-Carlo CRPS implemented in
  `src/kalshibot4/shared/calibration/v2/distributions.py`. Wire it into
  `metrics.py` with a small registry. Not fixed here to keep the scope tight —
  but filed as the highest-priority v2.1 task.

### N2. Stage 2/3 silently degrade to Stage 1 when microclimate covariates are missing
- **Severity:** low (this is by design, but needs an operator-visible signal)
- **Where:** `src/kalshibot4/shared/calibration/v2/microclimate.py`,
  `.../regimes.py`.
- **Problem:** when no extra covariate columns are present in the training
  frame, `fit_microclimate` collapses to `fit_seasonal`, and `fit_per_regime`
  returns the pooled estimator. Both paths log at INFO, but the resulting
  params carry no breadcrumb that downstream code (or a future operator) could
  use to tell "Stage 2 fell back" apart from "Stage 2 was requested and ran
  with a full microclimate spec".
- **Recommended fix:** add a `fallback_from: Optional[str]` field to
  `EMOSParamsV2` (e.g. `"microclimate→seasonal"`) and surface in Prometheus as
  `kb4_emos_stage_fallback_total{station,target,from,to}`.

### N3. GBM fallback threshold (`min_samples = 500`) is a hardcoded literal
- **Severity:** low (plumbing)
- **Where:** `src/kalshibot4/shared/calibration/v2/gbm.py:178`
- **Problem:** `n_params ≈ 10` for the default feature set, so the implicit
  `5× n_params` rule would allow fitting at ~50 samples. The 500 threshold is
  safer for GBM given the tree-count × leaf-count degrees of freedom, but it
  should be a named constant + `SeasonalEMOSConfig`-style config override so
  that backtest runners can dial it per station for long-history cities like
  KNYC (25 years of IEM ASOS available).
- **Recommended fix:** extract to `GBMConfig.min_samples: int = 500` with
  per-station override.

### N4. `predict_seasonal` returns a bare tuple `(mu, sigma)`, while `predict_v2` returns a `CalibratedForecast`
- **Severity:** low (API ergonomics)
- **Where:** all v2 `predict_*` functions.
- **Problem:** the low-level per-stage predictors return tuples, while the
  dispatcher in `predict.py` returns a `CalibratedForecast`. This is a deliberate
  layering — the tuples are fast paths for the optimizer loop — but callers that
  bypass the dispatcher (e.g. the hand-written smoke script I wrote at
  `scripts/backtest/_e2e_smoke.py`) easily trip over the inconsistency.
- **Recommended fix:** either (a) document the convention in the module
  docstring with a one-liner example, or (b) add a sibling
  `predict_*_as_forecast(...)` that wraps the tuple into a `CalibratedForecast`
  for downstream use.

### N5. LightGBM `UserWarning: X does not have valid feature names` during fit
- **Severity:** trivial (cosmetic)
- **Where:** `tests/shared/calibration/v2/test_gbm.py` — four repeated warnings.
- **Root cause:** `fit_gbm` builds the feature matrix as `np.ndarray`. LightGBM
  records the feature names from the first fit but then receives bare ndarrays
  on subsequent calls in the same process.
- **Recommended fix:** pass feature names via `lightgbm.Dataset(X,
  feature_name=[...])` or wrap the matrix in a `pd.DataFrame` on fit. Three-line
  change.

### N6. Seasonal-EMOS bounds can clip on pathological small-sample fits
- **Severity:** low (only reached when user misuses the API; tests are fine)
- **Where:** `src/kalshibot4/shared/calibration/v2/seasonal.py` mu_bounds/var_bounds.
- **Symptom observed:** running `fit_seasonal` on 125 samples with the args in
  the wrong order (the user-error case I hit in the smoke script) caused
  `intercept` to saturate at 30.0 and `cos_doy` to saturate at 15.0, producing
  a completely unusable fit without surfacing a convergence warning. The
  correct-argument case is fine.
- **Recommended fix:** after fit, check whether any coefficient is within 1%
  of a bound and emit a loguru WARNING with the offending coefficient name.

---

## V1 backward-compatibility verification (self-check)

Direct comparison via `scripts/backtest/_e2e_smoke.py`:

```
V1 predict mu=71.060000 sigma=4.845101
V2 (seasonal=0) predict mu=71.060000 sigma=4.845101
Delta: mu=0.00e+00  sigma=0.00e+00
V1 backward compatibility: OK
```

And the full test suite passes unchanged: **518 passed, 1 skipped** (389 original
preserved + 129 new), same single pre-existing skip as before this workstream.

---

## GitHub issues to open (list)

Once this branch is merged, file these in `CharlesC63/KalshiBot4` via
`github_mcp_direct` with appropriate labels:

1. **B1** → `bug/`, `testing`, `env`
2. **B2** → `bug/`, `cosmetic`
3. **N1** → `enhancement`, `calibration/v2`, **priority/high**
4. **N2** → `enhancement`, `observability`, `calibration/v2`
5. **N3** → `enhancement`, `calibration/v2`
6. **N4** → `docs`, `calibration/v2`
7. **N5** → `bug/`, `cosmetic`, `calibration/v2`
8. **N6** → `enhancement`, `calibration/v2`, `robustness`
