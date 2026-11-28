# V1 EMOS Functional Form — Reference Notes

**Purpose.** Faithful, read-only reverse engineering of the v1 EMOS fitter
so the v1.5 scaffold reproduces the *exact* functional form (only the
training window changes from 1yr → 5yr).

**Read-only sources studied** (these files are NOT modified by v1.5):

| File | Role |
|---|---|
| `scripts/backtest/section4_gap_emos_fit.py` (captured from `section4-backtest-gate` branch) | v1 gap-fill fitter — thin wrapper around `fit_seasonal` |
| `src/kalshibot4/shared/calibration/emos.py` | v1 runtime predictor (classical 4-param EMOS) |
| `src/kalshibot4/shared/calibration/v2/seasonal.py` | underlying `fit_seasonal` implementation (Stage-1 Seasonal NGR) |
| `src/kalshibot4/shared/calibration/v2/covariates.py` | mean / variance design-matrix builders |
| `src/kalshibot4/shared/calibration/v2/crps_loss.py` | CRPS loss (`crps_gaussian_batch`, `mean_crps_gaussian`) |
| `src/kalshibot4/shared/models.py` (`EMOSParamsV2`) | output dataclass / JSON schema |
| `src/kalshibot4/shared/alpha/signals/emos_edge.py` (captured from `working-baseline-20260504`) | downstream signal — confirms drop-in artifact compatibility is required |
| `src/kalshibot4/shared/risk/conviction.py` | downstream consumer — confirms we must preserve schema_version="2" |
| `data/backtest/results/stage1_live_source_d1_refit/params_to_ship/*.json` | live-shipped v1 artifact examples |

---

## 1. Math (EMOS / Seasonal NGR)

V1 uses **Stage-1 Seasonal NGR** (Gneiting et al. 2005, with seasonal
harmonics from Messner et al. 2017). Mean and variance are linear in
their respective design matrices:

```
mu_cal     = β₀ + β₁·μ_ens
             + β₂·sin(2π·DOY/365) + β₃·cos(2π·DOY/365)
             + β₄·sin(4π·DOY/365) + β₅·cos(4π·DOY/365)

sigma²_cal = max(ε, γ₀ + γ₁·σ²_ens
                    + γ₂·sin(2π·DOY/365) + γ₃·cos(2π·DOY/365))
```

with σ-floor `ε = EPSILON = 0.01` (from `crps_loss.EPSILON`).

10 free parameters total: 6 mean (β₀..β₅) + 4 variance (γ₀..γ₃).

## 2. Loss & Optimizer

* **Loss:** mean Gaussian CRPS over training samples
  (`crps_gaussian_batch` from `kalshibot4.shared.calibration.v2.crps_loss`).
* **Plus FIX-V2-PRIORS ridge penalties** (kept verbatim from v1):
  * `λ_var · Σ (γᵢ - var_priorᵢ)²` over the four variance coefficients,
    with `var_prior = (10, 1, 0, 0)` and `λ_var = 0.5`. Adaptive ridge
    via `_count_old_pegs` / `_peg_tier_factor` scales `λ_var` down to
    `0.0` when there is no prior fit (which is the v1.5 first-run case),
    so the effective ridge in our usage is **0.0** for variance.
  * `λ_mu_seasonal · Σ β_seasonal_i²` over the four mean-seasonal
    harmonics (`sin_doy`, `cos_doy`, `sin_doy2`, `cos_doy2`),
    `λ_mu_seasonal = 0.001`. Always active.
  * Intercept and `mu_slope` are NEVER ridge-penalised.
* **Optimizer:** `scipy.optimize.minimize` with `method="L-BFGS-B"`,
  `maxiter=500`, `ftol=1e-10`.
* **Initial point:** `β = [0, 1, 0, 0, 0, 0]`, `γ = [1, 1, 0, 0]`
  (matches the v1-equivalent identity fit).
* **Bounds (from `SeasonalEMOSConfig.mu_bounds` / `var_bounds`):**

  | Coeff | Bound |
  |---|---|
  | `intercept` | (-30, 30) |
  | `mu_slope` | (0.1, 2.0) |
  | `sin_doy`, `cos_doy` | (-30, 30) (FIX-V2-PRIORS widened from ±15) |
  | `sin_doy2`, `cos_doy2` | (-20, 20) (FIX-V2-PRIORS widened from ±10) |
  | `var_intercept` | (ε, 200) |
  | `var_slope` | (0.05, 20) (FIX-V2-PRIORS floored at 0.05; was 0.0) |
  | `var_sin_doy`, `var_cos_doy` | (-50, 50) |

* **Min-samples gate:** `min_samples = 5 × n_params = 50` (default
  `MIN_SAMPLES_FACTOR = 5`). v1.5 keeps this gate but `5y × 365d ≈ 1825`
  samples per (station, target), so it is non-binding.
* **NaN/inf guard:** if optimiser returns non-finite `result.x` or
  `result.fun`, raise `ValueError` (Lambda's existing fallback path
  preserves prior coefficients).

## 3. Group Keys / Partitioning

V1 fits **one EMOS model per (station, target) pair**.

* `station ∈ {KATL, KBOS, KDCA, KDEN, KDFW, KHOU, KLAS, KLAX, KMDW, KMIA, KMSP, KNYC, KPHX, KSEA, KSFO}` — 15 stations.
* `target ∈ {max, min}` — daily-max / daily-min temperature.
* **No lead-time bucketing** at fit time. Lead-time is encoded via DOY
  in the design matrix (seasonal harmonics) and via the
  pre-aggregated grand-ensemble `(ensemble_mean, ensemble_std)` in the
  consolidated input.
* **No regime split** at v1 / Stage-1; `regime = None`.

So the number of fitted artifacts == 15 × 2 == 30 JSON files
(one per (station, target)).

## 4. Output Artifact Schema

V1 ships per-(station, target) JSON files that serialise `EMOSParamsV2`
(see `src/kalshibot4/shared/models.py`). Live example:
`data/backtest/results/stage1_live_source_d1_refit/params_to_ship/KNYC_max.json`

Schema (canonical field order, keys are stable, types as below):

```json
{
  "schema_version": "2",
  "coefficients": {
    "intercept":     <float>,
    "mu_slope":      <float>,
    "sin_doy":       <float>,
    "cos_doy":       <float>,
    "sin_doy2":      <float>,
    "cos_doy2":      <float>,
    "var_intercept": <float>,
    "var_slope":     <float>,
    "var_sin_doy":   <float>,
    "var_cos_doy":   <float>
  },
  "feature_spec": [
    "intercept", "mu_slope", "sin_doy", "cos_doy", "sin_doy2", "cos_doy2",
    "var_intercept", "var_slope", "var_sin_doy", "var_cos_doy"
  ],
  "regime": null,
  "distribution_family": "gaussian",
  "station": "<ICAO>",
  "target": "<max|min>",
  "fitted_date": "<YYYY-MM-DD>",
  "training_n": <int>,
  "crps_score": <float>,
  "fallback_from": null,
  "_provenance": {
    "source": "<emitter id>",
    "training_window": ["<YYYY-MM-DD>", "<YYYY-MM-DD>"],
    "n_stations": <int>,
    "n_targets": <int>,
    "fitter_version": "<v1|v1.5>",
    ...
  }
}
```

Fields `schema_version` through `fallback_from` are produced by
`EMOSParamsV2` (we serialise via `dataclasses.asdict`). The
`_provenance` block is bookkeeping only — it is not consumed by the
runtime predictor (`shared.calibration.emos.predict` only needs
`coefficients.{intercept, mu_slope, var_intercept, var_slope}` for
v1-compat, and `EMOSParamsV2` exposes those as the `.a/.b/.c/.d`
properties).

**Drop-in compatibility constraint.** v1.5 must produce JSON that
`EMOSParamsV2` round-trips identically (same keys, same types,
same ordering of `feature_spec`). The runtime loader
(`shared.calibration.emos.predict` / Stage-1 `predict_seasonal`)
must work on v1.5 artifacts without any code change — only the path
on disk differs.

## 5. Output Path (v1 vs v1.5)

| | v1 | v1.5 |
|---|---|---|
| Artifact dir | `data/backtest/results/stage1_live_source_d1_refit/params_to_ship/` | `models/emos_v1_5/` |
| Per-(s,t) file | `<STATION>_<target>.json` | `<STATION>_<target>.json` |
| Manifest | (none) | `manifest.json` (provenance: train window, git SHA, file list) |
| Log | (stdout only) | `models/emos_v1_5/fit.log` (file + stdout) |

## 6. Test Fixtures We Can Reuse

* `tests/shared/calibration/v2/test_seasonal.py` — exercises
  `fit_seasonal` end-to-end with synthetic data; we reuse its
  `_make_data` helper pattern in our smoke test.
* `data/backtest/full_1yr/consolidated/consolidated.parquet` —
  the 1-year clean training set (10,980 rows × 6 cols:
  `station, target, date, ensemble_mean, ensemble_std, obs`).
  This is the input the validation harness feeds into both the v1
  reference fit and the v1.5 fitter to prove byte-for-byte equivalence.

## 7. Diff Surface — v1 vs v1.5

| Aspect | v1 | v1.5 | Same? |
|---|---|---|---|
| Math (mean / variance / loss) | Stage-1 Seasonal NGR + FIX-V2-PRIORS ridges | identical | YES |
| Optimizer | L-BFGS-B, ftol=1e-10, maxiter=500 | identical | YES |
| Bounds | `SeasonalEMOSConfig` defaults | identical | YES |
| Initial point | β=[0,1,0,0,0,0], γ=[1,1,0,0] | identical | YES |
| Output schema | `EMOSParamsV2` JSON, schema_version="2" | identical | YES |
| Output dir | `data/backtest/results/.../params_to_ship/` | `models/emos_v1_5/` | NO (intentional) |
| Training window | 1yr (e.g. 2024-04-19 → 2025-04-19) | 5yr (2020-09-23 → 2025-12-31) | NO (intentional) |
| Data sources | `data/backtest/full_1yr/consolidated/...` | `s3://kalshibot4-staging/training_samples/_5yr_ingestion/...` | NO (intentional) |
| Underlying fitter call | `fit_seasonal(...)` | `fit_seasonal(...)` (same import) | YES |

So the v1.5 deltas are: **wider window, S3 data loader, new output dir**.
Everything else — math, optimiser, bounds, schema, file format —
is bit-identical to v1.
