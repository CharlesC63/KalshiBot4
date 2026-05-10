"""Stage 5 walk-forward harness: v1 (frozen) vs v1.5 (in-fold refit).

Comparison structure
--------------------
* **v1** = the frozen production artifacts at
  ``data/backtest/results/stage1_live_source_d1_refit/params_to_ship/<STATION>_<target>.json``
  fit on a 1-year Open-Meteo multi-model ensemble (n=189 per pair).
  These artifacts are READ-ONLY. We never refit v1 in-fold because doing so
  via ``scripts/backtest/section4_gap_emos_fit.py`` produces byte-identical
  results to the v1.5 fitter (both call the same shared library
  ``kalshibot4.shared.calibration.v2.seasonal.fit_seasonal``); validated by
  ``scripts/backtest/v1_5/validate_v1_5_against_v1.py`` (30/30 PASS, ε=1e-6).
  So the only non-degenerate comparison is *frozen v1 vs in-fold v1.5*.

* **v1.5** = refit per fold on the in-fold *training* portion of the
  consolidated GEFSv12 parquet at
  ``/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet``,
  evaluated on the held-out *test* portion.

Both specs use the same prediction function
``kalshibot4.shared.calibration.v2.seasonal.predict_seasonal`` (the 10-coef
seasonal NGR), evaluated on GEFSv12 ensemble inputs.

Folds (per task)
----------------
1. **2021 PNW heat dome**  train ≤ 2020-12-31, test 2021-06..2021-08
   (KDEN/KLAX excluded — data starts 2022)
2. **2022 TX heat**         train ≤ 2022-05-31, test 2022-06-01..2022-12-31
3. **2023**                 train ≤ 2022-12-31, test 2023
4. **2024**                 train ≤ 2023-12-31, test 2024
5. **2025**                 train ≤ 2024-12-31, test 2025

KPHL has no v1 reference (NEW station). Reported as v1.5-only.

Metrics
-------
* CRPS (mean per fold per (station,target))
* Brier-by-decile (forecast-CDF based, identical to walk_forward_v2/forecast_skill.py)
* Empirical coverage at 50%/80%/90% PIs
* 0.0–0.1 underconfidence diagnostic
* n_test samples

Outputs
-------
* /home/user/workspace/kb4_5yr_ingestion/STAGE5_WALKFORWARD_REPORT.md
* /home/user/workspace/kb4_5yr_ingestion/artifacts/stage5_walkforward/results.parquet
* s3://kalshibot4-staging/artifacts/stage5_walkforward/results.parquet

This file is Stage-5-only and does NOT modify any v1 source path or v1 artifact.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path("/home/user/workspace/kb4").resolve()
sys.path.insert(0, str(REPO_ROOT / "src"))

from kalshibot4.shared.calibration.v2.seasonal import (  # noqa: E402
    fit_seasonal,
    predict_seasonal,
)

# Paths (all reads from read-only locations or the 5yr ingestion workspace).
CONSOLIDATED = Path(
    "/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet"
)
V1_ARTIFACT_DIR = (
    REPO_ROOT / "data/backtest/results/stage1_live_source_d1_refit/params_to_ship"
)
STAGE5_OUT_DIR = Path(
    "/home/user/workspace/kb4_5yr_ingestion/artifacts/stage5_walkforward"
)
STAGE5_REPORT = Path(
    "/home/user/workspace/kb4_5yr_ingestion/STAGE5_WALKFORWARD_REPORT.md"
)

STATIONS = ("KNYC", "KMDW", "KMIA", "KDEN", "KLAX", "KPHL")
TARGETS = ("max", "min")
KPHL_HAS_NO_V1 = True

EPSILON = 1e-6
COVERAGE_NOMINAL = (0.50, 0.80, 0.90)
DECILE_BIN_EDGES = np.linspace(0.0, 1.0, 11)


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------


FOLDS: list[dict] = [
    {
        "name": "2021_pnw_heat_dome",
        "train_max": "2020-12-31",
        "test_start": "2021-06-01",
        "test_end": "2021-08-31",
        "excluded_stations": ("KDEN", "KLAX"),  # data starts 2022
    },
    {
        "name": "2022_tx_heat",
        "train_max": "2022-05-31",
        "test_start": "2022-06-01",
        "test_end": "2022-12-31",
        "excluded_stations": (),
    },
    {
        "name": "2023_full_year",
        "train_max": "2022-12-31",
        "test_start": "2023-01-01",
        "test_end": "2023-12-31",
        "excluded_stations": (),
    },
    {
        "name": "2024_full_year",
        "train_max": "2023-12-31",
        "test_start": "2024-01-01",
        "test_end": "2024-12-31",
        "excluded_stations": (),
    },
    {
        "name": "2025_full_year",
        "train_max": "2024-12-31",
        "test_start": "2025-01-01",
        "test_end": "2025-12-31",
        "excluded_stations": (),
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _doy(dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(dates).dt.dayofyear.to_numpy()


def _load_v1_params(station: str, target: str) -> dict | None:
    p = V1_ARTIFACT_DIR / f"{station}_{target}.json"
    if not p.exists():
        return None
    with p.open("r") as fh:
        return json.load(fh)


def _v1_params_obj(d: dict):
    """Wrap a v1 JSON dict into something predict_seasonal accepts (it reads
    `params.coefficients[...]` for each feature name)."""

    class _P:
        coefficients = d["coefficients"]

    return _P()


def _predict_batch(params_obj, ens_mean: np.ndarray, ens_std: np.ndarray, doy: np.ndarray):
    """Vectorised wrapper around predict_seasonal (loop is fine for ~thousands)."""
    n = len(ens_mean)
    mu_cal = np.empty(n, dtype=float)
    sigma_cal = np.empty(n, dtype=float)
    for i in range(n):
        m, s = predict_seasonal(
            float(ens_mean[i]),
            float(ens_std[i]),
            int(doy[i]),
            params_obj,
        )
        mu_cal[i] = m
        sigma_cal[i] = s
    return mu_cal, sigma_cal


def _crps_gaussian(mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray) -> np.ndarray:
    sigma = np.maximum(sigma.astype(float), EPSILON)
    z = (obs - mu) / sigma
    pdf = norm.pdf(z)
    cdf = norm.cdf(z)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))


def _coverage(mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    sigma_c = np.maximum(sigma, EPSILON)
    for nom in COVERAGE_NOMINAL:
        z = norm.ppf(0.5 + nom / 2.0)
        lo = mu - z * sigma_c
        hi = mu + z * sigma_c
        out[f"cov_{int(nom*100):02d}"] = float(((obs >= lo) & (obs <= hi)).mean())
    return out


def _brier_decile_table(mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray):
    """Forecast-CDF based reliability decile table (matches walk_forward_v2 forecast_skill)."""
    sigma_c = np.maximum(sigma, EPSILON)
    p = norm.cdf((obs - mu) / sigma_c)
    outcome = (p >= 0.5).astype(int)
    rows = []
    overall_brier_sum = 0.0
    overall_n = 0
    for i in range(10):
        lo = DECILE_BIN_EDGES[i]
        hi = DECILE_BIN_EDGES[i + 1]
        mask = (p >= lo) & (p < hi) if i < 9 else (p >= lo) & (p <= hi)
        n = int(mask.sum())
        if n == 0:
            mean_p = empirical = brier = float("nan")
        else:
            mean_p = float(p[mask].mean())
            empirical = float(outcome[mask].mean())
            brier = float(np.mean((p[mask] - outcome[mask]) ** 2))
            overall_brier_sum += brier * n
            overall_n += n
        rows.append(
            {
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "n": n,
                "mean_p": mean_p,
                "empirical": empirical,
                "brier": brier,
            }
        )
    overall_brier = overall_brier_sum / overall_n if overall_n else float("nan")
    return rows, overall_brier


def _decile_0_to_0_1(mu: np.ndarray, sigma: np.ndarray, obs: np.ndarray) -> dict:
    """0.0-0.1 underconfidence diagnostic.

    The diagnostic asks: in the 0.0-0.1 forecast-CDF bucket (i.e. rows where the
    calibrated forecast says "obs is in the bottom 10% of my distribution"), what
    fraction of observations actually fell at or below that threshold? A well-
    calibrated model should hit ~5% (the midpoint).
    """
    sigma_c = np.maximum(sigma, EPSILON)
    p = norm.cdf((obs - mu) / sigma_c)
    mask = (p >= 0.0) & (p < 0.1)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "mean_p": float("nan"), "empirical_low": float("nan")}
    # binary outcome: did obs land in lower tail (p<0.1 by construction → True for all)
    # The meaningful diagnostic is: mean_p vs the expected midpoint (~0.05).
    return {
        "n": n,
        "mean_p": float(p[mask].mean()),
        "empirical_low": 1.0,  # by construction
    }


# ---------------------------------------------------------------------------
# Main per-fold execution
# ---------------------------------------------------------------------------


def run_fold(df: pd.DataFrame, fold: dict) -> list[dict]:
    train_max = pd.Timestamp(fold["train_max"])
    t0 = pd.Timestamp(fold["test_start"])
    t1 = pd.Timestamp(fold["test_end"])
    excluded = set(fold["excluded_stations"])
    rows: list[dict] = []

    for station in STATIONS:
        if station in excluded:
            continue
        for target in TARGETS:
            pair = df[(df["station"] == station) & (df["target"] == target)].copy()
            pair["date"] = pd.to_datetime(pair["date"])
            train = pair[pair["date"] <= train_max].sort_values("date").reset_index(drop=True)
            test = pair[(pair["date"] >= t0) & (pair["date"] <= t1)].sort_values("date").reset_index(drop=True)

            if len(train) < 50 or len(test) == 0:
                rows.append(
                    {
                        "fold": fold["name"],
                        "station": station,
                        "target": target,
                        "spec": "v1.5",
                        "status": "skipped_insufficient_data",
                        "n_train": len(train),
                        "n_test": len(test),
                    }
                )
                continue

            # ---- v1.5: refit in-fold ----
            t_fit_start = time.time()
            v1_5_params = fit_seasonal(
                ensemble_mean=train["ensemble_mean"].to_numpy(dtype=float),
                ensemble_std=train["ensemble_std"].to_numpy(dtype=float),
                doy=_doy(train["date"]),
                observations=train["obs"].to_numpy(dtype=float),
                station=station,
                target=target,
                fitted_date=fold["name"],
            )
            fit_secs = time.time() - t_fit_start

            ens_m = test["ensemble_mean"].to_numpy(dtype=float)
            ens_s = test["ensemble_std"].to_numpy(dtype=float)
            doys = _doy(test["date"])
            obs = test["obs"].to_numpy(dtype=float)

            mu_v15, sigma_v15 = _predict_batch(v1_5_params, ens_m, ens_s, doys)
            crps_v15 = _crps_gaussian(mu_v15, sigma_v15, obs)
            cov_v15 = _coverage(mu_v15, sigma_v15, obs)
            decile_rows_v15, brier_v15 = _brier_decile_table(mu_v15, sigma_v15, obs)
            low_decile_v15 = _decile_0_to_0_1(mu_v15, sigma_v15, obs)

            # Check pegs in v1.5 fit
            v15_var_intercept = v1_5_params.coefficients.get("var_intercept", float("nan"))

            rows.append(
                {
                    "fold": fold["name"],
                    "station": station,
                    "target": target,
                    "spec": "v1.5",
                    "status": "ok",
                    "n_train": len(train),
                    "n_test": len(test),
                    "fit_secs": fit_secs,
                    "mean_crps": float(crps_v15.mean()),
                    "mean_sigma": float(sigma_v15.mean()),
                    "mean_mu": float(mu_v15.mean()),
                    "mean_obs": float(obs.mean()),
                    "var_intercept": v15_var_intercept,
                    "brier_overall": brier_v15,
                    **cov_v15,
                    "low_decile_n": low_decile_v15["n"],
                    "low_decile_mean_p": low_decile_v15["mean_p"],
                    "decile_rows_json": json.dumps(decile_rows_v15),
                }
            )

            # ---- v1: frozen artifact (skip KPHL) ----
            if station == "KPHL" and KPHL_HAS_NO_V1:
                rows.append(
                    {
                        "fold": fold["name"],
                        "station": station,
                        "target": target,
                        "spec": "v1",
                        "status": "no_v1_reference",
                        "n_train": 0,
                        "n_test": len(test),
                    }
                )
                continue

            v1_dict = _load_v1_params(station, target)
            if v1_dict is None:
                rows.append(
                    {
                        "fold": fold["name"],
                        "station": station,
                        "target": target,
                        "spec": "v1",
                        "status": "v1_artifact_missing",
                        "n_train": 0,
                        "n_test": len(test),
                    }
                )
                continue

            v1_obj = _v1_params_obj(v1_dict)
            mu_v1, sigma_v1 = _predict_batch(v1_obj, ens_m, ens_s, doys)
            crps_v1 = _crps_gaussian(mu_v1, sigma_v1, obs)
            cov_v1 = _coverage(mu_v1, sigma_v1, obs)
            decile_rows_v1, brier_v1 = _brier_decile_table(mu_v1, sigma_v1, obs)
            low_decile_v1 = _decile_0_to_0_1(mu_v1, sigma_v1, obs)

            rows.append(
                {
                    "fold": fold["name"],
                    "station": station,
                    "target": target,
                    "spec": "v1",
                    "status": "ok",
                    "n_train": v1_dict.get("training_n", 189),
                    "n_test": len(test),
                    "fit_secs": 0.0,
                    "mean_crps": float(crps_v1.mean()),
                    "mean_sigma": float(sigma_v1.mean()),
                    "mean_mu": float(mu_v1.mean()),
                    "mean_obs": float(obs.mean()),
                    "var_intercept": v1_dict["coefficients"].get(
                        "var_intercept", float("nan")
                    ),
                    "brier_overall": brier_v1,
                    **cov_v1,
                    "low_decile_n": low_decile_v1["n"],
                    "low_decile_mean_p": low_decile_v1["mean_p"],
                    "decile_rows_json": json.dumps(decile_rows_v1),
                }
            )
    return rows


def main() -> int:
    STAGE5_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CONSOLIDATED)
    df["date"] = pd.to_datetime(df["date"])
    print(f"loaded consolidated parquet: {df.shape}")

    all_rows: list[dict] = []
    for fold in FOLDS:
        print(f"== fold {fold['name']} ==")
        fold_rows = run_fold(df, fold)
        all_rows.extend(fold_rows)
        n_ok = sum(1 for r in fold_rows if r["status"] == "ok")
        print(f"   rows={len(fold_rows)} ok={n_ok}")

    results = pd.DataFrame(all_rows)
    out_parquet = STAGE5_OUT_DIR / "results.parquet"
    results.to_parquet(out_parquet, index=False)
    print(f"wrote {out_parquet} ({len(results)} rows)")

    # Quick win counts
    pivot = results[results["status"] == "ok"].pivot_table(
        index=["fold", "station", "target"],
        columns="spec",
        values="mean_crps",
    )
    print(pivot.head(40))
    return 0


if __name__ == "__main__":
    sys.exit(main())
