"""§4.1a-v2 gap-fill EMOS fitter.

Fits Stage-1 seasonal EMOS for each (station, target) in the gap-window
consolidated.parquet, using prior history from Stage-2 microclimate
(preferred) or Stage-1 seasonal (fallback). Predicts on the 14 gap days
2026-04-21 → 2026-05-04 and writes a predictions parquet matching the
schema expected by ``section4_concat_predictions.py``.

Inputs
------
* ``data/backtest/section4_gap_fill/consolidated.parquet``
  (196 rows: station, target, date, ensemble_mean, ensemble_std, obs)
* ``data/backtest/results/phase3_20260504_stage2_fixed/stage2_microclimate/predictions.parquet``
* ``data/backtest/results/phase2_20260504/stage1_seasonal/predictions.parquet``

Output
------
``data/backtest/results/section4_gap_20260421_20260504/predictions.parquet``
schema: [date, station, target, fold_idx, ensemble_mean, ensemble_std,
mu_cal, sigma_cal, obs, crps, distribution_family]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from kalshibot4.shared.calibration.v2.seasonal import (
    fit_seasonal,
    predict_seasonal,
)
from scripts.backtest.metrics import crps_gaussian_batch

REPO_ROOT = Path(__file__).resolve().parents[2]

GAP_CONSOLIDATED = REPO_ROOT / "data/backtest/section4_gap_fill/consolidated.parquet"
STAGE2_PRED = (
    REPO_ROOT
    / "data/backtest/results/phase3_20260504_stage2_fixed/stage2_microclimate/predictions.parquet"
)
STAGE1_PRED = (
    REPO_ROOT
    / "data/backtest/results/phase2_20260504/stage1_seasonal/predictions.parquet"
)
OUT_PATH = (
    REPO_ROOT
    / "data/backtest/results/section4_gap_20260421_20260504/predictions.parquet"
)

GAP_FOLD_IDX = 999  # sentinel for §4.1a-v2 gap-fill rows
DISTRIBUTION_FAMILY = "gaussian"

OUTPUT_COLUMNS = [
    "date",
    "station",
    "target",
    "fold_idx",
    "ensemble_mean",
    "ensemble_std",
    "mu_cal",
    "sigma_cal",
    "obs",
    "crps",
    "distribution_family",
]


def _doy(dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(dates).dt.dayofyear.to_numpy()


def main() -> int:
    gap = pd.read_parquet(GAP_CONSOLIDATED)
    gap["date"] = pd.to_datetime(gap["date"])

    stage2 = pd.read_parquet(STAGE2_PRED)
    stage2["date"] = pd.to_datetime(stage2["date"])
    stage1 = pd.read_parquet(STAGE1_PRED)
    stage1["date"] = pd.to_datetime(stage1["date"])

    out_rows: list[dict] = []
    fit_summary: list[str] = []

    for (station, target), grp in gap.groupby(["station", "target"], sort=True):
        grp = grp.sort_values("date").reset_index(drop=True)

        s2 = stage2[
            (stage2["station"] == station) & (stage2["target"] == target)
        ]
        s1 = stage1[
            (stage1["station"] == station) & (stage1["target"] == target)
        ]
        # fit_seasonal requires >= 50 samples (5 × 10 params); take Stage-2
        # if it clears the floor, otherwise fall back to Stage-1.
        if len(s2) >= 50:
            hist = s2[["date", "ensemble_mean", "ensemble_std", "obs"]].copy()
            src = f"stage2 (n={len(s2)})"
        elif len(s1) >= 50:
            hist = s1[["date", "ensemble_mean", "ensemble_std", "obs"]].copy()
            src = f"stage1 (n={len(s1)})"
        else:
            avail = max(len(s2), len(s1))
            fit_summary.append(
                f"  SKIP {station}/{target}: insufficient history (best={avail})"
            )
            continue

        hist = hist.dropna(
            subset=["ensemble_mean", "ensemble_std", "obs"]
        ).reset_index(drop=True)
        if len(hist) < 50:
            fit_summary.append(
                f"  SKIP {station}/{target}: post-dropna n={len(hist)}"
            )
            continue

        train_mu = hist["ensemble_mean"].to_numpy(dtype=float)
        train_sd = hist["ensemble_std"].to_numpy(dtype=float)
        train_doy = _doy(hist["date"])
        train_obs = hist["obs"].to_numpy(dtype=float)

        try:
            params = fit_seasonal(
                ensemble_mean=train_mu,
                ensemble_std=train_sd,
                doy=train_doy,
                observations=train_obs,
                station=station,
                target=target,
                fitted_date="2026-05-04",
            )
        except (ValueError, RuntimeError) as exc:
            fit_summary.append(
                f"  FAIL fit {station}/{target} (n={len(hist)} src={src}): {exc}"
            )
            continue

        gap_doy = _doy(grp["date"])
        mu_cals: list[float] = []
        sigma_cals: list[float] = []
        for em, es, d in zip(
            grp["ensemble_mean"].to_numpy(dtype=float),
            grp["ensemble_std"].to_numpy(dtype=float),
            gap_doy,
            strict=True,
        ):
            mu, sigma = predict_seasonal(
                ensemble_mean=float(em),
                ensemble_std=float(es),
                doy=int(d),
                params=params,
            )
            mu_cals.append(float(mu))
            sigma_cals.append(float(sigma))

        mu_cal_arr = np.asarray(mu_cals, dtype=float)
        sigma_cal_arr = np.asarray(sigma_cals, dtype=float)
        obs_arr = grp["obs"].to_numpy(dtype=float)
        crps_arr = crps_gaussian_batch(mu_cal_arr, sigma_cal_arr, obs_arr)

        for i, row in grp.iterrows():
            out_rows.append(
                {
                    "date": row["date"],
                    "station": station,
                    "target": target,
                    "fold_idx": GAP_FOLD_IDX,
                    "ensemble_mean": float(row["ensemble_mean"]),
                    "ensemble_std": float(row["ensemble_std"]),
                    "mu_cal": mu_cal_arr[i],
                    "sigma_cal": sigma_cal_arr[i],
                    "obs": float(row["obs"]),
                    "crps": float(crps_arr[i]),
                    "distribution_family": DISTRIBUTION_FAMILY,
                }
            )
        fit_summary.append(
            f"  OK   {station}/{target} src={src}, predicted {len(grp)} rows, "
            f"mean CRPS={crps_arr.mean():.3f}"
        )

    if not out_rows:
        raise RuntimeError("No gap rows fit — aborting (would write empty parquet).")

    out = pd.DataFrame(out_rows, columns=OUTPUT_COLUMNS)
    out = out.sort_values(["station", "target", "date"]).reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    print(f"wrote {len(out):,} rows → {OUT_PATH}")
    print(
        f"  date range: {out['date'].min().date()} → {out['date'].max().date()}"
    )
    print(f"  stations:   {sorted(out['station'].unique())}")
    print(f"  mean CRPS:  {out['crps'].mean():.3f}")
    print(f"  NaN counts: {out[['mu_cal', 'sigma_cal', 'crps']].isna().sum().to_dict()}")
    print("Per-(station,target) fit summary:")
    for line in fit_summary:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
