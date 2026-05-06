"""Tests for forecast-skill harness in walk_forward_v2.forecast_skill."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from scripts.backtest.walk_forward_v2.forecast_skill import (
    _crps_gaussian,
    compute_forecast_skill,
)


def _numerical_crps_gaussian(mu: float, sigma: float, obs: float) -> float:
    """Numerical CRPS via integration of (F(x) - 1[x>=obs])^2."""
    grid = np.linspace(mu - 8 * sigma, mu + 8 * sigma, 8001)
    f = norm.cdf(grid, loc=mu, scale=sigma)
    indicator = (grid >= obs).astype(float)
    return float(np.trapz((f - indicator) ** 2, grid))


def test_crps_closed_form_matches_numerical() -> None:
    rng = np.random.default_rng(42)
    for _ in range(8):
        mu = float(rng.uniform(-5, 5))
        sigma = float(rng.uniform(0.2, 3.0))
        obs = float(rng.uniform(mu - 4 * sigma, mu + 4 * sigma))
        closed = float(_crps_gaussian(np.array([mu]), np.array([sigma]), np.array([obs]))[0])
        numerical = _numerical_crps_gaussian(mu, sigma, obs)
        assert abs(closed - numerical) < 5e-3, f"mu={mu} sigma={sigma} obs={obs}: {closed} vs {numerical}"


def test_crps_monotonic_in_residual() -> None:
    """CRPS grows when |obs − mu| grows."""
    mu, sigma = 0.0, 1.0
    crps_at_zero = float(_crps_gaussian(np.array([mu]), np.array([sigma]), np.array([0.0]))[0])
    crps_at_two = float(_crps_gaussian(np.array([mu]), np.array([sigma]), np.array([2.0]))[0])
    assert crps_at_two > crps_at_zero


def _toy_consolidated_and_calibrated(n_dates: int = 20, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows_consolidated = []
    rows_calibrated = []
    dates = pd.date_range("2026-01-01", periods=n_dates, freq="D").strftime("%Y-%m-%d")
    for date in dates:
        for station in ("KSEA", "KDEN"):
            for target in ("high", "low"):
                mu = float(rng.normal(50, 10))
                sigma = float(rng.uniform(2, 5))
                obs = float(mu + rng.normal(0, sigma))
                rows_consolidated.append(
                    {
                        "station": station,
                        "target": target,
                        "date": date,
                        "ensemble_mean": mu + rng.normal(0, 0.5),
                        "ensemble_std": sigma + rng.uniform(-0.2, 0.2),
                        "obs": obs,
                    }
                )
                rows_calibrated.append(
                    {
                        "station": station,
                        "target": target,
                        "date": date,
                        "mu_cal": mu,
                        "sigma_cal": sigma,
                    }
                )
    return pd.DataFrame(rows_consolidated), pd.DataFrame(rows_calibrated)


def test_compute_forecast_skill_returns_all_sections() -> None:
    df, cal = _toy_consolidated_and_calibrated()
    report = compute_forecast_skill(df, cal, fold_idx=0)
    assert not report.crps_per_pair.empty
    assert "mean_crps" in report.crps_per_pair.columns
    assert not report.crps_per_fold.empty
    assert not report.brier_by_decile.empty
    assert not report.coverage.empty
    assert report.decile_0_to_0_1["n"] >= 0
    assert not report.per_station_month_bias.empty
    assert "n_rows" in report.summary


def test_coverage_within_tolerance_for_well_calibrated() -> None:
    df, cal = _toy_consolidated_and_calibrated(n_dates=200, seed=7)
    report = compute_forecast_skill(df, cal)
    cov = report.coverage.set_index("nominal")
    for nominal, row in cov.iterrows():
        assert abs(row["empirical"] - nominal) < 0.05, f"{nominal}: empirical={row['empirical']}"


def test_join_loss_reported_when_calibration_misses_rows() -> None:
    df, cal = _toy_consolidated_and_calibrated(n_dates=10)
    cal = cal.iloc[: len(cal) // 2].copy()  # half the rows
    report = compute_forecast_skill(df, cal)
    assert report.summary["join_loss"] > 0


def test_missing_columns_raise_clearly() -> None:
    df = pd.DataFrame({"station": ["A"], "target": ["high"], "date": ["2026-01-01"]})
    cal = pd.DataFrame({"station": ["A"], "target": ["high"], "date": ["2026-01-01"], "mu_cal": [1.0], "sigma_cal": [1.0]})
    with pytest.raises(ValueError, match="missing columns"):
        compute_forecast_skill(df, cal)
