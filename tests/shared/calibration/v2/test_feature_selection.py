"""Smoke tests for PHASE_C3 backward-stepwise AIC feature selection."""

from __future__ import annotations

import numpy as np
import pytest

from kalshibot4.shared.calibration.v2.feature_selection import (
    _aic_from_fit,
    _gaussian_loglik,
    select_features_aic,
)
from kalshibot4.shared.calibration.v2.microclimate import fit_microclimate
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig


def _make_synthetic_dataset(n: int = 200, k_mu: int = 3, k_var: int = 2, seed: int = 7):
    rng = np.random.default_rng(seed)
    doy = rng.uniform(1, 365, n)
    ens_mean = rng.normal(15.0, 5.0, n)
    ens_std = rng.uniform(1.0, 3.0, n)
    extra_mu = rng.normal(0.0, 1.0, (n, k_mu))
    extra_var = rng.normal(0.0, 1.0, (n, k_var))
    # Only the first mu extra and first var extra are "informative".
    true_signal = 0.5 * extra_mu[:, 0]
    true_noise_scale = 0.5 + 0.1 * np.abs(extra_var[:, 0])
    obs = ens_mean + true_signal + rng.normal(0.0, true_noise_scale, n)
    return ens_mean, ens_std, doy, obs, extra_mu, extra_var


def test_gaussian_loglik_handles_zero_sigma():
    obs = np.array([1.0, 2.0])
    mu = np.array([1.0, 2.0])
    sigma = np.array([0.0, 0.0])  # would blow up if not floored
    ll = _gaussian_loglik(obs, mu, sigma)
    assert np.isfinite(ll)


def test_select_features_aic_runs_and_returns_valid_indices():
    ens_mean, ens_std, doy, obs, extra_mu, extra_var = _make_synthetic_dataset()
    params, kept_mu, kept_var = select_features_aic(
        ensemble_mean=ens_mean,
        ensemble_std=ens_std,
        doy=doy,
        observations=obs,
        extra_mu_features=extra_mu,
        extra_var_features=extra_var,
        station="ksmoke",
        target="max",
        fitted_date="2026-05-05",
    )
    assert params is not None
    # All kept indices must be valid original column positions.
    assert all(0 <= i < extra_mu.shape[1] for i in kept_mu)
    assert all(0 <= j < extra_var.shape[1] for j in kept_var)
    # And the coefficient dict must only contain extras whose orig idx is kept.
    for key in params.coefficients:
        if key.startswith("extra_mu_"):
            idx = int(key.split("_")[-1])
            assert idx in kept_mu, f"extra_mu_{idx} kept but not in kept_mu={kept_mu}"
        if key.startswith("extra_var_"):
            idx = int(key.split("_")[-1])
            assert idx in kept_var, f"extra_var_{idx} kept but not in kept_var={kept_var}"


def test_select_features_drops_pure_noise_extras():
    """With many useless covariates, AIC should prune at least one."""
    n = 200
    rng = np.random.default_rng(11)
    doy = rng.uniform(1, 365, n)
    ens_mean = rng.normal(15.0, 5.0, n)
    ens_std = rng.uniform(1.0, 3.0, n)
    # Five pure-noise mu features, three pure-noise var features.
    extra_mu = rng.normal(0.0, 1.0, (n, 5))
    extra_var = rng.normal(0.0, 1.0, (n, 3))
    # Truth is purely seasonal.
    obs = ens_mean + 0.5 * np.sin(2 * np.pi * doy / 365) + rng.normal(0, 1.5, n)

    params, kept_mu, kept_var = select_features_aic(
        ensemble_mean=ens_mean,
        ensemble_std=ens_std,
        doy=doy,
        observations=obs,
        extra_mu_features=extra_mu,
        extra_var_features=extra_var,
        station="knoise",
        target="max",
        fitted_date="2026-05-05",
    )
    assert params is not None
    # We expect strictly fewer than (5+3) = 8 extras kept on pure noise.
    total_kept = len(kept_mu) + len(kept_var)
    assert total_kept < 8, f"AIC failed to prune any of 8 noise features, kept {total_kept}"


def test_microclimate_with_feature_select_gate(monkeypatch):
    """When STAGE2_FEATURE_SELECT=1 and STAGE2_VAR_FEATURES=1, fit_microclimate
    should run the AIC selector and still return a valid EMOSParamsV2."""
    monkeypatch.setenv("STAGE2_VAR_FEATURES", "1")
    monkeypatch.setenv("STAGE2_FEATURE_SELECT", "1")

    n = 200
    rng = np.random.default_rng(13)
    doy = rng.uniform(1, 365, n).astype(float)
    ens_mean = rng.normal(15.0, 5.0, n)
    ens_std = rng.uniform(1.0, 3.0, n)
    obs = ens_mean + rng.normal(0.0, 1.5, n)

    # Build feature_data dict for KNYC. Use random data; the selector
    # should still complete without error.
    n_pts = n
    feature_data = {
        "temperature_2m": rng.normal(15.0, 5.0, n_pts),
        "dew_point_2m": rng.normal(10.0, 4.0, n_pts),
        "wind_speed_10m": rng.uniform(0.0, 10.0, n_pts),
        "wind_direction_10m": rng.uniform(0.0, 360.0, n_pts),
        "cloud_cover": rng.uniform(0.0, 100.0, n_pts),
        "wind_speed_850hPa": rng.uniform(0.0, 30.0, n_pts),
        "wind_direction_850hPa": rng.uniform(0.0, 360.0, n_pts),
        "temperature_850hPa": rng.normal(5.0, 3.0, n_pts),
        "geopotential_height_850hPa": rng.normal(1500.0, 50.0, n_pts),
    }

    params = fit_microclimate(
        ensemble_mean=ens_mean,
        ensemble_std=ens_std,
        doy=doy,
        observations=obs,
        station="KNYC",
        feature_data=feature_data,
        target="max",
        fitted_date="2026-05-05",
        config=SeasonalEMOSConfig(no_old_coefs_factor=1.0),
    )
    # Sanity check schema
    assert params is not None
    assert "intercept" in params.coefficients
    assert "mu_slope" in params.coefficients
    assert "var_intercept" in params.coefficients
    assert "var_slope" in params.coefficients
    # The seasonal harmonics must always be present.
    for k in ("sin_doy", "cos_doy", "sin_doy2", "cos_doy2",
              "var_sin_doy", "var_cos_doy"):
        assert k in params.coefficients


def test_select_no_extras_returns_seasonal_fit():
    """With no extras at all, the selector should still return a valid fit."""
    n = 200
    rng = np.random.default_rng(17)
    doy = rng.uniform(1, 365, n)
    ens_mean = rng.normal(15.0, 5.0, n)
    ens_std = rng.uniform(1.0, 3.0, n)
    obs = ens_mean + rng.normal(0.0, 1.5, n)

    params, kept_mu, kept_var = select_features_aic(
        ensemble_mean=ens_mean,
        ensemble_std=ens_std,
        doy=doy,
        observations=obs,
        extra_mu_features=None,
        extra_var_features=None,
        station="kbare",
        target="max",
        fitted_date="2026-05-05",
    )
    assert params is not None
    assert kept_mu == []
    assert kept_var == []
    # Basic seasonal coefs all present.
    for k in ("intercept", "mu_slope", "var_intercept", "var_slope"):
        assert k in params.coefficients
