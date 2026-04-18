"""Unit tests for `kalshibot4.agents.emos_refit.fit` — the L-BFGS-B optimizer.

These tests check that `fit()` actually recovers a known bias on synthetic
data and that the degenerate-input branches behave safely.
"""

from __future__ import annotations

import numpy as np

from kalshibot4.agents.emos_refit.fit import (
    MIN_TRAINING_SAMPLES,
    CalibrationHealth,
    RefitDecision,
    fit,
)
from kalshibot4.shared.calibration.emos import predict
from kalshibot4.shared.models import EMOSParams


def test_fit_returns_defaults_when_training_set_too_small():
    n = MIN_TRAINING_SAMPLES - 1
    params = fit(
        ensemble_means=np.full(n, 70.0),
        ensemble_stds=np.full(n, 2.0),
        observations=np.full(n, 70.0),
        station="KNYC",
        target="max",
    )
    assert isinstance(params, EMOSParams)
    # Defaults (a=0, b=1, c=1, d=1) come back when fit is skipped.
    assert params.a == 0.0
    assert params.b == 1.0
    assert params.training_n == n
    assert params.station == "KNYC"
    assert params.target == "max"


def test_fit_recovers_known_positive_bias():
    # Synthetic setup: model forecasts mean=70 but truth is consistently warmer.
    # A well-fit EMOS should produce a ≈ +5 (lift the mean up) or b > 1.
    rng = np.random.default_rng(7)
    n = 60
    ensemble_means = rng.normal(70.0, 3.0, n)
    ensemble_stds = np.full(n, 2.0)
    # Truth = forecast + 5°F bias + small noise
    observations = ensemble_means + 5.0 + rng.normal(0.0, 1.0, n)

    params = fit(ensemble_means, ensemble_stds, observations, station="KNYC")

    # The fitted mean correction (a + b*mu_ens) should land near obs on average.
    corrected_means = params.a + params.b * ensemble_means
    residual = float(np.mean(corrected_means - observations))
    assert abs(residual) < 0.5, f"Residual bias too large: {residual:.3f}"

    # CRPS should be small after calibration
    assert params.crps_score < 2.0
    assert params.training_n == n
    assert params.fitted_date != ""


def test_fit_params_work_through_predict():
    # End-to-end: fit → predict round-trips without crashing and produces
    # a sane calibrated forecast.
    rng = np.random.default_rng(11)
    n = 50
    means = rng.normal(72.0, 2.5, n)
    stds = np.full(n, 1.8)
    obs = means + rng.normal(0.0, 2.0, n)

    params = fit(means, stds, obs)
    forecast = predict(72.0, 1.8, params)

    assert np.isfinite(forecast.mu_cal)
    assert forecast.sigma_cal > 0
    # prob_above + prob_below at any threshold sum to 1
    assert forecast.prob_above(70.0) + forecast.prob_below(70.0) == 1.0


def test_calibration_health_and_refit_decision_are_plain_dataclasses():
    h = CalibrationHealth(station="KNYC", target="max", status="GREEN")
    assert h.status == "GREEN"
    r = RefitDecision(should_refit=True, reason="initial")
    assert r.should_refit and r.reason == "initial"
