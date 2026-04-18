"""Unit tests for `kalshibot4.shared.calibration.emos` — CRPS helpers,
`predict`, and `score`. No optimizer here; that lives under Agent 3."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from kalshibot4.shared.calibration.emos import (
    EPSILON,
    crps_gaussian,
    crps_gaussian_batch,
    predict,
    score,
)
from kalshibot4.shared.models import CalibratedForecast, EMOSParams


def test_crps_gaussian_is_zero_for_perfect_forecast():
    # Near-deterministic forecast centered on observation → CRPS ~ 0.
    assert crps_gaussian(50.0, 1e-6, 50.0) == pytest.approx(0.0, abs=1e-4)


def test_crps_gaussian_equals_abs_error_when_sigma_nonpositive():
    # Fallback branch for degenerate sigma.
    assert crps_gaussian(70.0, 0.0, 65.0) == 5.0
    assert crps_gaussian(70.0, -1.0, 75.0) == 5.0


def test_crps_gaussian_batch_matches_scalar():
    mus = np.array([70.0, 60.0, 80.0])
    sigmas = np.array([2.0, 3.0, 1.5])
    obs = np.array([72.0, 58.0, 81.0])
    batch = crps_gaussian_batch(mus, sigmas, obs)
    scalars = np.array([crps_gaussian(m, s, o) for m, s, o in zip(mus, sigmas, obs, strict=True)])
    assert np.allclose(batch, scalars)


def test_crps_gaussian_batch_floors_sigma_at_epsilon():
    # Zero sigma input must not divide-by-zero.
    mus = np.array([70.0])
    sigmas = np.array([0.0])
    obs = np.array([70.0])
    result = crps_gaussian_batch(mus, sigmas, obs)
    assert np.isfinite(result).all()


def test_predict_applies_linear_mean_and_variance_correction():
    params = EMOSParams(a=2.0, b=1.1, c=0.5, d=1.2, station="KNYC", target="max")
    forecast = predict(ensemble_mean=70.0, ensemble_std=2.0, params=params)
    assert isinstance(forecast, CalibratedForecast)
    # mu_cal = 2.0 + 1.1*70 = 79.0
    assert forecast.mu_cal == pytest.approx(79.0)
    # sigma_cal^2 = 0.5 + 1.2*4 = 5.3 → sigma_cal ≈ 2.302
    assert forecast.sigma_cal == pytest.approx(np.sqrt(5.3))
    assert forecast.station == "KNYC"
    assert forecast.grand_ensemble_mean == 70.0
    assert forecast.grand_ensemble_std == 2.0


def test_predict_enforces_sigma_floor():
    # Params that would produce negative variance → floor at EPSILON.
    params = EMOSParams(a=0.0, b=1.0, c=-100.0, d=0.1)
    forecast = predict(ensemble_mean=70.0, ensemble_std=1.0, params=params)
    assert forecast.sigma_cal == pytest.approx(np.sqrt(EPSILON))


def test_predict_output_probs_are_in_unit_interval():
    params = EMOSParams(a=0.0, b=1.0, c=1.0, d=1.0)
    forecast = predict(ensemble_mean=75.0, ensemble_std=3.0, params=params)
    p = forecast.prob_above(80.0)
    assert 0.0 < p < 1.0
    assert forecast.prob_above(80.0) + forecast.prob_below(80.0) == pytest.approx(1.0)


def test_score_returns_expected_keys_and_finite_values():
    rng = np.random.default_rng(42)
    n = 60
    ensemble_means = rng.normal(75.0, 3.0, n)
    ensemble_stds = np.full(n, 2.0)
    # "Truth" drawn from the calibrated distribution → tight CRPS.
    observations = ensemble_means + rng.normal(0.0, 2.0, n)

    params = EMOSParams(a=0.0, b=1.0, c=0.0, d=1.0)
    out = score(ensemble_means, ensemble_stds, observations, params)

    assert set(out.keys()) == {"crps", "bias", "sharpness", "brier_scores", "reliability"}
    assert np.isfinite(out["crps"])
    assert out["crps"] > 0
    # Sharpness = mean sigma after calibration; with c=0, d=1 → ~2.0
    assert out["sharpness"] == pytest.approx(2.0, abs=0.05)
    # Bias should be near zero for the synthetic setup
    assert abs(out["bias"]) < 1.0
    # All requested thresholds present
    assert set(out["brier_scores"].keys()) == {"32F", "70F", "75F", "80F", "85F", "90F", "95F"}


def test_prob_above_monotone_decreasing():
    """P(X > t) must be non-increasing as t rises; CDF monotonicity guard."""
    params = EMOSParams(a=0.0, b=1.0, c=1.0, d=1.0)
    forecast = predict(ensemble_mean=75.0, ensemble_std=3.0, params=params)
    probs = [forecast.prob_above(t) for t in range(60, 91, 5)]
    for earlier, later in itertools.pairwise(probs):
        assert later <= earlier + 1e-12


def test_prob_below_monotone_increasing():
    params = EMOSParams(a=0.0, b=1.0, c=1.0, d=1.0)
    forecast = predict(ensemble_mean=75.0, ensemble_std=3.0, params=params)
    probs = [forecast.prob_below(t) for t in range(60, 91, 5)]
    for earlier, later in itertools.pairwise(probs):
        assert later + 1e-12 >= earlier


def test_score_custom_brier_thresholds():
    rng = np.random.default_rng(0)
    n = 30
    params = EMOSParams(a=0.0, b=1.0, c=1.0, d=1.0)
    out = score(
        rng.normal(70, 2, n),
        np.full(n, 2.0),
        rng.normal(70, 2, n),
        params,
        brier_thresholds=(65, 75),
    )
    assert set(out["brier_scores"].keys()) == {"65F", "75F"}
