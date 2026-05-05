"""Tests for PHASE_D pooled-Student-t shape parameter."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import t as student_t

from kalshibot4.shared.calibration.v2.pooled_skew_t import (
    NU_MAX,
    NU_MIN,
    crps_gaussian_match,
    crps_student_t,
    fit_pooled_nu,
    per_pair_skew_t_gain,
    predict_skew_t_prob_above,
    standardize_residuals,
)


def test_fit_pooled_nu_recovers_known_nu():
    """Generate residuals from t(5), MLE should recover ν close to 5."""
    rng = np.random.default_rng(123)
    z = student_t.rvs(df=5.0, size=2000, random_state=rng)
    fit = fit_pooled_nu(z)
    # MLE should bracket the truth within reasonable error on n=2000.
    assert 3.5 <= fit.nu <= 7.5, f"nu={fit.nu}, expected ~5"
    # And should beat the Gaussian-NLL.
    assert fit.relative_improvement_vs_gaussian > 0.01


def test_fit_pooled_nu_gaussian_residuals_returns_high_nu():
    """Generate residuals from N(0,1), MLE should pick high ν (Gaussian-like)."""
    rng = np.random.default_rng(456)
    z = rng.standard_normal(2000)
    fit = fit_pooled_nu(z)
    # Should saturate near upper bound when residuals are truly Gaussian.
    assert fit.nu > 30.0, f"nu={fit.nu}, expected ν → high"
    # Improvement vs Gaussian should be tiny.
    assert abs(fit.relative_improvement_vs_gaussian) < 0.01


def test_fit_pooled_nu_handles_too_few_residuals():
    """Empty / tiny residual array should not crash."""
    fit = fit_pooled_nu(np.array([0.1, -0.2, 0.05]))
    assert fit.n_residuals == 3
    assert fit.nu == NU_MAX


def test_standardize_residuals_zero_sigma_floor():
    obs = np.array([1.0, 2.0])
    mu = np.array([1.0, 2.0])
    sigma = np.array([0.0, 0.0])
    z = standardize_residuals(obs, mu, sigma)
    assert np.all(np.isfinite(z))


def test_crps_student_t_matches_gaussian_at_high_nu():
    """At ν=NU_MAX, Student-t CRPS should be very close to Gaussian CRPS."""
    rng = np.random.default_rng(7)
    n = 100
    mu = rng.normal(15.0, 2.0, n)
    sigma = rng.uniform(1.0, 2.0, n)
    obs = mu + rng.normal(0, 1, n) * sigma

    crps_g = np.mean(crps_gaussian_match(mu, sigma, obs))
    crps_t = np.mean(crps_student_t(mu, sigma, NU_MAX, obs, n_mc=2000))
    rel_diff = abs(crps_t - crps_g) / crps_g
    # Should agree to within MC noise (~3%).
    assert rel_diff < 0.05, f"Gaussian-CRPS={crps_g}, t-CRPS={crps_t}"


def test_per_pair_gain_returns_finite_triple():
    rng = np.random.default_rng(9)
    n = 80
    mu = rng.normal(15.0, 2.0, n)
    sigma = rng.uniform(1.0, 2.0, n)
    obs = mu + sigma * student_t.rvs(df=5.0, size=n, random_state=rng) * np.sqrt(3.0 / 5.0)
    crps_g, crps_t, rel = per_pair_skew_t_gain(mu, sigma, obs, nu_global=5.0, n_mc=500)
    assert np.isfinite(crps_g) and np.isfinite(crps_t)
    assert -1.0 < rel < 1.0


def test_predict_skew_t_prob_above_in_unit_interval():
    """Result must always be in [0, 1] and limit to Gaussian as ν → ∞."""
    p = predict_skew_t_prob_above(mu_cal=15.0, sigma_cal=2.0, nu=5.0, threshold=14.0)
    assert 0.0 <= p <= 1.0

    # High ν → should approach Gaussian.
    from scipy.stats import norm
    p_t_high = predict_skew_t_prob_above(15.0, 2.0, NU_MAX, 14.0)
    p_g = float(1.0 - norm.cdf(-0.5))
    assert abs(p_t_high - p_g) < 0.01


def test_predict_skew_t_handles_zero_sigma():
    """sigma=0 should not crash (EPSILON floor)."""
    p = predict_skew_t_prob_above(mu_cal=15.0, sigma_cal=0.0, nu=5.0, threshold=14.0)
    assert 0.0 <= p <= 1.0


def test_crps_t_is_nonnegative():
    """CRPS must always be non-negative."""
    rng = np.random.default_rng(11)
    n = 50
    mu = rng.normal(0, 2, n)
    sigma = rng.uniform(0.5, 1.5, n)
    obs = mu + rng.normal(0, 1, n)
    crps = crps_student_t(mu, sigma, nu=5.0, obs=obs, n_mc=500)
    assert np.all(crps >= 0.0)


def test_pooled_nu_bounds_respected():
    """Even with extreme tails, MLE should stay within [NU_MIN, NU_MAX]."""
    rng = np.random.default_rng(13)
    # Very heavy tails — t(2.1) — should hit ν floor or near it.
    z = student_t.rvs(df=2.1, size=2000, random_state=rng)
    fit = fit_pooled_nu(z)
    assert NU_MIN <= fit.nu <= NU_MAX
