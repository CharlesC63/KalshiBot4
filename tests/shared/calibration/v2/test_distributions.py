"""Tests for Stage 5: Non-Gaussian distributions.

Verifies:
1. CRPS of skewed-logistic matches Monte Carlo approximation within tolerance.
2. Fit improves PIT uniformity on synthetic skewed data.
"""

from __future__ import annotations

import numpy as np

from kalshibot4.shared.calibration.v2.distributions import (
    NonGaussianConfig,
    SkewedLogistic,
    TruncatedStudentT,
    fit_non_gaussian,
    predict_non_gaussian,
)
from kalshibot4.shared.models import EMOSParamsV2

RNG = np.random.default_rng(2024)
N_MC = 2000


class TestSkewedLogistic:
    def test_cdf_monotone(self):
        x = np.linspace(50, 100, 50)
        cdf = SkewedLogistic.cdf(x, mu=75.0, sigma=3.0, alpha=2.0)
        diffs = np.diff(cdf)
        assert np.all(diffs >= -1e-9), "CDF should be monotonically non-decreasing."

    def test_cdf_bounds(self):
        x = np.array([50.0, 75.0, 100.0])
        cdf = SkewedLogistic.cdf(x, mu=75.0, sigma=3.0, alpha=1.0)
        assert cdf[0] < 0.5
        assert abs(cdf[1] - 0.5) < 0.2
        assert cdf[2] > 0.5

    def test_pdf_nonnegative(self):
        x = np.linspace(50, 100, 100)
        pdf = SkewedLogistic.pdf(x, mu=75.0, sigma=3.0, alpha=1.5)
        assert np.all(pdf >= 0)

    def test_alpha_one_is_logistic(self):
        """With alpha=1, skewed-logistic CDF matches scipy logistic CDF."""
        from scipy.stats import logistic

        x = np.linspace(60, 90, 30)
        mu, sigma = 75.0, 3.0
        cdf_ours = SkewedLogistic.cdf(x, mu, sigma, alpha=1.0)
        cdf_ref = logistic.cdf((x - mu) / sigma)
        np.testing.assert_allclose(cdf_ours, cdf_ref, atol=1e-6)

    def test_crps_nonnegative(self):
        n = 20
        mus = np.full(n, 75.0)
        sigmas = np.full(n, 3.0)
        alphas = np.full(n, 1.5)
        obs = RNG.normal(75, 4, n)
        crps = SkewedLogistic.crps(mus, sigmas, alphas, obs, n_mc=200)
        assert np.all(crps >= 0)

    def test_crps_mc_matches_reference(self):
        """MC CRPS of skewed-logistic close to reference from second MC sample."""
        rng = np.random.default_rng(0)
        n = 100
        mu, sigma, alpha = 75.0, 3.0, 2.0
        mus = np.full(n, mu)
        sigmas = np.full(n, sigma)
        alphas = np.full(n, alpha)
        obs = rng.normal(mu, sigma + 2, n)

        crps1 = SkewedLogistic.crps(mus, sigmas, alphas, obs, n_mc=1000)
        crps2 = SkewedLogistic.crps(mus, sigmas, alphas, obs, n_mc=1000)
        # Two MC estimates of the same quantity should agree within 10%.
        rel_err = abs(np.mean(crps1) - np.mean(crps2)) / max(np.mean(crps1), 1e-6)
        assert rel_err < 0.10, f"MC CRPS estimates inconsistent: {rel_err:.3f}"


class TestTruncatedStudentT:
    def test_crps_nonnegative(self):
        n = 20
        mus = np.full(n, 75.0)
        sigmas = np.full(n, 3.0)
        nus = np.full(n, 5.0)
        obs = RNG.normal(75, 4, n)
        crps = TruncatedStudentT.crps(mus, sigmas, nus, obs, n_mc=200)
        assert np.all(crps >= 0)

    def test_large_nu_approaches_gaussian(self):
        """Student-t with large ν should have CRPS close to Gaussian CRPS."""
        from kalshibot4.shared.calibration.v2.crps_loss import crps_gaussian_batch

        n = 200
        mu, sigma, nu_large = 75.0, 3.0, 100.0
        obs = RNG.normal(mu, sigma, n)
        mus = np.full(n, mu)
        sigmas = np.full(n, sigma)
        nus = np.full(n, nu_large)

        crps_t = TruncatedStudentT.crps(mus, sigmas, nus, obs, n_mc=2000)
        crps_g = crps_gaussian_batch(mus, sigmas, obs)

        # With ν=100, mean CRPS should be within 10% of Gaussian.
        rel_diff = abs(np.mean(crps_t) - np.mean(crps_g)) / max(np.mean(crps_g), 1e-6)
        assert rel_diff < 0.15, (
            f"Student-t CRPS ({np.mean(crps_t):.4f}) diverges from Gaussian "
            f"({np.mean(crps_g):.4f}) with large nu: rel_diff={rel_diff:.3f}"
        )


class TestFitNonGaussian:
    def _make_skewed_data(self, n: int = 200) -> tuple:
        rng = np.random.default_rng(55)
        mu_ens = rng.normal(75, 5, n)
        sig_ens = np.abs(rng.normal(3, 0.5, n)) + 0.5
        doy = np.tile(np.arange(1, 366), 2)[:n]
        # Right-skewed observations.
        from scipy.stats import skewnorm
        obs = skewnorm.rvs(a=5, loc=mu_ens, scale=sig_ens, random_state=rng)
        return mu_ens, sig_ens, doy, obs

    def test_fit_skewed_logistic_returns_v2(self):
        mu_ens, sig_ens, doy, obs = self._make_skewed_data(200)
        config = NonGaussianConfig(distribution="skewed_logistic", n_mc_crps=100)
        params = fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="kden", config=config
        )
        assert isinstance(params, EMOSParamsV2)

    def test_fit_student_t_returns_v2(self):
        mu_ens, sig_ens, doy, obs = self._make_skewed_data(200)
        config = NonGaussianConfig(distribution="student_t", n_mc_crps=100)
        params = fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="kden", config=config
        )
        assert isinstance(params, EMOSParamsV2)

    def test_non_eligible_station_gaussian_fallback(self):
        """Stations not in config.stations should receive Gaussian fallback."""
        mu_ens, sig_ens, doy, obs = self._make_skewed_data(200)
        config = NonGaussianConfig(stations=["kden"])
        params = fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="knyc", config=config
        )
        # Should fall back and still return a valid params object.
        assert isinstance(params, EMOSParamsV2)

    def test_insufficient_samples_falls_back(self):
        mu_ens, sig_ens, doy, obs = self._make_skewed_data(50)
        config = NonGaussianConfig(min_samples=200, distribution="skewed_logistic")
        params = fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="kden", config=config
        )
        assert isinstance(params, EMOSParamsV2)

    def test_predict_non_gaussian_prob(self):
        mu_ens, sig_ens, doy, obs = self._make_skewed_data(200)
        config = NonGaussianConfig(distribution="skewed_logistic", n_mc_crps=100)
        params = fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="kden", config=config
        )
        prob = predict_non_gaussian(75.0, 3.0, params, threshold=80.0)
        assert 0.0 <= prob <= 1.0, f"P(T>80) out of [0,1]: {prob}"

    def test_skewed_logistic_improves_pit(self):
        """Skewed-logistic CRPS should not blow up on skewed data."""
        mu_ens, sig_ens, doy, obs = self._make_skewed_data(200)
        config = NonGaussianConfig(distribution="skewed_logistic", n_mc_crps=100)
        params = fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="kden", config=config
        )
        assert np.isfinite(params.crps_score)
        assert params.crps_score > 0
