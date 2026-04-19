"""Unit tests for backtest metrics.

Verifies CRPS against properscoring reference, Brier scores, and PIT.
All tests use synthetic data only — no network calls.
"""

from __future__ import annotations

# Make scripts/ importable.
import pathlib

# Import backtest metrics (local module, not kalshibot4).
import sys

import numpy as np
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.metrics import (  # noqa: E402
    bias as metrics_bias,
)
from scripts.backtest.metrics import (  # noqa: E402
    brier_score,
    crps_gaussian_batch,
    crps_sample_batch,
    crpss,
    mae,
    pit_chi_squared,
    pit_values,
    reliability_diagram_data,
    sharpness,
)

RNG = np.random.default_rng(42)
N = 200

MUS = RNG.normal(70, 5, N)
SIGMAS = np.abs(RNG.normal(3, 0.5, N)) + 0.5
OBS = MUS + RNG.normal(0, 3, N)  # roughly calibrated observations


class TestCRPS:
    def test_crps_nonnegative(self):
        crps = crps_gaussian_batch(MUS, SIGMAS, OBS)
        assert np.all(crps >= 0), "CRPS must be non-negative."

    def test_crps_against_properscoring(self):
        """CRPS matches properscoring.crps_gaussian within 1e-6."""
        try:
            import properscoring
        except ImportError:
            pytest.skip("properscoring not installed")

        crps_ours = crps_gaussian_batch(MUS[:20], SIGMAS[:20], OBS[:20])
        crps_ref = properscoring.crps_gaussian(OBS[:20], MUS[:20], SIGMAS[:20])
        np.testing.assert_allclose(crps_ours, crps_ref, atol=1e-5, rtol=1e-5)

    def test_crps_perfect_forecast_is_small(self):
        """A nearly perfect forecast has very low CRPS."""
        mu_perf = OBS.copy()
        sig_perf = np.full(N, 0.01)
        crps_perf = crps_gaussian_batch(mu_perf, sig_perf, OBS)
        crps_bad = crps_gaussian_batch(MUS, SIGMAS, OBS)
        assert np.mean(crps_perf) < np.mean(crps_bad)

    def test_crpss_positive_for_good_model(self):
        """CRPSS > 0 when model CRPS < baseline CRPS."""
        crps_model = crps_gaussian_batch(MUS, SIGMAS, OBS)
        # Climatology baseline: constant mean/std
        mu_clim = np.full(N, np.mean(OBS))
        sig_clim = np.full(N, np.std(OBS))
        crps_base = crps_gaussian_batch(mu_clim, sig_clim, OBS)
        ss = crpss(crps_model, crps_base)
        assert ss > 0, f"CRPSS should be positive for a better model: {ss:.4f}"

    def test_crpss_zero_for_identical(self):
        crps_vals = crps_gaussian_batch(MUS, SIGMAS, OBS)
        ss = crpss(crps_vals, crps_vals)
        assert abs(ss) < 1e-10

    def test_crps_sample_close_to_gaussian(self):
        """Sample-based CRPS approximates Gaussian closed-form for large ensembles."""
        rng = np.random.default_rng(0)
        n_test = 50
        mus_t = MUS[:n_test]
        sigmas_t = SIGMAS[:n_test]
        obs_t = OBS[:n_test]

        # Draw 500 samples per forecast from the Gaussian.
        samples = rng.normal(mus_t[:, None], sigmas_t[:, None], (n_test, 500))
        crps_s = crps_sample_batch(samples, obs_t)
        crps_g = crps_gaussian_batch(mus_t, sigmas_t, obs_t)
        # Should agree within 10% on average.
        rel_err = abs(np.mean(crps_s) - np.mean(crps_g)) / np.mean(crps_g)
        assert rel_err < 0.10, f"Sample vs Gaussian CRPS relative error too large: {rel_err:.3f}"


class TestBrier:
    def test_brier_nonnegative(self):
        bs = brier_score(MUS, SIGMAS, OBS, thresholds=[70, 80])
        for key, val in bs.items():
            assert 0 <= val <= 1, f"Brier score out of [0,1]: {key}={val}"

    def test_brier_perfect_forecast(self):
        """Perfect prob forecasts → very low Brier scores."""
        # Set all forecasts to 0 at a threshold well above all obs.
        mus_low = np.full(N, 0.0)
        sigs_low = np.full(N, 0.01)
        obs_low = np.full(N, -10.0)
        bs = brier_score(mus_low, sigs_low, obs_low, thresholds=[70])
        assert bs["70F"] < 0.01, f"Brier score should be near 0: {bs['70F']}"

    def test_brier_keys(self):
        thresholds = [32, 70, 75, 80, 85, 90, 95]
        bs = brier_score(MUS, SIGMAS, OBS, thresholds=thresholds)
        for t in thresholds:
            assert f"{t}F" in bs


class TestPIT:
    def test_pit_uniform_for_calibrated(self):
        """PIT should be approximately U[0,1] for calibrated forecasts."""
        # Generate obs from the forecast distributions.
        rng = np.random.default_rng(7)
        obs_cal = rng.normal(MUS, SIGMAS)
        pit = pit_values(MUS, SIGMAS, obs_cal)
        assert pit.min() >= 0.0
        assert pit.max() <= 1.0

        _chi2_stat, p_value = pit_chi_squared(pit)
        # p-value should be large (cannot reject uniformity) for calibrated.
        assert p_value > 0.01, (
            f"PIT chi-squared p={p_value:.4f} too low for calibrated forecast."
        )

    def test_pit_not_uniform_for_biased(self):
        """Biased forecasts produce non-uniform PIT."""
        mus_biased = MUS + 20.0  # large positive bias
        pit = pit_values(mus_biased, SIGMAS, OBS)
        _chi2_stat, p_value = pit_chi_squared(pit)
        # PIT should be far from uniform; p-value should be very small.
        assert p_value < 0.05, (
            f"Biased forecast PIT p-value too high: {p_value:.4f}"
        )

    def test_reliability_diagram_shape(self):
        rel = reliability_diagram_data(MUS, SIGMAS, OBS, threshold=80.0, n_bins=10)
        assert len(rel["forecast_prob"]) == 10
        assert len(rel["observed_freq"]) == 10


class TestSummaryMetrics:
    def test_sharpness_positive(self):
        s = sharpness(SIGMAS)
        assert s > 0

    def test_bias_sign(self):
        mus_high = MUS + 10
        b = metrics_bias(mus_high, OBS)
        assert b > 0, "Positive bias expected for inflated forecasts."

    def test_mae_nonneg(self):
        m = mae(MUS, OBS)
        assert m >= 0
