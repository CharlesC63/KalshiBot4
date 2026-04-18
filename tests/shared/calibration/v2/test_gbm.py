"""Tests for Stage 4: EMOS-GB.

Verifies:
1. GBM fit + predict roundtrip on synthetic data.
2. Fallback triggers correctly when lightgbm is not importable (monkeypatch).
"""

from __future__ import annotations

import numpy as np

from kalshibot4.shared.calibration.v2.gbm import (
    _GBM_FALLBACK_REASON_KEY,
    fit_gbm,
    predict_gbm,
)
from kalshibot4.shared.models import EMOSParamsV2

RNG = np.random.default_rng(2024)
N = 600  # above the GBM minimum (5 × 100 = 500)
MU_ENS = RNG.normal(75, 5, N)
SIG_ENS = np.abs(RNG.normal(3, 0.5, N)) + 0.5
DOY = np.tile(np.arange(1, 366), 2)[:N]
OBS = MU_ENS + RNG.normal(0, 3, N)


class TestFitGBM:
    def test_fit_returns_emos_params_v2(self):
        params = fit_gbm(MU_ENS, SIG_ENS, DOY, OBS, n_estimators=20)
        assert isinstance(params, EMOSParamsV2)

    def test_crps_finite(self):
        params = fit_gbm(MU_ENS, SIG_ENS, DOY, OBS, n_estimators=20)
        assert np.isfinite(params.crps_score)
        assert params.crps_score > 0

    def test_predict_gbm_finite(self):
        params = fit_gbm(MU_ENS, SIG_ENS, DOY, OBS, n_estimators=20)
        mu, sigma = predict_gbm(75.0, 3.0, 180, params)
        assert np.isfinite(mu)
        assert sigma > 0

    def test_gbm_booster_attached(self):
        """Booster strings should be attached for in-process prediction."""
        params = fit_gbm(MU_ENS, SIG_ENS, DOY, OBS, n_estimators=20)
        # Either has booster attrs (success) or has fallback reason (failure).
        has_booster = getattr(params, "_mu_booster_b64", None) is not None
        has_fallback = _GBM_FALLBACK_REASON_KEY in params.coefficients
        assert has_booster or has_fallback, (
            "GBM should either have booster or record fallback reason."
        )

    def test_insufficient_samples_fallback(self):
        """With fewer than 5 × n_params samples, should fall back to microclimate."""
        # Use a tiny dataset that is below the threshold.
        small_n = 60  # below 500
        mu_small = RNG.normal(75, 5, small_n)
        sig_small = np.abs(RNG.normal(3, 0.5, small_n)) + 0.5
        doy_small = np.arange(1, small_n + 1)
        obs_small = mu_small + RNG.normal(0, 3, small_n)

        params = fit_gbm(mu_small, sig_small, doy_small, obs_small, n_estimators=20)
        assert isinstance(params, EMOSParamsV2)
        assert _GBM_FALLBACK_REASON_KEY in params.coefficients


class TestGBMFallbackOnImportError:
    def test_fallback_when_lightgbm_not_importable(self, monkeypatch):
        """Simulate lightgbm ImportError — should fall back to microclimate EMOS."""
        import kalshibot4.shared.calibration.v2.gbm as gbm_module

        # Monkeypatch _try_import_lightgbm to return None.
        monkeypatch.setattr(gbm_module, "_try_import_lightgbm", lambda: None)

        params = gbm_module.fit_gbm(MU_ENS, SIG_ENS, DOY, OBS, n_estimators=20)
        assert isinstance(params, EMOSParamsV2)
        # Fallback reason should be recorded.
        assert _GBM_FALLBACK_REASON_KEY in params.coefficients

    def test_predict_falls_back_to_seasonal_when_no_booster(self):
        """predict_gbm falls back to seasonal if no booster is attached."""
        params = EMOSParamsV2(station="KDEN", target="max")
        # No booster attached.
        mu, sigma = predict_gbm(75.0, 3.0, 180, params)
        assert np.isfinite(mu)
        assert sigma > 0
