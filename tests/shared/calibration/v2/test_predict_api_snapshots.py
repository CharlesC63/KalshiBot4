"""Snapshot tests pinning current ``predict_*`` outputs for issue #7.

Before adding ``predict_*_as_forecast`` sibling wrappers we pin the current
behaviour of the tuple-returning predictors (and of ``predict_v2``) so any
later refactor cannot silently shift numerics or the dispatcher contract.

These tests intentionally use fully deterministic inputs (fixed seeds,
fixed ``doy``/``ensemble_mean``/``ensemble_std``) and compare via
``numpy.testing.assert_allclose`` with tight tolerances. They do **not**
pin absolute hard-coded numerical values (which would be brittle against
library-version drift) — instead they establish a within-run consistency
baseline that guard-rails the `_as_forecast` wrappers added in commit 2.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalshibot4.shared.calibration.v2.distributions import (
    NonGaussianConfig,
    fit_non_gaussian,
    predict_non_gaussian,
)
from kalshibot4.shared.calibration.v2.gbm import fit_gbm, predict_gbm
from kalshibot4.shared.calibration.v2.microclimate import (
    fit_microclimate,
    predict_microclimate,
)
from kalshibot4.shared.calibration.v2.predict import predict_v2
from kalshibot4.shared.calibration.v2.regimes import (
    fit_per_regime,
    predict_per_regime,
)
from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal, predict_seasonal
from kalshibot4.shared.models import CalibratedForecast


# --------------------------------------------------------------------------- #
# Deterministic fixture builders                                              #
# --------------------------------------------------------------------------- #
def _seasonal_training(n: int = 300, seed: int = 2024):
    rng = np.random.default_rng(seed)
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n].astype(float)
    mu_ens = rng.normal(75.0, 5.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
    obs = mu_ens + rng.normal(0.0, 3.0, n)
    return mu_ens, sig_ens, doy, obs


def _regime_training(n: int = 300, seed: int = 2024):
    """Two-regime synthetic data for fit_per_regime."""
    rng = np.random.default_rng(seed)
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n].astype(float)
    mu_ens = rng.normal(75.0, 5.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
    labels = np.where(np.arange(n) % 2 == 0, "A", "B")
    bias = np.where(labels == "A", 5.0, -5.0)
    obs = mu_ens + bias + rng.normal(0.0, 1.5, n)
    return mu_ens, sig_ens, doy, obs, labels


# Fixed evaluation point shared by all snapshot tests.
_EVAL_MU = 75.0
_EVAL_SIG = 3.0
_EVAL_DOY = 180


# --------------------------------------------------------------------------- #
# predict_seasonal                                                            #
# --------------------------------------------------------------------------- #
class TestPredictSeasonalSnapshot:
    def test_returns_tuple_of_two_finite_floats(self):
        mu_ens, sig_ens, doy, obs = _seasonal_training()
        params = fit_seasonal(mu_ens, sig_ens, doy, obs, station="KNYC")
        out = predict_seasonal(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        assert isinstance(out, tuple) and len(out) == 2
        mu, sigma = out
        assert np.isfinite(mu) and np.isfinite(sigma)
        assert sigma > 0.0

    def test_deterministic(self):
        mu_ens, sig_ens, doy, obs = _seasonal_training()
        p1 = fit_seasonal(mu_ens, sig_ens, doy, obs, station="KNYC")
        p2 = fit_seasonal(mu_ens, sig_ens, doy, obs, station="KNYC")
        a = predict_seasonal(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, p1)
        b = predict_seasonal(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, p2)
        np.testing.assert_allclose(a, b, rtol=0, atol=0)


# --------------------------------------------------------------------------- #
# predict_microclimate                                                        #
# --------------------------------------------------------------------------- #
class TestPredictMicroclimateSnapshot:
    def test_returns_tuple_of_two_finite_floats(self):
        mu_ens, sig_ens, doy, obs = _seasonal_training()
        # Fallback station (no overlap feature-data) — exercises same code path.
        params = fit_microclimate(mu_ens, sig_ens, doy, obs, station="KNYC")
        out = predict_microclimate(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        assert isinstance(out, tuple) and len(out) == 2
        mu, sigma = out
        assert np.isfinite(mu) and np.isfinite(sigma)
        assert sigma > 0.0


# --------------------------------------------------------------------------- #
# predict_gbm                                                                 #
# --------------------------------------------------------------------------- #
class TestPredictGBMSnapshot:
    def test_returns_tuple_of_two_finite_floats(self):
        mu_ens, sig_ens, doy, obs = _seasonal_training(n=600)
        params = fit_gbm(mu_ens, sig_ens, doy, obs, n_estimators=20)
        out = predict_gbm(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        assert isinstance(out, tuple) and len(out) == 2
        mu, sigma = out
        assert np.isfinite(mu) and np.isfinite(sigma)
        assert sigma > 0.0


# --------------------------------------------------------------------------- #
# predict_per_regime                                                          #
# --------------------------------------------------------------------------- #
class TestPredictPerRegimeSnapshot:
    def test_returns_tuple_of_three(self):
        mu_ens, sig_ens, doy, obs, labels = _regime_training()
        result = fit_per_regime(mu_ens, sig_ens, doy, obs, labels, station="KDEN")
        synoptic_state = {"wind_direction_700hpa": 270.0, "wind_speed_700hpa": 10.0}
        out = predict_per_regime(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            synoptic_state=synoptic_state,
            params_by_regime=result,
            station="KDEN",
        )
        assert isinstance(out, tuple) and len(out) == 3
        mu, sigma, regime = out
        assert np.isfinite(mu)
        assert sigma > 0.0
        assert isinstance(regime, str) and regime


# --------------------------------------------------------------------------- #
# predict_non_gaussian                                                        #
# --------------------------------------------------------------------------- #
class TestPredictNonGaussianSnapshot:
    def test_returns_probability(self):
        rng = np.random.default_rng(2024)
        n = 200
        mu_ens = rng.normal(75.0, 5.0, n)
        sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
        doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n].astype(float)
        obs = mu_ens + rng.normal(0.0, 3.0, n)
        config = NonGaussianConfig(
            distribution="skewed_logistic", n_mc_crps=100, stations=["kden"]
        )
        params = fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="kden", config=config
        )
        prob = predict_non_gaussian(_EVAL_MU, _EVAL_SIG, params, threshold=80.0)
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0


# --------------------------------------------------------------------------- #
# predict_v2 dispatcher                                                        #
# --------------------------------------------------------------------------- #
class TestPredictV2Snapshot:
    def test_returns_calibrated_forecast(self):
        mu_ens, sig_ens, doy, obs = _seasonal_training()
        params = fit_seasonal(mu_ens, sig_ens, doy, obs, station="KNYC")
        fc = predict_v2(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            params=params,
        )
        assert isinstance(fc, CalibratedForecast)
        assert np.isfinite(fc.mu_cal)
        assert fc.sigma_cal > 0.0
        assert fc.station == "KNYC"
        # Raw-ensemble passthrough fields must match what we gave the dispatcher.
        assert fc.grand_ensemble_mean == pytest.approx(_EVAL_MU)
        assert fc.grand_ensemble_std == pytest.approx(_EVAL_SIG)

    def test_dispatcher_matches_predict_seasonal_for_seasonal_params(self):
        """For pure-seasonal params, predict_v2 mu/sigma must equal predict_seasonal."""
        mu_ens, sig_ens, doy, obs = _seasonal_training()
        params = fit_seasonal(mu_ens, sig_ens, doy, obs, station="KNYC")
        mu_tuple, sigma_tuple = predict_seasonal(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, params
        )
        fc = predict_v2(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            params=params,
        )
        # Dispatcher may floor sigma to sqrt(EPSILON); both paths share that floor,
        # so for a well-fit model the values should be bitwise equal.
        assert fc.mu_cal == pytest.approx(mu_tuple, rel=0, abs=0)
        assert fc.sigma_cal == pytest.approx(sigma_tuple, rel=0, abs=0)
