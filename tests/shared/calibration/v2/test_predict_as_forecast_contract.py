"""Contract tests for the ``predict_*_as_forecast`` sibling wrappers (#7).

For each sibling the contract is:

1. Return type is :class:`CalibratedForecast`.
2. The ``mu_cal`` / ``sigma_cal`` fields match the tuple-returning cousin
   byte-for-byte (modulo the shared ``sqrt(EPSILON)`` sigma floor applied
   by :func:`_make_forecast`).
3. Schema matches what :func:`predict_v2` would emit — raw-ensemble
   passthrough fields populated, ``params_used`` is the v1-compatible
   params object, ``station`` is carried through.
4. Invalid inputs that would make the tuple form raise also make the
   sibling raise the same exception class.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalshibot4.shared.calibration.v2.crps_loss import EPSILON
from kalshibot4.shared.calibration.v2.distributions import (
    NonGaussianConfig,
    fit_non_gaussian,
    predict_non_gaussian_as_forecast,
)
from kalshibot4.shared.calibration.v2.gbm import (
    fit_gbm,
    predict_gbm,
    predict_gbm_as_forecast,
)
from kalshibot4.shared.calibration.v2.microclimate import (
    fit_microclimate,
    predict_microclimate,
    predict_microclimate_as_forecast,
)
from kalshibot4.shared.calibration.v2.predict import predict_v2
from kalshibot4.shared.calibration.v2.regimes import (
    fit_per_regime,
    predict_per_regime,
    predict_per_regime_as_forecast,
)
from kalshibot4.shared.calibration.v2.seasonal import (
    fit_seasonal,
    predict_seasonal,
    predict_seasonal_as_forecast,
)
from kalshibot4.shared.models import CalibratedForecast


# --------------------------------------------------------------------------- #
# Deterministic fixtures                                                      #
# --------------------------------------------------------------------------- #
def _train_data(n: int = 300, seed: int = 2024):
    rng = np.random.default_rng(seed)
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n].astype(float)
    mu_ens = rng.normal(75.0, 5.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
    obs = mu_ens + rng.normal(0.0, 3.0, n)
    return mu_ens, sig_ens, doy, obs


def _regime_data(n: int = 300, seed: int = 2024):
    rng = np.random.default_rng(seed)
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n].astype(float)
    mu_ens = rng.normal(75.0, 5.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
    labels = np.where(np.arange(n) % 2 == 0, "A", "B")
    bias = np.where(labels == "A", 5.0, -5.0)
    obs = mu_ens + bias + rng.normal(0.0, 1.5, n)
    return mu_ens, sig_ens, doy, obs, labels


_EVAL_MU = 75.0
_EVAL_SIG = 3.0
_EVAL_DOY = 180

_SIGMA_FLOOR = float(np.sqrt(EPSILON))


def _approx_tuple_vs_forecast(mu_tuple, sigma_tuple, fc: CalibratedForecast):
    """Tuple predictors don't apply the sqrt(EPSILON) floor; the sibling does.

    For realistic fit+predict, sigma_tuple is well above the floor, so equality
    holds; but assert via the documented relationship to stay robust.
    """
    assert fc.mu_cal == pytest.approx(float(mu_tuple), rel=0, abs=0)
    assert fc.sigma_cal == pytest.approx(
        max(float(sigma_tuple), _SIGMA_FLOOR), rel=0, abs=0
    )


# --------------------------------------------------------------------------- #
# predict_seasonal_as_forecast                                                #
# --------------------------------------------------------------------------- #
class TestPredictSeasonalAsForecast:
    def _params(self):
        mu_ens, sig_ens, doy, obs = _train_data()
        return fit_seasonal(mu_ens, sig_ens, doy, obs, station="KNYC")

    def test_returns_calibrated_forecast(self):
        fc = predict_seasonal_as_forecast(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, self._params()
        )
        assert isinstance(fc, CalibratedForecast)

    def test_mu_sigma_match_tuple(self):
        params = self._params()
        mu, sigma = predict_seasonal(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        fc = predict_seasonal_as_forecast(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        _approx_tuple_vs_forecast(mu, sigma, fc)

    def test_matches_dispatcher_for_seasonal_params(self):
        params = self._params()
        fc_sibling = predict_seasonal_as_forecast(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, params
        )
        fc_dispatch = predict_v2(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            params=params,
        )
        assert fc_sibling.mu_cal == fc_dispatch.mu_cal
        assert fc_sibling.sigma_cal == fc_dispatch.sigma_cal
        assert fc_sibling.station == fc_dispatch.station
        assert fc_sibling.grand_ensemble_mean == fc_dispatch.grand_ensemble_mean
        assert fc_sibling.grand_ensemble_std == fc_dispatch.grand_ensemble_std

    def test_schema_fields_populated(self):
        fc = predict_seasonal_as_forecast(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, self._params()
        )
        assert fc.station == "KNYC"
        assert fc.grand_ensemble_mean == pytest.approx(_EVAL_MU)
        assert fc.grand_ensemble_std == pytest.approx(_EVAL_SIG)
        # params_used is v1-compatible (see CalibratedForecast contract).
        assert fc.params_used is not None

    def test_raises_on_invalid_params_like_tuple(self):
        """None params raises AttributeError in both tuple and sibling forms."""
        with pytest.raises(AttributeError):
            predict_seasonal(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, None)  # type: ignore[arg-type]
        with pytest.raises(AttributeError):
            predict_seasonal_as_forecast(
                _EVAL_MU, _EVAL_SIG, _EVAL_DOY, None  # type: ignore[arg-type]
            )


# --------------------------------------------------------------------------- #
# predict_microclimate_as_forecast                                            #
# --------------------------------------------------------------------------- #
class TestPredictMicroclimateAsForecast:
    def _params(self):
        mu_ens, sig_ens, doy, obs = _train_data()
        return fit_microclimate(mu_ens, sig_ens, doy, obs, station="KNYC")

    def test_returns_calibrated_forecast(self):
        fc = predict_microclimate_as_forecast(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, self._params()
        )
        assert isinstance(fc, CalibratedForecast)

    def test_mu_sigma_match_tuple(self):
        params = self._params()
        mu, sigma = predict_microclimate(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        fc = predict_microclimate_as_forecast(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, params
        )
        _approx_tuple_vs_forecast(mu, sigma, fc)

    def test_raises_on_invalid_params_like_tuple(self):
        with pytest.raises(AttributeError):
            predict_microclimate(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, None)  # type: ignore[arg-type]
        with pytest.raises(AttributeError):
            predict_microclimate_as_forecast(
                _EVAL_MU, _EVAL_SIG, _EVAL_DOY, None  # type: ignore[arg-type]
            )


# --------------------------------------------------------------------------- #
# predict_gbm_as_forecast                                                     #
# --------------------------------------------------------------------------- #
class TestPredictGBMAsForecast:
    def _params(self):
        mu_ens, sig_ens, doy, obs = _train_data(n=600)
        return fit_gbm(mu_ens, sig_ens, doy, obs, n_estimators=20)

    def test_returns_calibrated_forecast(self):
        fc = predict_gbm_as_forecast(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, self._params()
        )
        assert isinstance(fc, CalibratedForecast)

    def test_mu_sigma_match_tuple(self):
        params = self._params()
        mu, sigma = predict_gbm(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        fc = predict_gbm_as_forecast(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, params)
        _approx_tuple_vs_forecast(mu, sigma, fc)

    def test_matches_dispatcher_for_gbm_params(self):
        params = self._params()
        fc_sibling = predict_gbm_as_forecast(
            _EVAL_MU, _EVAL_SIG, _EVAL_DOY, params
        )
        fc_dispatch = predict_v2(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            params=params,
        )
        assert fc_sibling.mu_cal == fc_dispatch.mu_cal
        assert fc_sibling.sigma_cal == fc_dispatch.sigma_cal

    def test_raises_on_invalid_params_like_tuple(self):
        with pytest.raises(AttributeError):
            predict_gbm(_EVAL_MU, _EVAL_SIG, _EVAL_DOY, None)  # type: ignore[arg-type]
        with pytest.raises(AttributeError):
            predict_gbm_as_forecast(
                _EVAL_MU, _EVAL_SIG, _EVAL_DOY, None  # type: ignore[arg-type]
            )


# --------------------------------------------------------------------------- #
# predict_per_regime_as_forecast                                              #
# --------------------------------------------------------------------------- #
_SYNOPTIC_STATE = {"wind_direction_700hpa": 270.0, "wind_speed_700hpa": 10.0}


class TestPredictPerRegimeAsForecast:
    def _params_by_regime(self):
        mu_ens, sig_ens, doy, obs, labels = _regime_data()
        return fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN"
        )

    def test_returns_calibrated_forecast(self):
        fc = predict_per_regime_as_forecast(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            synoptic_state=_SYNOPTIC_STATE,
            params_by_regime=self._params_by_regime(),
            station="KDEN",
        )
        assert isinstance(fc, CalibratedForecast)

    def test_mu_sigma_match_tuple(self):
        params = self._params_by_regime()
        mu, sigma, _regime = predict_per_regime(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            synoptic_state=_SYNOPTIC_STATE,
            params_by_regime=params,
            station="KDEN",
        )
        fc = predict_per_regime_as_forecast(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            synoptic_state=_SYNOPTIC_STATE,
            params_by_regime=params,
            station="KDEN",
        )
        _approx_tuple_vs_forecast(mu, sigma, fc)

    def test_raises_on_missing_pooled_like_tuple(self):
        """Both tuple and sibling forms rely on the '_pooled' fallback key."""
        # Build a params_by_regime dict without the _pooled fallback.
        params = self._params_by_regime()
        broken = {k: v for k, v in params.items() if k != "_pooled"}
        with pytest.raises(KeyError):
            predict_per_regime(
                ensemble_mean=_EVAL_MU,
                ensemble_std=_EVAL_SIG,
                doy=_EVAL_DOY,
                synoptic_state=_SYNOPTIC_STATE,
                params_by_regime=broken,
                station="KDEN",
            )
        with pytest.raises(KeyError):
            predict_per_regime_as_forecast(
                ensemble_mean=_EVAL_MU,
                ensemble_std=_EVAL_SIG,
                doy=_EVAL_DOY,
                synoptic_state=_SYNOPTIC_STATE,
                params_by_regime=broken,
                station="KDEN",
            )


# --------------------------------------------------------------------------- #
# predict_non_gaussian_as_forecast                                            #
# --------------------------------------------------------------------------- #
class TestPredictNonGaussianAsForecast:
    def _params(self):
        rng = np.random.default_rng(2024)
        n = 200
        mu_ens = rng.normal(75.0, 5.0, n)
        sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
        doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n].astype(float)
        obs = mu_ens + rng.normal(0.0, 3.0, n)
        config = NonGaussianConfig(
            distribution="skewed_logistic", n_mc_crps=100, stations=["kden"]
        )
        return fit_non_gaussian(
            mu_ens, sig_ens, doy, obs, station="kden", config=config
        )

    def test_returns_calibrated_forecast(self):
        fc = predict_non_gaussian_as_forecast(_EVAL_MU, _EVAL_SIG, self._params())
        assert isinstance(fc, CalibratedForecast)
        assert np.isfinite(fc.mu_cal)
        assert fc.sigma_cal > 0

    def test_matches_dispatcher_for_non_gaussian_params(self):
        """The Stage-5 branch of predict_v2 and the sibling must agree bytewise."""
        params = self._params()
        fc_sibling = predict_non_gaussian_as_forecast(
            _EVAL_MU, _EVAL_SIG, params
        )
        fc_dispatch = predict_v2(
            ensemble_mean=_EVAL_MU,
            ensemble_std=_EVAL_SIG,
            doy=_EVAL_DOY,
            params=params,
        )
        assert fc_sibling.mu_cal == fc_dispatch.mu_cal
        assert fc_sibling.sigma_cal == fc_dispatch.sigma_cal
        assert fc_sibling.station == fc_dispatch.station
        assert fc_sibling.grand_ensemble_mean == fc_dispatch.grand_ensemble_mean
        assert fc_sibling.grand_ensemble_std == fc_dispatch.grand_ensemble_std

    def test_raises_on_invalid_params_like_tuple(self):
        """None params raises AttributeError in both forms (neither guards)."""
        with pytest.raises(AttributeError):
            # predict_non_gaussian needs threshold; None params still raises first.
            from kalshibot4.shared.calibration.v2.distributions import (
                predict_non_gaussian,
            )
            predict_non_gaussian(_EVAL_MU, _EVAL_SIG, None, threshold=80.0)  # type: ignore[arg-type]
        with pytest.raises(AttributeError):
            predict_non_gaussian_as_forecast(
                _EVAL_MU, _EVAL_SIG, None  # type: ignore[arg-type]
            )
