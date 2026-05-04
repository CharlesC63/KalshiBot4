"""Stage-unified predict dispatcher for v2 calibration.

``predict_v2`` inspects the ``distribution_family`` and feature spec of a
fitted :class:`EMOSParamsV2` and routes to the correct stage implementation,
always returning a :class:`CalibratedForecast` so that downstream Agent 1 /
Agent 2 consumers are unchanged.

Routing logic:
  - ``distribution_family in {"skewed_logistic", "student_t"}`` → Stage 5
    (non-Gaussian prob_above via :func:`predict_non_gaussian`, Gaussian
    calibrated moments for the CalibratedForecast payload).
  - ``_gbm_booster`` key present in coefficients → Stage 4 (GBM predict).
  - Regime set (``params.regime is not None``) → Stage 3 path is already
    resolved upstream by :func:`predict_per_regime`; here we just call the
    resolved params through microclimate/seasonal.
  - Station in overlap cities with extra feature columns → Stage 2
    microclimate.
  - Default → Stage 1 seasonal.

References
----------
Gneiting et al. (2005) Monthly Weather Review 133, 1098–1118.
"""

from __future__ import annotations

import numpy as np

from kalshibot4.shared.calibration.v2.crps_loss import EPSILON
from kalshibot4.shared.models import CalibratedForecast, EMOSParamsV2

# Feature names that indicate Stage 2 (microclimate) or beyond.
_SEASONAL_ONLY_FEATURES = {
    "intercept", "mu_slope", "sin_doy", "cos_doy", "sin_doy2", "cos_doy2",
    "var_intercept", "var_slope", "var_sin_doy", "var_cos_doy",
    "alpha", "nu", "_gbm_fallback_reason",
}


def predict_v2(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    params: EMOSParamsV2,
    feature_data: dict | None = None,
    metar_state: dict | None = None,
    params_by_regime: dict | None = None,
) -> CalibratedForecast:
    """Unified predict dispatcher for all 5 v2 stages.

    Args:
        ensemble_mean: Grand-ensemble mean in °F.
        ensemble_std: Grand-ensemble std in °F.
        doy: Day-of-year (1–365).
        params: Fitted :class:`EMOSParamsV2` (the pooled / Stage-2 fallback).
        feature_data: Dict of Open-Meteo arrays (size-1 for single prediction).
            Required for Stage 2 (microclimate) and Stage 3 (regime) dispatch.
        metar_state: Dict of atmospheric state (pressure-level and surface
            fields). Required for Stage 3 regime classification.
        params_by_regime: Optional dict[regime_name -> EMOSParamsV2] for
            Stage 3 per-regime dispatch. When provided together with a
            non-None ``metar_state``, the dispatcher routes through
            :func:`predict_per_regime`. Falls back to the pooled ``params``
            argument otherwise.

    Returns:
        :class:`CalibratedForecast` with Gaussian moments (μ, σ) and
        all existing helper methods unchanged.
    """
    family = params.distribution_family

    # ------------------------------------------------------------------ #
    # Stage 3 — per-regime dispatch                                       #
    # ------------------------------------------------------------------ #
    # Only activates when the caller supplied BOTH a regime-keyed params
    # dict AND a metar_state for regime classification. If either is
    # missing we fall through to the seasonal / microclimate path using
    # the pooled ``params`` argument — null-safe by design so the wiring
    # can land before the metar_state producer is live.
    if params_by_regime and metar_state is not None:
        from kalshibot4.shared.calibration.v2.regimes import predict_per_regime
        try:
            mu_cal, sigma_cal, _regime_used = predict_per_regime(
                ensemble_mean=ensemble_mean,
                ensemble_std=ensemble_std,
                doy=doy,
                metar_state=metar_state,
                params_by_regime=params_by_regime,
                station=params.station,
                feature_data=feature_data,
            )
            # predict_per_regime selects the resolved params internally;
            # for the returned CalibratedForecast we wrap with the pooled
            # params so params_used semantics match existing consumers.
            return _make_forecast(
                mu_cal, sigma_cal, ensemble_mean, ensemble_std, params
            )
        except Exception:  # pragma: no cover - defensive fallback
            # On any failure in regime dispatch (KeyError on '_pooled',
            # malformed metar_state, etc.), fall through to the seasonal
            # path below. This mirrors the stage-2-to-stage-1 fallback
            # convention already in microclimate.py.
            pass

    # ------------------------------------------------------------------ #
    # Stage 4 — GBM                                                        #
    # ------------------------------------------------------------------ #
    has_gbm = getattr(params, "_mu_booster_b64", None) is not None
    if has_gbm:
        from kalshibot4.shared.calibration.v2.gbm import predict_gbm
        mu_cal, sigma_cal = predict_gbm(
            ensemble_mean, ensemble_std, doy, params, feature_data
        )
        return _make_forecast(mu_cal, sigma_cal, ensemble_mean, ensemble_std, params)

    # ------------------------------------------------------------------ #
    # Stage 5 — Non-Gaussian distribution                                  #
    # ------------------------------------------------------------------ #
    if family in ("skewed_logistic", "student_t"):
        # Compute calibrated Gaussian moments for the CalibratedForecast fields.
        a = params.coefficients.get("intercept", 0.0)
        b = params.coefficients.get("mu_slope", 1.0)
        c = params.coefficients.get("var_intercept", 1.0)
        d = params.coefficients.get("var_slope", 1.0)
        mu_cal = a + b * ensemble_mean
        sigma_cal = float(np.sqrt(max(EPSILON, c + d * ensemble_std ** 2)))
        return _make_forecast(mu_cal, sigma_cal, ensemble_mean, ensemble_std, params)

    # ------------------------------------------------------------------ #
    # Stage 1 & 2 — Seasonal / Microclimate EMOS                          #
    # ------------------------------------------------------------------ #
    has_extra = any(
        k not in _SEASONAL_ONLY_FEATURES for k in params.feature_spec
    )

    if has_extra and feature_data is not None:
        from kalshibot4.shared.calibration.v2.microclimate import predict_microclimate
        mu_cal, sigma_cal = predict_microclimate(
            ensemble_mean, ensemble_std, doy, params, feature_data
        )
    else:
        from kalshibot4.shared.calibration.v2.seasonal import predict_seasonal
        mu_cal, sigma_cal = predict_seasonal(
            ensemble_mean, ensemble_std, doy, params
        )

    return _make_forecast(mu_cal, sigma_cal, ensemble_mean, ensemble_std, params)


def _make_forecast(
    mu_cal: float,
    sigma_cal: float,
    ensemble_mean: float,
    ensemble_std: float,
    params: EMOSParamsV2,
) -> CalibratedForecast:
    """Construct a CalibratedForecast from v2 params (uses to_v1() for params_used).

    This helper is the single source of truth for wrapping calibrated
    Gaussian moments into a :class:`CalibratedForecast`. It is used by
    :func:`predict_v2` and re-used by the ``predict_*_as_forecast`` sibling
    wrappers in each stage module so that all CalibratedForecast-returning
    surfaces share an identical schema (sigma floor, field population).
    """
    sigma_cal = max(sigma_cal, float(np.sqrt(EPSILON)))
    return CalibratedForecast(
        mu_cal=float(mu_cal),
        sigma_cal=float(sigma_cal),
        params_used=params.to_v1(),
        station=params.station,
        grand_ensemble_mean=float(ensemble_mean),
        grand_ensemble_std=float(ensemble_std),
    )
