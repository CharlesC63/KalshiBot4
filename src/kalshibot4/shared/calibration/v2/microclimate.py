"""Stage 2: Microclimate EMOS.

Extends Stage 1 Seasonal EMOS with station-specific microclimate covariates
(cloud cover, wind direction, sea-breeze indicators, etc.) derived from
Open-Meteo upper-air and surface variables.

For stations not in the overlap-city registry the function falls back to
pure seasonal EMOS (no extra covariates), so every station is handled.

References
----------
Gneiting et al. (2005) "Calibrated Probabilistic Forecasting Using Ensemble
    Model Output Statistics." Monthly Weather Review 133, 1098–1118.
Schulz & Lerch (2021) "Machine Learning Methods for Postprocessing Ensemble
    Forecasts of Wind Gusts." arXiv:2106.09512.
Allen (2019) "Prediction of Hourly Temperature at Mountain Sites Using an
    Analog Approach." PhD dissertation, University of Colorado.
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from kalshibot4.shared.calibration.v2.features import build_station_covariates
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig, fit_seasonal
from kalshibot4.shared.metrics.prometheus import EMOS_STAGE_FALLBACK_TOTAL
from kalshibot4.shared.models import EMOSParamsV2


def fit_microclimate(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    station: str,
    feature_data: dict[str, np.ndarray] | None = None,
    target: str = "",
    fitted_date: str = "",
    config: SeasonalEMOSConfig | None = None,
) -> EMOSParamsV2:
    """Fit Stage 2 microclimate EMOS for a single (station, target).

    If ``feature_data`` is provided and the station has a bespoke feature
    module, extra covariates are appended to both the mean and variance
    design matrices.  Otherwise falls back to Stage 1 seasonal EMOS.

    Args:
        ensemble_mean: Grand-ensemble mean, shape (N,).
        ensemble_std: Grand-ensemble std, shape (N,).
        doy: Day-of-year (1–365), shape (N,).
        observations: Verifying observations, shape (N,).
        station: ICAO identifier (used for feature module lookup).
        feature_data: Dict mapping Open-Meteo variable name → array (N,).
                      Pass ``None`` to force seasonal-only.
        target: "max" or "min".
        fitted_date: ISO date string.
        config: Optional :class:`SeasonalEMOSConfig`.

    Returns:
        Fitted :class:`EMOSParamsV2` with microclimate coefficients.
    """
    extra_covariates: np.ndarray | None = None

    if feature_data is not None:
        try:
            extra_covariates = build_station_covariates(station, feature_data)
        except Exception as exc:
            logger.warning(
                "Failed to build microclimate covariates for {}: {}. "
                "Falling back to seasonal-only.",
                station,
                exc,
            )
            extra_covariates = None

    fell_back = extra_covariates is None
    if extra_covariates is not None:
        logger.info(
            "Fitting microclimate EMOS for {} with {} extra covariates.",
            station,
            extra_covariates.shape[1],
        )
    else:
        logger.info("Fitting seasonal-only EMOS for {} (no microclimate covariates).", station)
        # Surface the Stage 2 -> Stage 1 fallback as a Prometheus counter
        # so the provenance breadcrumb is observable in production without
        # scanning logs. See issue #5.
        EMOS_STAGE_FALLBACK_TOTAL.labels(
            station=station,
            target=target,
            **{"from": "stage2", "to": "stage1"},
        ).inc()

    params = fit_seasonal(
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
        doy=doy,
        observations=observations,
        station=station,
        target=target,
        fitted_date=fitted_date,
        config=config,
        extra_mu_features=extra_covariates,
        extra_var_features=None,  # variance equation uses seasonal-only for stability
    )
    if fell_back:
        # Record provenance on the returned dataclass so downstream code can
        # distinguish a Stage-2 fit that used covariates from one that
        # silently collapsed to seasonal-only.
        params.fallback_from = "stage2->stage1"
    return params


def predict_microclimate(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    params: EMOSParamsV2,
    feature_data: dict[str, np.ndarray] | None = None,
) -> tuple[float, float]:
    """Predict (μ_cal, σ_cal) using Stage 2 microclimate params.

    Args:
        ensemble_mean: Grand-ensemble mean.
        ensemble_std: Grand-ensemble std.
        doy: Day-of-year.
        params: Fitted microclimate :class:`EMOSParamsV2`.
        feature_data: Dict mapping Open-Meteo variable name → scalar array (1,).

    Returns:
        Tuple (mu_cal, sigma_cal).
    """
    from kalshibot4.shared.calibration.v2.seasonal import predict_seasonal

    station = params.station
    extra_covariates: np.ndarray | None = None

    if feature_data is not None:
        try:
            extra_covariates = build_station_covariates(station, feature_data)
        except Exception as exc:
            logger.warning(
                "predict_microclimate: failed to build covariates for {}: {}",
                station,
                exc,
            )

    # FIX-STAGE2-JOINT-EN: align extras width to whatever the params were
    # trained with. If the parquet was missing hourly columns at fit time
    # but is present at predict time (or vice versa), the covariate width
    # would differ; without this guard ``predict_seasonal`` would silently
    # fill missing coefficient names with zero — a calibration drift bug.
    if extra_covariates is not None and params.feature_spec:
        n_trained_extras = sum(
            1 for n in params.feature_spec if n.startswith("extra_mu_")
        )
        n_built = int(extra_covariates.shape[1])
        if n_built != n_trained_extras:
            if n_built > n_trained_extras:
                # Trained daily-only; predict-time joint mode → truncate.
                extra_covariates = extra_covariates[:, :n_trained_extras]
            else:
                # Trained joint; predict-time daily-only → pad with zeros
                # for the missing hourly block (best-available fallback).
                pad = np.zeros(
                    (extra_covariates.shape[0], n_trained_extras - n_built),
                    dtype=np.float64,
                )
                extra_covariates = np.concatenate([extra_covariates, pad], axis=1)

    return predict_seasonal(
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
        doy=doy,
        params=params,
        extra_mu_features=extra_covariates,
        extra_var_features=None,
    )


def predict_microclimate_as_forecast(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    params: EMOSParamsV2,
    feature_data: dict[str, np.ndarray] | None = None,
):
    """CalibratedForecast-returning sibling of :func:`predict_microclimate`.

    Thin wrapper that delegates to :func:`predict_microclimate` for the tuple
    computation and wraps via the dispatcher's shared ``_make_forecast`` so the
    returned :class:`CalibratedForecast` is schema-identical to what
    :func:`predict_v2` would emit for Stage-2 (microclimate) params.

    See the package-level docstring in :mod:`kalshibot4.shared.calibration.v2`
    for the overall predict-API convention.
    """
    # Local import avoids a circular import with predict.py.
    from kalshibot4.shared.calibration.v2.predict import _make_forecast

    mu_cal, sigma_cal = predict_microclimate(
        ensemble_mean, ensemble_std, doy, params, feature_data=feature_data
    )
    return _make_forecast(mu_cal, sigma_cal, ensemble_mean, ensemble_std, params)
