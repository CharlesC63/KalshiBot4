"""Stage 1: Seasonal NGR (EMOS with seasonal covariates).

Fits a non-homogeneous Gaussian regression where both the mean and variance
equations include sinusoidal day-of-year terms, capturing systematic seasonal
bias and spread patterns that the 30-day rolling classical EMOS cannot track.

Mean equation:
    μ_cal = β₀ + β₁·μ_ens + β₂·sin(2π·DOY/365) + β₃·cos(2π·DOY/365)
              + β₄·sin(4π·DOY/365) + β₅·cos(4π·DOY/365)

Variance equation:
    σ²_cal = max(ε, γ₀ + γ₁·σ²_ens + γ₂·sin(2π·DOY/365) + γ₃·cos(2π·DOY/365))

Optimised via L-BFGS-B minimising mean CRPS.

References
----------
Gneiting et al. (2005) "Calibrated Probabilistic Forecasting Using Ensemble
    Model Output Statistics and Minimum CRPS Estimation."
    Monthly Weather Review 133, 1098–1118.
Messner et al. (2017) "Heteroscedastic Censored and Truncated Regression with
    crch." The R Journal 8, 173–181.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
from loguru import logger
from scipy.optimize import minimize

from kalshibot4.shared.calibration.v2._bound_check import warn_on_bound_clip
from kalshibot4.shared.calibration.v2.covariates import (
    build_mean_design_matrix,
    build_variance_design_matrix,
    feature_names_mean,
    feature_names_variance,
)
from kalshibot4.shared.calibration.v2.crps_loss import EPSILON, crps_gaussian_batch
from kalshibot4.shared.models import EMOSParamsV2

# Minimum training samples = 5 × number of parameters in the joint model.
# Mean params: 6 (intercept, mu_slope, sin1, cos1, sin2, cos2)
# Variance params: 4 (var_intercept, var_slope, var_sin, var_cos)
# Total: 10  → MIN = 50 (configurable via SeasonalEMOSConfig)
_N_MEAN_PARAMS = 6
_N_VAR_PARAMS = 4
_PARAMS_TOTAL = _N_MEAN_PARAMS + _N_VAR_PARAMS
MIN_SAMPLES_FACTOR: int = 5


@dataclass
class SeasonalEMOSConfig:
    """Configuration for seasonal EMOS fitting.

    Attributes:
        min_samples_factor: Multiple of n_params required for training.
        epsilon: Variance floor (prevents σ² → 0).
        mu_bounds: L-BFGS-B bounds for each mean coefficient.
        var_bounds: L-BFGS-B bounds for each variance coefficient.
        max_iter: Maximum L-BFGS-B iterations.
    """

    min_samples_factor: int = MIN_SAMPLES_FACTOR
    epsilon: float = EPSILON
    # Mean bounds: [intercept, mu_slope, sin1, cos1, sin2, cos2]
    mu_bounds: list[tuple[float | None, float | None]] = field(default_factory=lambda: [
        (-30.0, 30.0),   # intercept: bias
        (0.1, 2.0),      # mu_slope: ensemble weighting
        (-15.0, 15.0),   # sin_doy
        (-15.0, 15.0),   # cos_doy
        (-10.0, 10.0),   # sin_doy2
        (-10.0, 10.0),   # cos_doy2
    ])
    # Variance bounds: [var_intercept, var_slope, var_sin, var_cos]
    var_bounds: list[tuple[float | None, float | None]] = field(default_factory=lambda: [
        (EPSILON, 200.0),  # var_intercept
        (0.0, 20.0),       # var_slope
        (-50.0, 50.0),     # var_sin_doy
        (-50.0, 50.0),     # var_cos_doy
    ])
    max_iter: int = 500


def _make_objective(
    X_mu: np.ndarray,
    Z_var: np.ndarray,
    obs: np.ndarray,
    epsilon: float,
) -> object:
    """Return (objective, gradient) closure for L-BFGS-B."""
    n_mu = X_mu.shape[1]

    def objective(params: np.ndarray) -> float:
        beta = params[:n_mu]
        gamma = params[n_mu:]
        mus = X_mu @ beta
        var_raw = Z_var @ gamma
        var_cal = np.maximum(epsilon, var_raw)
        sigmas = np.sqrt(var_cal)
        return float(np.mean(crps_gaussian_batch(mus, sigmas, obs)))

    return objective


def fit_seasonal(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    station: str = "",
    target: str = "",
    fitted_date: str = "",
    config: SeasonalEMOSConfig | None = None,
    extra_mu_features: np.ndarray | None = None,
    extra_var_features: np.ndarray | None = None,
) -> EMOSParamsV2:
    """Fit seasonal NGR by minimising mean CRPS.

    Args:
        ensemble_mean: Grand-ensemble mean, shape (N,).
        ensemble_std: Grand-ensemble standard deviation, shape (N,).
        doy: Day-of-year (1–365), shape (N,).
        observations: Verifying observations, shape (N,).
        station: Station ICAO identifier.
        target: "max" or "min".
        fitted_date: ISO date string for provenance.
        config: Optional :class:`SeasonalEMOSConfig`.
        extra_mu_features: Optional additional mean covariates (N, K).
        extra_var_features: Optional additional variance covariates (N, J).

    Returns:
        Fitted :class:`EMOSParamsV2`.

    Raises:
        ValueError: If training data is insufficient.
    """
    if config is None:
        config = SeasonalEMOSConfig()

    ens_mean = np.asarray(ensemble_mean, dtype=np.float64)
    ens_std = np.asarray(ensemble_std, dtype=np.float64)
    doy_arr = np.asarray(doy, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)
    sigma_sq_ens = ens_std ** 2

    n_extra_mu = extra_mu_features.shape[1] if extra_mu_features is not None else 0
    n_extra_var = extra_var_features.shape[1] if extra_var_features is not None else 0
    n_params = _N_MEAN_PARAMS + n_extra_mu + _N_VAR_PARAMS + n_extra_var
    min_samples = config.min_samples_factor * n_params

    if len(obs) < min_samples:
        raise ValueError(
            f"Insufficient training samples: {len(obs)} < {min_samples} "
            f"(need {config.min_samples_factor}x n_params={n_params})"
        )

    X_mu = build_mean_design_matrix(ens_mean, doy_arr, extra_mu_features)
    Z_var = build_variance_design_matrix(sigma_sq_ens, doy_arr, extra_var_features)

    # Initial params: start from v1-equivalent (mean regression β₁=1, rest 0;
    # var regression γ₀=1, γ₁=1, rest 0).
    n_mu = X_mu.shape[1]
    n_var = Z_var.shape[1]
    x0 = np.zeros(n_mu + n_var)
    x0[0] = 0.0   # intercept
    x0[1] = 1.0   # mu_slope
    x0[n_mu + 0] = 1.0   # var_intercept
    x0[n_mu + 1] = 1.0   # var_slope

    mu_bnds = config.mu_bounds[:_N_MEAN_PARAMS] + [(-50.0, 50.0)] * n_extra_mu
    var_bnds = config.var_bounds[:_N_VAR_PARAMS] + [(-50.0, 50.0)] * n_extra_var
    bounds = mu_bnds + var_bnds

    objective = _make_objective(X_mu, Z_var, obs, config.epsilon)

    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": config.max_iter, "ftol": 1e-10},
    )

    if not result.success:
        logger.warning(
            "seasonal EMOS optimisation did not converge for {}/{}: {}",
            station, target, result.message,
        )

    beta_opt = result.x[:n_mu]
    gamma_opt = result.x[n_mu:]

    mu_names = feature_names_mean(n_extra_mu)
    var_names = feature_names_variance(n_extra_var)

    # Issue #9: flag any coefficient that saturated at its bound so that
    # pathological fits (e.g. swapped argument order) are visible in logs.
    warn_on_bound_clip(
        values=list(result.x),
        bounds=bounds,
        names=mu_names + var_names,
        station=station,
        target=target,
        module="seasonal",
    )
    coefficients: dict[str, float] = {}
    for name, val in zip(mu_names, beta_opt, strict=False):
        coefficients[name] = float(val)
    for name, val in zip(var_names, gamma_opt, strict=False):
        coefficients[name] = float(val)

    # Compute CRPS on training data.
    mus_fit = X_mu @ beta_opt
    var_fit = np.maximum(config.epsilon, Z_var @ gamma_opt)
    sigmas_fit = np.sqrt(var_fit)
    from kalshibot4.shared.calibration.v2.crps_loss import mean_crps_gaussian
    crps_score = mean_crps_gaussian(mus_fit, sigmas_fit, obs)

    feature_spec = mu_names + var_names

    return EMOSParamsV2(
        coefficients=coefficients,
        feature_spec=feature_spec,
        regime=None,
        distribution_family="gaussian",
        station=station,
        target=target,
        fitted_date=fitted_date or date.today().isoformat(),
        training_n=len(obs),
        crps_score=crps_score,
    )


def predict_seasonal(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    params: EMOSParamsV2,
    extra_mu_features: np.ndarray | None = None,
    extra_var_features: np.ndarray | None = None,
) -> tuple[float, float]:
    """Predict calibrated (μ, σ) for a single forecast point.

    Args:
        ensemble_mean: Grand-ensemble mean.
        ensemble_std: Grand-ensemble standard deviation.
        doy: Day-of-year (1–365).
        params: Fitted :class:`EMOSParamsV2` from :func:`fit_seasonal`.
        extra_mu_features: Optional (1, K) array of extra mean covariates.
        extra_var_features: Optional (1, J) array of extra variance covariates.

    Returns:
        Tuple (mu_cal, sigma_cal).
    """
    ens_mean = np.array([ensemble_mean])
    ens_std = np.array([ensemble_std])
    doy_arr = np.array([float(doy)])
    sigma_sq_ens = ens_std ** 2

    X_mu = build_mean_design_matrix(ens_mean, doy_arr, extra_mu_features)
    Z_var = build_variance_design_matrix(sigma_sq_ens, doy_arr, extra_var_features)

    # Extract mean and variance coefficient vectors in design-matrix column order.
    n_extra_mu = extra_mu_features.shape[1] if extra_mu_features is not None else 0
    n_extra_var = extra_var_features.shape[1] if extra_var_features is not None else 0
    mu_names = feature_names_mean(n_extra_mu)
    var_names = feature_names_variance(n_extra_var)

    beta = np.array([params.coefficients.get(k, 0.0) for k in mu_names])
    gamma = np.array([params.coefficients.get(k, 0.0) for k in var_names])

    mu_cal = float((X_mu @ beta)[0])
    var_raw = float((Z_var @ gamma)[0])
    sigma_cal = float(np.sqrt(max(EPSILON, var_raw)))

    return mu_cal, sigma_cal


def predict_seasonal_as_forecast(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    params: EMOSParamsV2,
    extra_mu_features: np.ndarray | None = None,
    extra_var_features: np.ndarray | None = None,
):
    """CalibratedForecast-returning sibling of :func:`predict_seasonal`.

    Thin wrapper that delegates to :func:`predict_seasonal` for the tuple
    computation and then wraps the result via the dispatcher's shared
    ``_make_forecast`` helper so the returned :class:`CalibratedForecast`
    is schema-identical to what :func:`predict_v2` would emit for
    Stage-1 (seasonal) params.

    See the package-level docstring in :mod:`kalshibot4.shared.calibration.v2`
    for the overall predict-API convention.
    """
    # Local import avoids a circular import with predict.py.
    from kalshibot4.shared.calibration.v2.predict import _make_forecast

    mu_cal, sigma_cal = predict_seasonal(
        ensemble_mean,
        ensemble_std,
        doy,
        params,
        extra_mu_features=extra_mu_features,
        extra_var_features=extra_var_features,
    )
    return _make_forecast(mu_cal, sigma_cal, ensemble_mean, ensemble_std, params)
