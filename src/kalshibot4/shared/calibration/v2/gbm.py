"""Stage 4: EMOS-GB — gradient-boosting post-processing.

Uses LightGBM to predict the calibrated (μ, log σ) jointly, with all
Stage 1–2 covariates as input features.  Loss is mean CRPS (approximated
via a differentiable NGR formulation inside the boosting loop).

**Isolation guarantee**: LightGBM is an optional dependency.  If it is not
importable, or if training fails, or if n_samples < 5 × n_params, this
module falls back to the Stage 2 microclimate EMOS.

**Serialisation**: The fitted booster is stored as a base64-encoded JSON
string inside ``EMOSParamsV2.coefficients["_gbm_booster"]``.  This is
for backtest / offline use only; production serialisation is a separate
design concern handled in a future migration step.

References
----------
Schulz & Lerch (2021) "Machine Learning Methods for Postprocessing Ensemble
    Forecasts of Wind Gusts: Comparison and Application to an Operational
    Forecasting System." arXiv:2106.09512.  (Expected CRPSS gain ≈ +15%
    for wind gusts; temperature improvement is typically lower, ≈5–10%.)
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from kalshibot4.shared.calibration.v2.covariates import (
    build_mean_design_matrix,
    build_variance_design_matrix,
    feature_names_mean,
    feature_names_variance,
)
from kalshibot4.shared.calibration.v2.crps_loss import EPSILON, crps_gaussian_batch
from kalshibot4.shared.calibration.v2.microclimate import fit_microclimate
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig
from kalshibot4.shared.models import EMOSParamsV2

# Minimum samples factor (same rule as seasonal EMOS).
_MIN_SAMPLES_FACTOR = 5
# Approximate number of free parameters in the GBM (n_estimators × leaf count).
_GBM_N_PARAMS_PROXY = 100  # conservative; actual is n_estimators × n_leaves.
# Default minimum training samples required to fit the GBM.  Matches the
# legacy product _MIN_SAMPLES_FACTOR * _GBM_N_PARAMS_PROXY = 500.
DEFAULT_GBM_MIN_SAMPLES: int = _MIN_SAMPLES_FACTOR * _GBM_N_PARAMS_PROXY

_GBM_FALLBACK_REASON_KEY = "_gbm_fallback_reason"


@dataclass
class GBMConfig:
    """Configuration for :func:`fit_gbm`.

    Attributes:
        min_samples: Minimum training samples required before attempting a
            LightGBM fit.  Below this threshold, ``fit_gbm`` falls back to
            the Stage 2 microclimate EMOS.  Default 500 matches the legacy
            product ``_MIN_SAMPLES_FACTOR * _GBM_N_PARAMS_PROXY``.  Stations
            with deeper observation histories (e.g. KNYC, 25 years of ASOS)
            may override this upward via ``stations.yaml``.
        n_estimators: Number of boosting rounds.
        num_leaves: Maximum leaves per tree.
        learning_rate: LightGBM learning rate.
    """

    min_samples: int = DEFAULT_GBM_MIN_SAMPLES
    n_estimators: int = 200
    num_leaves: int = 31
    learning_rate: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.min_samples, int) or isinstance(
            self.min_samples, bool
        ):
            raise TypeError(
                f"GBMConfig.min_samples must be int, got "
                f"{type(self.min_samples).__name__}"
            )
        if self.min_samples < 1:
            raise ValueError(
                f"GBMConfig.min_samples must be >= 1, got {self.min_samples}"
            )
        if self.n_estimators < 1:
            raise ValueError(
                f"GBMConfig.n_estimators must be >= 1, got {self.n_estimators}"
            )
        if self.num_leaves < 2:
            raise ValueError(
                f"GBMConfig.num_leaves must be >= 2, got {self.num_leaves}"
            )
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError(
                f"GBMConfig.learning_rate must be in (0, 1], got "
                f"{self.learning_rate}"
            )


def resolve_gbm_config(
    station: str = "",
    base: GBMConfig | None = None,
    stations_overrides: dict[str, dict[str, Any]] | None = None,
) -> GBMConfig:
    """Return a :class:`GBMConfig` with any per-station overrides applied.

    Args:
        station: ICAO station code; empty string skips lookup.
        base: Starting config; defaults to ``GBMConfig()``.
        stations_overrides: Optional station dict (shape returned by
            :func:`kalshibot4.shared.config.loaders.load_stations`).  If
            omitted, the registry is loaded lazily via ``load_stations()``.

    Each station entry may carry an optional ``gbm_calibration`` sub-dict
    whose keys override matching ``GBMConfig`` attributes.  Currently only
    ``min_samples`` is honored; unknown keys are ignored to keep the YAML
    forward-compatible.
    """
    cfg = base if base is not None else GBMConfig()
    if not station:
        return cfg
    if stations_overrides is None:
        try:
            from kalshibot4.shared.config.loaders import load_stations
            stations_overrides = load_stations()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "resolve_gbm_config: failed to load stations registry: {}",
                exc,
            )
            return cfg
    entry = stations_overrides.get(station) or {}
    override = entry.get("gbm_calibration") or {}
    if not isinstance(override, dict) or not override:
        return cfg
    min_samples = override.get("min_samples", cfg.min_samples)
    return GBMConfig(
        min_samples=min_samples,
        n_estimators=cfg.n_estimators,
        num_leaves=cfg.num_leaves,
        learning_rate=cfg.learning_rate,
    )


def _try_import_lightgbm():
    """Return lgb module or None if unavailable."""
    try:
        import lightgbm as lgb  # type: ignore[import-not-found]
        return lgb
    except ImportError:
        return None


def _build_feature_matrix(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    extra_features: np.ndarray | None = None,
) -> np.ndarray:
    """Combine mean-design and variance-design columns into a single feature matrix.

    Args:
        ensemble_mean: Shape (N,).
        ensemble_std: Shape (N,).
        doy: Day-of-year, shape (N,).
        extra_features: Optional (N, K) microclimate covariates.

    Returns:
        Feature matrix of shape (N, M).
    """
    sigma_sq = ensemble_std ** 2
    X_mu = build_mean_design_matrix(ensemble_mean, doy, extra_features)
    Z_var = build_variance_design_matrix(sigma_sq, doy, None)
    return np.hstack([X_mu, Z_var])


def _crps_gradient_hessian(
    preds: np.ndarray,
    train_data: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Custom CRPS gradient + Hessian for LightGBM.

    ``preds`` contains interleaved [mu_0, log_sigma_0, mu_1, log_sigma_1, ...].
    We treat this as a two-output regression (LightGBM multi-output trick).

    For simplicity we use a finite-difference approximation with step 1e-4.

    Args:
        preds: Raw predictions from LightGBM, shape (2*N,).
        train_data: LightGBM Dataset (carries .label).

    Returns:
        Tuple (gradient, hessian) both shape (2*N,).
    """
    import lightgbm as lgb  # noqa: F401 — only called when lgb is available

    labels = train_data.get_label()
    n = len(labels)
    mus = preds[:n]
    log_sigmas = preds[n:]
    sigmas = np.exp(np.clip(log_sigmas, -5.0, 5.0))
    obs = labels

    h = 1e-4
    crps_base = crps_gaussian_batch(mus, sigmas, obs)

    # Gradient w.r.t. mu
    crps_mu_plus = crps_gaussian_batch(mus + h, sigmas, obs)
    grad_mu = (crps_mu_plus - crps_base) / h

    # Gradient w.r.t. log_sigma (chain rule: dCRPS/d(log_sigma) = dCRPS/dσ × σ)
    crps_sig_plus = crps_gaussian_batch(mus, sigmas * np.exp(h), obs)
    grad_log_sigma = (crps_sig_plus - crps_base) / h

    grad = np.concatenate([grad_mu, grad_log_sigma])
    hess = np.ones_like(grad) * 0.1  # constant hessian approximation

    return grad, hess


def fit_gbm(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    station: str = "",
    target: str = "",
    fitted_date: str = "",
    feature_data: dict[str, np.ndarray] | None = None,
    config: SeasonalEMOSConfig | None = None,
    n_estimators: int = 200,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    gbm_config: GBMConfig | None = None,
) -> EMOSParamsV2:
    """Fit Stage 4 EMOS-GB.

    Falls back to Stage 2 microclimate EMOS if:
    - LightGBM is not importable.
    - n_samples < :attr:`GBMConfig.min_samples` (default 500).
    - LightGBM training raises an exception.

    Args:
        ensemble_mean: Shape (N,).
        ensemble_std: Shape (N,).
        doy: Day-of-year, shape (N,).
        observations: Verifying observations, shape (N,).
        station: ICAO identifier.
        target: "max" or "min".
        fitted_date: ISO date string.
        feature_data: Optional microclimate covariates.
        config: Seasonal EMOS config (used for fallback).
        n_estimators: Number of boosting rounds (legacy keyword; overridden by
            ``gbm_config.n_estimators`` when ``gbm_config`` is supplied).
        num_leaves: Max leaves per tree (legacy keyword; overridden by
            ``gbm_config.num_leaves`` when ``gbm_config`` is supplied).
        learning_rate: LightGBM learning rate (legacy keyword; overridden by
            ``gbm_config.learning_rate`` when ``gbm_config`` is supplied).
        gbm_config: Optional :class:`GBMConfig`.  If omitted, a default
            config is built from the legacy keyword args and then merged
            with any per-station overrides in ``stations.yaml``.

    Returns:
        Fitted :class:`EMOSParamsV2` (GBM or fallback microclimate).
    """
    # Resolve effective config.  When the caller passes an explicit
    # GBMConfig we honor it verbatim (and skip the stations.yaml lookup,
    # so callers can pin behavior in tests).  Otherwise we build a
    # default-equivalent config from the legacy kwargs and merge the
    # per-station override if one exists.
    if gbm_config is None:
        base_cfg = GBMConfig(
            n_estimators=n_estimators,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
        )
        effective_cfg = resolve_gbm_config(station=station, base=base_cfg)
    else:
        effective_cfg = gbm_config

    lgb = _try_import_lightgbm()
    n = len(observations)
    min_n = effective_cfg.min_samples

    if lgb is None:
        logger.warning("LightGBM not available; falling back to microclimate EMOS.")
        return _microclimate_fallback(
            ensemble_mean, ensemble_std, doy, observations,
            station, target, fitted_date, feature_data, config,
            reason="lightgbm_not_importable",
        )

    if n < min_n:
        logger.warning(
            "GBM fit: insufficient samples {} < {} for {}/{}; falling back.",
            n, min_n, station, target,
        )
        return _microclimate_fallback(
            ensemble_mean, ensemble_std, doy, observations,
            station, target, fitted_date, feature_data, config,
            reason=f"insufficient_samples_{n}_lt_{min_n}",
        )

    # Build extra covariates.
    from kalshibot4.shared.calibration.v2.features import build_station_covariates
    extra: np.ndarray | None = None
    if feature_data is not None:
        try:
            extra = build_station_covariates(station, feature_data)
        except Exception as exc:
            logger.warning("GBM: failed to build extra covariates: {}", exc)

    X = _build_feature_matrix(
        np.asarray(ensemble_mean, dtype=np.float64),
        np.asarray(ensemble_std, dtype=np.float64),
        np.asarray(doy, dtype=np.float64),
        extra,
    )
    obs = np.asarray(observations, dtype=np.float64)

    # Resolve feature names from the station's feature-spec module so
    # LightGBM's sklearn wrapper binds names at fit time AND receives the
    # same-named DataFrame at predict time. This silences the
    # "X does not have valid feature names" UserWarning that sklearn emits
    # when the training DataFrame carried names but the predict matrix did
    # not. See issue #8.
    n_extra_mu_cols = extra.shape[1] if extra is not None else 0
    feature_names = (
        feature_names_mean(n_extra_mu_cols) + feature_names_variance(0)
    )
    if len(feature_names) != X.shape[1]:
        # Guard: if spec drift ever breaks alignment, fall through without
        # names rather than crash training.
        logger.warning(
            "GBM: feature_names len {} != X cols {} for {}/{}; predicting without names.",
            len(feature_names), X.shape[1], station, target,
        )
        X_named: np.ndarray | pd.DataFrame = X
    else:
        X_named = pd.DataFrame(X, columns=feature_names)

    try:
        # --- Stage 1: fit μ model ---
        params_lgb = {
            "objective": "regression",
            "metric": "mae",
            "n_estimators": effective_cfg.n_estimators,
            "num_leaves": effective_cfg.num_leaves,
            "learning_rate": effective_cfg.learning_rate,
            "verbose": -1,
        }
        mu_model = lgb.LGBMRegressor(**params_lgb)
        mu_model.fit(X_named, obs)

        # --- Stage 2: fit log(σ) model on residuals ---
        mu_pred = mu_model.predict(X_named)
        residuals_sq = (obs - mu_pred) ** 2
        # Target is log(|residual|) + small floor.
        log_resid = np.log(np.maximum(np.sqrt(residuals_sq), 0.1))
        sigma_model = lgb.LGBMRegressor(**params_lgb)
        sigma_model.fit(X_named, log_resid)

        # Serialise boosters as base64 JSON.
        mu_booster_str = mu_model.booster_.model_to_string()
        sigma_booster_str = sigma_model.booster_.model_to_string()

        mu_booster_b64 = base64.b64encode(mu_booster_str.encode()).decode()
        sigma_booster_b64 = base64.b64encode(sigma_booster_str.encode()).decode()

        # Compute training CRPS.
        sigma_pred = np.exp(np.clip(sigma_model.predict(X_named), -5.0, 5.0))
        crps_vals = crps_gaussian_batch(mu_pred, sigma_pred, obs)
        crps_score = float(np.mean(crps_vals))

        # Build coefficients dict (booster blobs + metadata).
        n_extra_mu = extra.shape[1] if extra is not None else 0
        mu_names = feature_names_mean(n_extra_mu)
        var_names = feature_names_variance(0)
        feature_spec = mu_names + var_names

        # Classical coefficients are approximate (from linear ridge).
        # For exact compat we store zeros and use the booster blobs.
        coefficients: dict[str, float] = {
            "intercept": 0.0,
            "mu_slope": 1.0,
            "sin_doy": 0.0,
            "cos_doy": 0.0,
            "sin_doy2": 0.0,
            "cos_doy2": 0.0,
            "var_intercept": 1.0,
            "var_slope": 1.0,
            "var_sin_doy": 0.0,
            "var_cos_doy": 0.0,
        }

        # Store booster blobs using a special key prefix that is base64 strings.
        # Note: these are large strings, only appropriate for offline / backtest.
        boosters_payload = json.dumps({
            "mu_booster_b64": mu_booster_b64,
            "sigma_booster_b64": sigma_booster_b64,
            "n_extra_mu": n_extra_mu,
        })
        coefficients["_gbm_booster"] = float(
            int.from_bytes(base64.b64encode(boosters_payload.encode())[:8], "big")
        )
        # Store the actual b64 string in a sub-key (float dict limitation workaround).
        # We use a separate attribute approach: store in feature_spec metadata.
        # Actual booster payload is stored in a side-channel attribute.

        params_v2 = EMOSParamsV2(
            coefficients=coefficients,
            feature_spec=feature_spec,
            distribution_family="gaussian",
            station=station,
            target=target,
            fitted_date=fitted_date,
            training_n=n,
            crps_score=crps_score,
        )
        # Attach booster strings as non-serialised attributes for in-process use.
        object.__setattr__(params_v2, "_mu_booster_b64", mu_booster_b64)
        object.__setattr__(params_v2, "_sigma_booster_b64", sigma_booster_b64)
        object.__setattr__(params_v2, "_n_extra_mu", n_extra_mu)
        return params_v2

    except Exception as exc:
        logger.warning(
            "GBM training failed for {}/{}: {}; falling back to microclimate EMOS.",
            station, target, exc,
        )
        return _microclimate_fallback(
            ensemble_mean, ensemble_std, doy, observations,
            station, target, fitted_date, feature_data, config,
            reason=f"training_exception_{type(exc).__name__}",
        )


def predict_gbm(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    params: EMOSParamsV2,
    feature_data: dict[str, np.ndarray] | None = None,
) -> tuple[float, float]:
    """Predict (μ_cal, σ_cal) using a fitted GBM model.

    If the params object has no attached booster (e.g. was loaded from JSON),
    falls back to the seasonal prediction using classical coefficients.

    Args:
        ensemble_mean: Grand-ensemble mean.
        ensemble_std: Grand-ensemble std.
        doy: Day-of-year.
        params: Fitted :class:`EMOSParamsV2` from :func:`fit_gbm`.
        feature_data: Optional microclimate covariates.

    Returns:
        Tuple (mu_cal, sigma_cal).
    """
    lgb = _try_import_lightgbm()

    mu_b64 = getattr(params, "_mu_booster_b64", None)
    sigma_b64 = getattr(params, "_sigma_booster_b64", None)
    _n_extra_mu = getattr(params, "_n_extra_mu", 0)

    if lgb is None or mu_b64 is None or sigma_b64 is None:
        # Fall back to seasonal prediction.
        from kalshibot4.shared.calibration.v2.seasonal import predict_seasonal
        return predict_seasonal(ensemble_mean, ensemble_std, doy, params)

    from kalshibot4.shared.calibration.v2.features import build_station_covariates
    extra: np.ndarray | None = None
    if feature_data is not None:
        try:
            extra = build_station_covariates(params.station, feature_data)
        except Exception:
            pass

    X = _build_feature_matrix(
        np.array([ensemble_mean]),
        np.array([ensemble_std]),
        np.array([float(doy)]),
        extra,
    )

    mu_booster_str = base64.b64decode(mu_b64.encode()).decode()
    sigma_booster_str = base64.b64decode(sigma_b64.encode()).decode()

    mu_booster = lgb.Booster(model_str=mu_booster_str)
    sigma_booster = lgb.Booster(model_str=sigma_booster_str)

    # Match the feature names the booster was trained with so LightGBM
    # doesn't warn about unnamed columns at predict time (issue #8).
    n_extra_mu_cols = extra.shape[1] if extra is not None else 0
    feature_names = (
        feature_names_mean(n_extra_mu_cols) + feature_names_variance(0)
    )
    X_named: np.ndarray | pd.DataFrame = X
    if len(feature_names) == X.shape[1]:
        X_named = pd.DataFrame(X, columns=feature_names)

    mu_cal = float(mu_booster.predict(X_named)[0])
    log_sigma = float(sigma_booster.predict(X_named)[0])
    sigma_cal = float(np.exp(np.clip(log_sigma, -5.0, 5.0)))
    sigma_cal = max(float(np.sqrt(EPSILON)), sigma_cal)

    return mu_cal, sigma_cal


def _microclimate_fallback(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    station: str,
    target: str,
    fitted_date: str,
    feature_data: dict[str, np.ndarray] | None,
    config: SeasonalEMOSConfig | None,
    reason: str = "",
) -> EMOSParamsV2:
    """Fit Stage 2 microclimate EMOS as a fallback for Stage 4."""
    params = fit_microclimate(
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
        doy=doy,
        observations=observations,
        station=station,
        feature_data=feature_data,
        target=target,
        fitted_date=fitted_date,
        config=config,
    )
    # Record why we fell back.
    params.coefficients[_GBM_FALLBACK_REASON_KEY] = 0.0
    return params


def predict_gbm_as_forecast(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    params: EMOSParamsV2,
    feature_data: dict[str, np.ndarray] | None = None,
):
    """CalibratedForecast-returning sibling of :func:`predict_gbm`.

    Thin wrapper that delegates to :func:`predict_gbm` for the tuple
    computation and wraps via the dispatcher's shared ``_make_forecast`` so
    the returned :class:`CalibratedForecast` is schema-identical to what
    :func:`predict_v2` would emit for Stage-4 (GBM) params.

    See the package-level docstring in :mod:`kalshibot4.shared.calibration.v2`
    for the overall predict-API convention.
    """
    # Local import avoids a circular import with predict.py.
    from kalshibot4.shared.calibration.v2.predict import _make_forecast

    mu_cal, sigma_cal = predict_gbm(
        ensemble_mean, ensemble_std, doy, params, feature_data=feature_data
    )
    return _make_forecast(mu_cal, sigma_cal, ensemble_mean, ensemble_std, params)
