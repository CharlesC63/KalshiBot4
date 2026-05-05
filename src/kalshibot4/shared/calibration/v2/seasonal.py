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


# FIX-V2-PRIORS (2026-05-03): empirically-tuned defaults for the
# seasonal-NGR ridge regularizers and seasonal-harmonic bounds. The pre-fix
# config produced bound-pegged coefficients on 25/30 station-targets when
# fed clean post-FIX-EMOS-1 training data (n=67-83). Tuning was performed
# by walk-forward backtest (see scripts/backtest/* and the harness at
# /home/user/workspace/kb4_v2_backtest.py used in the May 2026 root-cause
# investigation). With the values below: 24/30 station-targets improve
# holdout CRPS vs the previous fitter (mean -14% relative CRPS) and 0/30
# peg any coefficient.
_FIX_V2_PRIORS_LAM_VAR_DEFAULT: float = 0.5
_FIX_V2_PRIORS_LAM_MU_SEASONAL_DEFAULT: float = 0.001
_FIX_V2_PRIORS_VAR_SLOPE_FLOOR_DEFAULT: float = 0.05
_FIX_V2_PRIORS_VAR_PRIOR_DEFAULT: tuple[float, float, float, float] = (10.0, 1.0, 0.0, 0.0)
# FIX-STAGE2-JOINT-EN (2026-05-04): elastic-net on extra_mu_features.
# When the joint-pool feature schema is enabled (daily-mean + hourly slice
# of each derived covariate), the extras matrix doubles in width and
# columns are highly collinear by construction. Elastic-net (L1 + L2)
# lets the optimiser zero-out redundant pairs while keeping ridge
# stability. Only the *extras* are penalised — seasonal harmonics keep
# their existing lam_mu_seasonal, mean intercept/slope stay unpenalised.
# Defaults follow Messner-Mayr-Zeileis 2017 boosting for EMOS:
#   lam_extra_l1 = 0.05  (sparsity-inducing)
#   lam_extra_l2 = 0.10  (stability)
# Smooth L1 surrogate ``sqrt(b^2 + eps)`` is used for L-BFGS-B compat.
_FIX_STAGE2_JOINT_EN_LAM_L1_DEFAULT: float = 0.0  # off by default; backtest sets it
_FIX_STAGE2_JOINT_EN_LAM_L2_DEFAULT: float = 0.0
_FIX_STAGE2_JOINT_EN_L1_SMOOTH_EPS: float = 1e-6
# FIX-STAGE2-MICRO (2026-05-04): cold-start ridge factor. When old_coefs is
# None (walk-forward backtest, first-time prod fit), the legacy adaptive-ridge
# tier collapses lam_var to 0 — leaving the variance equation unregularized,
# which lets var_intercept peg the upper bound on tight-spread folds. Setting
# this to 1.0 applies the configured lam_var even when there's no prior fit
# to compare against. Default 0.0 preserves legacy behaviour; backtest harness
# sets it to 1.0 explicitly via SeasonalEMOSConfig(no_old_coefs_factor=1.0).
_FIX_STAGE2_MICRO_COLD_START_DEFAULT: float = 0.0

# FIX-V2-PRIORS adaptive-ridge revision (2026-05-03):
# After the initial backtest of the global ridge/widened-bounds change
# (24/30 better), two station-targets that were already well-fit under
# the OLD bounds regressed materially (KATL/min -17.8%, KBOS/max -13.5%).
# Diagnosis: when the OLD fit didn't peg, the OLD coefficients were a
# reasonable solution and shrinking gamma toward the generic var_prior
# was over-correction. Fix: scale lam_var by the number of OLD-fit
# coefficients pegged at the OLD bounds (within 1% of either bound).
#
# Tier:
#   old_pegs >= 2  → 1.0 * lam_var (full shrinkage; OLD fit was pathological)
#   old_pegs == 1  → 0.5 * lam_var (mild shrinkage; OLD fit was borderline)
#   old_pegs == 0
#     OR no old_coefs → 0.0 * lam_var (no shrinkage; OLD fit looked clean,
#                       OR first run where there is nothing to compare against)
#
# The OLD bounds — what the prior fit was constrained by — are hard-
# coded here so peg detection is deterministic regardless of how the
# current ``SeasonalEMOSConfig`` evolves. Names are in canonical
# coefficient order (see covariates.feature_names_mean / variance).
_FIX_V2_PRIORS_OLD_BOUNDS: dict[str, tuple[float, float]] = {
    "intercept":     (-30.0, 30.0),
    "mu_slope":      (0.1, 2.0),
    "sin_doy":       (-15.0, 15.0),
    "cos_doy":       (-15.0, 15.0),
    "sin_doy2":      (-10.0, 10.0),
    "cos_doy2":      (-10.0, 10.0),
    "var_intercept": (EPSILON, 200.0),
    "var_slope":     (0.0, 20.0),
    "var_sin_doy":   (-50.0, 50.0),
    "var_cos_doy":   (-50.0, 50.0),
}
_FIX_V2_PRIORS_PEG_THRESHOLD: float = 0.01


def _count_old_pegs(
    old_coefs: dict[str, float] | None,
    threshold: float = _FIX_V2_PRIORS_PEG_THRESHOLD,
) -> int | None:
    """Count coefficients in ``old_coefs`` pegged at OLD bounds.

    Returns ``None`` when ``old_coefs`` is ``None`` (first-run / no prior
    fit available) so callers can distinguish "no prior info" from
    "prior had zero pegs". A coefficient is considered pegged when its
    value is within ``threshold`` (default 1%) of either bound, scaled
    by the bound width.
    """
    if old_coefs is None:
        return None
    n = 0
    for name, (lo, hi) in _FIX_V2_PRIORS_OLD_BOUNDS.items():
        if name not in old_coefs:
            continue
        v = old_coefs[name]
        width = hi - lo
        if width <= 0:
            continue
        lo_d = (v - lo) / width
        hi_d = (hi - v) / width
        if lo_d < threshold or hi_d < threshold:
            n += 1
    return n


def _peg_tier_factor(old_pegs: int | None, cold_start_factor: float = 0.0) -> float:
    """Map old-fit peg count to a multiplicative ridge factor.

    See module-level docstring for tier rationale.

    Args:
        old_pegs: Number of OLD-fit coefficients pegged at OLD bounds, or
            ``None`` if no prior fit exists.
        cold_start_factor: FIX-STAGE2-MICRO ridge factor applied when
            ``old_pegs is None``. Default 0.0 preserves legacy behaviour
            (no shrinkage on cold start). Backtest callers set 1.0 to
            apply the configured lam_var on every fold so var_intercept
            doesn't peg the upper bound when ensemble_std is tight.
    """
    if old_pegs is None:
        return float(cold_start_factor)
    if old_pegs >= 2:
        return 1.0
    if old_pegs == 1:
        return 0.5
    return 0.0


@dataclass
class SeasonalEMOSConfig:
    """Configuration for seasonal EMOS fitting.

    Attributes:
        min_samples_factor: Multiple of n_params required for training.
        epsilon: Variance floor (prevents σ² → 0).
        mu_bounds: L-BFGS-B bounds for each mean coefficient.
        var_bounds: L-BFGS-B bounds for each variance coefficient.
        max_iter: Maximum L-BFGS-B iterations.
        lam_var: FIX-V2-PRIORS ridge λ on variance-equation coefficients,
            centred on ``var_prior`` so the optimizer doesn't dump everything
            into ``var_intercept`` and collapse ``var_slope`` to zero. The
            penalty is added to the mean-CRPS loss as
            ``λ_var * Σ (γ_i - var_prior_i)²``. 0 disables.
        lam_mu_seasonal: FIX-V2-PRIORS ridge λ on the seasonal-harmonic
            coefficients of the mean equation (``sin_doy``, ``cos_doy``,
            ``sin_doy2``, ``cos_doy2``). Prevents the harmonics from being
            used as a back-door for additive bias when DOY coverage is
            short. ``intercept`` and ``mu_slope`` are NOT shrunk. 0 disables.
        var_prior: Centring vector for the variance ridge, in coefficient
            order ``(var_intercept, var_slope, var_sin_doy, var_cos_doy)``.
            Default ``(10, 1, 0, 0)`` reflects a weak prior that the
            variance is moderate, scales with ensemble spread, and is not
            seasonally biased.
    """

    min_samples_factor: int = MIN_SAMPLES_FACTOR
    epsilon: float = EPSILON
    # Mean bounds: [intercept, mu_slope, sin1, cos1, sin2, cos2]
    # FIX-V2-PRIORS: widen sin_doy/cos_doy from ±15 → ±30 and
    # sin_doy2/cos_doy2 from ±10 → ±20. The previous bounds were too
    # tight at n=67-83: with limited DOY coverage the harmonics are
    # collinear with the intercept, and the unregularised optimizer
    # used them as a back-door bias term, pegging them at ±15/±10.
    mu_bounds: list[tuple[float | None, float | None]] = field(default_factory=lambda: [
        (-30.0, 30.0),   # intercept: bias
        (0.1, 2.0),      # mu_slope: ensemble weighting
        (-30.0, 30.0),   # sin_doy   (FIX-V2-PRIORS: was ±15)
        (-30.0, 30.0),   # cos_doy   (FIX-V2-PRIORS: was ±15)
        (-20.0, 20.0),   # sin_doy2  (FIX-V2-PRIORS: was ±10)
        (-20.0, 20.0),   # cos_doy2  (FIX-V2-PRIORS: was ±10)
    ])
    # Variance bounds: [var_intercept, var_slope, var_sin, var_cos]
    # FIX-V2-PRIORS: floor var_slope at 0.05 (was 0.0). A pegged
    # var_slope=0 means the calibrated variance ignores ensemble spread
    # — wrong physics, and the proximate cause of the over-confident
    # forecasts that triggered the v2 prior-box pathology investigation.
    var_bounds: list[tuple[float | None, float | None]] = field(default_factory=lambda: [
        (EPSILON, 200.0),  # var_intercept
        (_FIX_V2_PRIORS_VAR_SLOPE_FLOOR_DEFAULT, 20.0),  # var_slope (FIX-V2-PRIORS: was [0, 20])
        (-50.0, 50.0),     # var_sin_doy
        (-50.0, 50.0),     # var_cos_doy
    ])
    max_iter: int = 500
    # FIX-V2-PRIORS regularizers (see class docstring for semantics).
    lam_var: float = _FIX_V2_PRIORS_LAM_VAR_DEFAULT
    lam_mu_seasonal: float = _FIX_V2_PRIORS_LAM_MU_SEASONAL_DEFAULT
    # FIX-STAGE2-MICRO: cold-start ridge factor. See module-level constant.
    no_old_coefs_factor: float = _FIX_STAGE2_MICRO_COLD_START_DEFAULT
    # FIX-STAGE2-JOINT-EN: elastic-net on extra mean covariates.
    lam_extra_l1: float = _FIX_STAGE2_JOINT_EN_LAM_L1_DEFAULT
    lam_extra_l2: float = _FIX_STAGE2_JOINT_EN_LAM_L2_DEFAULT
    var_prior: tuple[float, float, float, float] = _FIX_V2_PRIORS_VAR_PRIOR_DEFAULT


def _make_objective(
    X_mu: np.ndarray,
    Z_var: np.ndarray,
    obs: np.ndarray,
    epsilon: float,
    *,
    lam_var: float = 0.0,                            # FIX-V2-PRIORS
    lam_mu_seasonal: float = 0.0,                    # FIX-V2-PRIORS
    var_prior: np.ndarray | None = None,             # FIX-V2-PRIORS
    n_extra_mu: int = 0,                             # FIX-STAGE2-JOINT-EN
    lam_extra_l1: float = 0.0,                       # FIX-STAGE2-JOINT-EN
    lam_extra_l2: float = 0.0,                       # FIX-STAGE2-JOINT-EN
) -> object:
    """Return objective closure for L-BFGS-B (mean CRPS + optional ridges).

    FIX-V2-PRIORS adds two ridge terms to the mean-CRPS loss:
        - ``lam_var * Σ (γ_i - var_prior_i)²`` over the four variance
          coefficients. Centring on a non-zero ``var_prior`` keeps the
          optimizer from dumping all the variance budget into the
          intercept and collapsing the slope to zero.
        - ``lam_mu_seasonal * Σ β_seasonal_i²`` over the four seasonal
          harmonics (``sin_doy``, ``cos_doy``, ``sin_doy2``, ``cos_doy2``).
          ``intercept`` and ``mu_slope`` are NOT penalised — the mean
          equation is allowed full freedom for bias absorption there.

    Both penalties are 0 when their λ is 0 (legacy behaviour).
    """
    n_mu = X_mu.shape[1]
    n_var = Z_var.shape[1]

    # Pre-compute the seasonal-harmonic mask: columns 2..5 of X_mu are
    # sin_doy, cos_doy, sin_doy2, cos_doy2 (see covariates.py).
    # FIX-V2-PRIORS: legacy v2 has exactly 6 mean params; with extra_mu
    # columns appended at the end, columns 2..5 are still the harmonics.
    seasonal_mask = np.zeros(n_mu, dtype=np.float64)
    if n_mu >= 6:
        seasonal_mask[2:6] = 1.0

    if var_prior is None:
        var_prior_arr = np.zeros(n_var, dtype=np.float64)
    else:
        # Pad var_prior to n_var if extra_var columns are present (the
        # extras get a 0 prior, i.e. no ridge centring on them).
        var_prior_arr = np.zeros(n_var, dtype=np.float64)
        m = min(len(var_prior), n_var)
        var_prior_arr[:m] = np.asarray(var_prior[:m], dtype=np.float64)

    # FIX-STAGE2-JOINT-EN: extras occupy indices [6, 6+n_extra_mu) of beta.
    # The seasonal block is the first 6 columns; extras follow.
    extra_start = 6 if n_mu >= 6 + n_extra_mu else max(0, n_mu - n_extra_mu)
    extra_end = extra_start + max(0, n_extra_mu)
    en_eps = _FIX_STAGE2_JOINT_EN_L1_SMOOTH_EPS

    def objective(params: np.ndarray) -> float:
        beta = params[:n_mu]
        gamma = params[n_mu:]
        mus = X_mu @ beta
        var_raw = Z_var @ gamma
        var_cal = np.maximum(epsilon, var_raw)
        sigmas = np.sqrt(var_cal)
        loss = float(np.mean(crps_gaussian_batch(mus, sigmas, obs)))
        if lam_var > 0.0:                            # FIX-V2-PRIORS
            diff = gamma - var_prior_arr
            loss += float(lam_var) * float(np.dot(diff, diff))
        if lam_mu_seasonal > 0.0:                    # FIX-V2-PRIORS
            seasonal_terms = beta * seasonal_mask
            loss += float(lam_mu_seasonal) * float(np.dot(seasonal_terms, seasonal_terms))
        if extra_end > extra_start and (lam_extra_l1 > 0.0 or lam_extra_l2 > 0.0):
            extras = beta[extra_start:extra_end]
            if lam_extra_l2 > 0.0:
                loss += float(lam_extra_l2) * float(np.dot(extras, extras))
            if lam_extra_l1 > 0.0:
                # Smooth L1 surrogate sqrt(b^2 + eps) — preserves L-BFGS-B
                # gradient continuity while pushing weakly-supported
                # coefficients toward zero (Schmidt et al. 2007).
                loss += float(lam_extra_l1) * float(
                    np.sum(np.sqrt(extras * extras + en_eps))
                )
        return loss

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
    old_coefs: dict[str, float] | None = None,    # FIX-V2-PRIORS adaptive ridge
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
        old_coefs: FIX-V2-PRIORS adaptive ridge — the previously-saved
            v2 coefficients (if any) for this (station, target). When
            provided, the variance-ridge strength ``lam_var`` is scaled
            down based on how many OLD coefficients were pegged at the
            OLD bounds: full strength only when the prior fit pathological
            (≥2 pegs), zero strength when the prior fit looked clean
            (0 pegs) or no prior fit exists. See module-level
            ``_FIX_V2_PRIORS_OLD_BOUNDS`` and ``_peg_tier_factor`` for
            the precise schedule. ``None`` (default) preserves first-run
            / no-shrinkage behaviour, identical to the legacy callsite.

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

    # FIX-V2-PRIORS adaptive ridge: scale lam_var by old-fit peg count.
    # Treats the previous coefficients as a diagnostic of how badly
    # the prior fit was constrained, and only shrinks the variance
    # equation toward var_prior when the OLD fit visibly hit its bounds.
    old_pegs = _count_old_pegs(old_coefs)
    tier_factor = _peg_tier_factor(
        old_pegs,
        cold_start_factor=getattr(config, "no_old_coefs_factor", 0.0),
    )
    lam_var_eff = float(config.lam_var) * tier_factor
    logger.info(
        f"FIX-V2-PRIORS adaptive ridge: station={station} target={target} "
        f"old_pegs={old_pegs} lambda_var={lam_var_eff}"
    )

    objective = _make_objective(
        X_mu, Z_var, obs, config.epsilon,
        lam_var=lam_var_eff,                          # FIX-V2-PRIORS adaptive
        lam_mu_seasonal=config.lam_mu_seasonal,       # FIX-V2-PRIORS
        var_prior=np.asarray(config.var_prior, dtype=np.float64),  # FIX-V2-PRIORS
        n_extra_mu=n_extra_mu,                                       # FIX-STAGE2-JOINT-EN
        lam_extra_l1=getattr(config, "lam_extra_l1", 0.0),           # FIX-STAGE2-JOINT-EN
        lam_extra_l2=getattr(config, "lam_extra_l2", 0.0),           # FIX-STAGE2-JOINT-EN
    )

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

    # FIX-V2-PRIORS: NaN/inf guard. If the optimiser produced non-finite
    # coefficients or a non-finite loss, raise so the Lambda's existing
    # `try: fit_seasonal / except ValueError: return 'skipped'` path keeps
    # the previous coefficients in place. The FIX-EMOS-3 holdout gate
    # then continues to gate live trades on known-good params.
    if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
        logger.error(
            "seasonal EMOS produced non-finite output for {}/{}: "
            "x={} fun={} message={}",
            station, target, result.x, result.fun, result.message,
        )
        raise ValueError(
            f"seasonal fit produced non-finite output for {station}/{target}"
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
