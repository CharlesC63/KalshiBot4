"""Stage 5: Non-Gaussian distribution families.

Implements skewed-logistic and censored/truncated Student-t distributions
with their closed-form or numerically integrated CRPS.  Used for stations
that exhibit U-shaped PIT histograms (KDEN downslope, KLAX Santa-Ana) where
the Gaussian assumption is materially violated.

Only enabled for KDEN and KLAX by default (configurable).

References
----------
Gneiting & Raftery (2007) "Strictly Proper Scoring Rules, Prediction,
    and Estimation." JASA 102(477), 359–378.
Taillardat et al. (2016) "Calibrated Ensemble Forecasts Using Quantile
    Regression Forests and Ensemble Model Output Statistics."
    Monthly Weather Review 144, 2375–2393.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from loguru import logger
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import logistic, norm
from scipy.stats import t as student_t

from kalshibot4.shared.calibration.v2._bound_check import warn_on_bound_clip
from kalshibot4.shared.calibration.v2.crps_loss import EPSILON
from kalshibot4.shared.models import EMOSParamsV2


def crps_student_t_closed_form(
    mu: np.ndarray | float,
    sigma: np.ndarray | float,
    nu: np.ndarray | float,
    obs: np.ndarray | float,
) -> np.ndarray:
    """Closed-form CRPS for the (non-truncated) Student-t distribution.

    Gneiting & Raftery (2007) eq. 21:
        CRPS_t(μ, σ, ν, y) = σ · {
            z·(2·F_ν(z) − 1)
            + 2·f_ν(z)·(ν + z²)/(ν − 1)
            − (1/B(½, ν/2)) · 2·√ν / (ν − 1)
        }
    where z = (y − μ)/σ, F_ν is the standard t CDF, f_ν the PDF.

    ν is clipped to ≥ 2 to match :class:`TruncatedStudentT` (finite variance)
    and keep the (ν - 1) denominator well-behaved.

    Used by the v4 tuner to score Student-t candidates without the
    Monte-Carlo noise of :meth:`TruncatedStudentT.crps`.
    """
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    nu = np.maximum(np.asarray(nu, dtype=np.float64), 2.0)
    y = np.asarray(obs, dtype=np.float64)

    z = (y - mu) / np.maximum(sigma, EPSILON)
    cdf = student_t.cdf(z, df=nu)
    pdf = student_t.pdf(z, df=nu)

    log_beta = betaln(0.5, nu / 2.0)
    inv_beta = np.exp(-log_beta)

    bracket = (
        z * (2.0 * cdf - 1.0)
        + 2.0 * pdf * (nu + z * z) / (nu - 1.0)
        - inv_beta * 2.0 * np.sqrt(nu) / (nu - 1.0)
    )
    return sigma * bracket


def mean_crps_student_t(
    mus: np.ndarray,
    sigmas: np.ndarray,
    nus: np.ndarray,
    observations: np.ndarray,
) -> float:
    """Mean closed-form Student-t CRPS over a batch (lower is better)."""
    vals = crps_student_t_closed_form(mus, sigmas, nus, observations)
    return float(np.mean(vals))

_SKEWED_LOGISTIC_COEF_NAMES = (
    "intercept", "mu_slope", "log_var_intercept", "log_var_slope", "log_alpha",
)
_STUDENT_T_COEF_NAMES = (
    "intercept", "mu_slope", "log_var_intercept", "log_var_slope", "log_nu",
)

# Stations for which non-Gaussian is enabled by default.
NON_GAUSSIAN_STATIONS: list[str] = ["kden", "klax"]

# ---------------------------------------------------------------------------
# Skewed-Logistic distribution
# ---------------------------------------------------------------------------


class SkewedLogistic:
    """Skewed-logistic distribution F(x; μ, σ, α).

    Parameterisation follows Taillardat et al. (2016):
        F(x) = [logistic((x - μ)/σ)]^α
        f(x) = α/σ × L((x-μ)/σ) × [L((x-μ)/σ)]^(α-1)
    where L(·) is the standard logistic CDF.

    α > 1 → right-skewed; 0 < α < 1 → left-skewed; α = 1 → logistic.
    """

    @staticmethod
    def cdf(x: np.ndarray, mu: float, sigma: float, alpha: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        sigma = max(sigma, 1e-6)
        alpha = max(alpha, 1e-6)
        L = logistic.cdf((x - mu) / sigma)
        return L ** alpha

    @staticmethod
    def pdf(x: np.ndarray, mu: float, sigma: float, alpha: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        sigma = max(sigma, 1e-6)
        alpha = max(alpha, 1e-6)
        z = (x - mu) / sigma
        L = logistic.cdf(z)
        lpdf = logistic.pdf(z)
        safe_L = np.maximum(L, 1e-15)
        return (alpha / sigma) * lpdf * safe_L ** (alpha - 1.0)

    @staticmethod
    def crps(
        mu: np.ndarray,
        sigma: np.ndarray,
        alpha: np.ndarray,
        obs: np.ndarray,
        n_mc: int = 1000,
    ) -> np.ndarray:
        """CRPS via Monte Carlo integration for the skewed-logistic.

        Args:
            mu: Location parameters, shape (N,).
            sigma: Scale parameters, shape (N,).
            alpha: Shape parameters, shape (N,).
            obs: Observations, shape (N,).
            n_mc: Number of Monte Carlo samples per forecast.

        Returns:
            CRPS values, shape (N,).
        """
        mu = np.asarray(mu, dtype=np.float64)
        sigma = np.asarray(sigma, dtype=np.float64)
        alpha = np.asarray(alpha, dtype=np.float64)
        obs = np.asarray(obs, dtype=np.float64)

        rng = np.random.default_rng(42)
        # Sample quantiles uniformly then apply inverse CDF (ppf).
        u = rng.uniform(0.0, 1.0, (n_mc, len(obs)))
        # Quantile of skewed logistic: Q(p) = mu + sigma * logit(p^(1/alpha))
        alpha_safe = np.maximum(alpha, 1e-6)[None, :]
        sigma_safe = np.maximum(sigma, 1e-6)[None, :]
        p_adj = np.clip(u ** (1.0 / alpha_safe), 1e-9, 1.0 - 1e-9)
        samples = mu[None, :] + sigma_safe * np.log(p_adj / (1.0 - p_adj))

        # CRPS = E|X - y| - 0.5*E|X - X'|
        e_xy = np.mean(np.abs(samples - obs[None, :]), axis=0)
        # Draw second set for |X - X'|.
        u2 = rng.uniform(0.0, 1.0, (n_mc, len(obs)))
        p_adj2 = np.clip(u2 ** (1.0 / alpha_safe), 1e-9, 1.0 - 1e-9)
        samples2 = mu[None, :] + sigma_safe * np.log(p_adj2 / (1.0 - p_adj2))
        e_xx = np.mean(np.abs(samples - samples2), axis=0)

        return e_xy - 0.5 * e_xx


# ---------------------------------------------------------------------------
# Censored truncated Student-t distribution
# ---------------------------------------------------------------------------


class TruncatedStudentT:
    """Censored truncated Student-t distribution for temperature forecasts.

    Parameterisation: location μ, scale σ, degrees-of-freedom ν.
    We do not apply truncation bounds for temperature (unlike precipitation)
    but restrict ν ≥ 2 to ensure finite variance.

    CRPS via numerical integration (Gneiting & Raftery 2007, eq. 21).
    """

    @staticmethod
    def crps(
        mu: np.ndarray,
        sigma: np.ndarray,
        nu: np.ndarray,
        obs: np.ndarray,
        n_mc: int = 1000,
    ) -> np.ndarray:
        """CRPS via Monte Carlo for Student-t distribution.

        Args:
            mu: Location, shape (N,).
            sigma: Scale, shape (N,).
            nu: Degrees of freedom ≥ 2, shape (N,).
            obs: Observations, shape (N,).
            n_mc: Monte Carlo samples.

        Returns:
            CRPS values, shape (N,).
        """
        mu = np.asarray(mu, dtype=np.float64)
        sigma = np.asarray(sigma, dtype=np.float64)
        nu = np.maximum(np.asarray(nu, dtype=np.float64), 2.0)
        obs = np.asarray(obs, dtype=np.float64)

        rng = np.random.default_rng(42)
        # Student-t samples.
        samples = (
            student_t.rvs(df=nu[None, :], size=(n_mc, len(obs)), random_state=rng)
            * sigma[None, :]
            + mu[None, :]
        )
        e_xy = np.mean(np.abs(samples - obs[None, :]), axis=0)
        samples2 = (
            student_t.rvs(df=nu[None, :], size=(n_mc, len(obs)), random_state=rng)
            * sigma[None, :]
            + mu[None, :]
        )
        e_xx = np.mean(np.abs(samples - samples2), axis=0)
        return e_xy - 0.5 * e_xx


# ---------------------------------------------------------------------------
# Fitting functions
# ---------------------------------------------------------------------------


@dataclass
class NonGaussianConfig:
    """Configuration for Stage 5 non-Gaussian fitting."""
    distribution: str = "skewed_logistic"  # "skewed_logistic" | "student_t"
    min_samples: int = 100
    n_mc_crps: int = 500
    max_iter: int = 300
    stations: list[str] = field(default_factory=lambda: list(NON_GAUSSIAN_STATIONS))


def fit_non_gaussian(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    station: str = "",
    target: str = "",
    fitted_date: str = "",
    config: NonGaussianConfig | None = None,
) -> EMOSParamsV2:
    """Fit Stage 5 non-Gaussian EMOS (skewed-logistic or Student-t).

    Falls back to Gaussian seasonal EMOS if:
    - Station not in config.stations.
    - Insufficient samples.
    - Optimisation fails.

    Args:
        ensemble_mean: Shape (N,).
        ensemble_std: Shape (N,).
        doy: Day-of-year, shape (N,).
        observations: Shape (N,).
        station: ICAO identifier.
        target: "max" or "min".
        fitted_date: ISO date string.
        config: Optional :class:`NonGaussianConfig`.

    Returns:
        Fitted :class:`EMOSParamsV2`.
    """
    if config is None:
        config = NonGaussianConfig()

    if station.lower() not in [s.lower() for s in config.stations]:
        logger.info(
            "Station {} not in non-Gaussian list; using seasonal EMOS.", station
        )
        return _gaussian_fallback(ensemble_mean, ensemble_std, doy, observations,
                                  station, target, fitted_date)

    obs = np.asarray(observations, dtype=np.float64)
    ens_mean = np.asarray(ensemble_mean, dtype=np.float64)
    ens_std = np.asarray(ensemble_std, dtype=np.float64)

    if len(obs) < config.min_samples:
        logger.warning(
            "Non-Gaussian: insufficient samples {} < {} for {}/{}; Gaussian fallback.",
            len(obs), config.min_samples, station, target,
        )
        return _gaussian_fallback(ensemble_mean, ensemble_std, doy, observations,
                                  station, target, fitted_date)

    if config.distribution == "skewed_logistic":
        return _fit_skewed_logistic(
            ens_mean, ens_std, obs, station, target, fitted_date, config
        )
    if config.distribution == "student_t":
        return _fit_student_t(
            ens_mean, ens_std, obs, station, target, fitted_date, config
        )

    logger.warning("Unknown distribution {}; Gaussian fallback.", config.distribution)
    return _gaussian_fallback(ensemble_mean, ensemble_std, doy, observations,
                              station, target, fitted_date)


def _fit_skewed_logistic(
    ens_mean: np.ndarray,
    ens_std: np.ndarray,
    obs: np.ndarray,
    station: str,
    target: str,
    fitted_date: str,
    config: NonGaussianConfig,
) -> EMOSParamsV2:
    """Fit skewed-logistic NGR by minimising mean CRPS."""

    def objective(params: np.ndarray) -> float:
        a, b, log_c, log_d, log_alpha = params
        mu = a + b * ens_mean
        sigma = np.maximum(EPSILON, np.exp(log_c) + np.exp(log_d) * ens_std ** 2)
        alpha_arr = np.full(len(obs), max(np.exp(float(log_alpha)), 1e-3))
        crps_vals = SkewedLogistic.crps(mu, sigma, alpha_arr, obs, n_mc=config.n_mc_crps)
        return float(np.mean(crps_vals))

    x0 = np.array([0.0, 1.0, 0.0, 0.0, 0.0])  # log_c=0→c=1, log_alpha=0→α=1
    bounds = [(-20, 20), (0.1, 2.0), (-5, 5), (-5, 5), (-2, 2)]

    try:
        result = minimize(
            objective, x0, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": config.max_iter},
        )
        warn_on_bound_clip(
            values=list(result.x),
            bounds=bounds,
            names=list(_SKEWED_LOGISTIC_COEF_NAMES),
            station=station,
            target=target,
            module="skewed_logistic",
        )
        a, b, log_c, log_d, log_alpha = result.x
        alpha_val = float(np.exp(log_alpha))
        coefficients = {
            "intercept": float(a),
            "mu_slope": float(b),
            "sin_doy": 0.0,
            "cos_doy": 0.0,
            "sin_doy2": 0.0,
            "cos_doy2": 0.0,
            "var_intercept": float(np.exp(log_c)),
            "var_slope": float(np.exp(log_d)),
            "var_sin_doy": 0.0,
            "var_cos_doy": 0.0,
            "alpha": alpha_val,
        }
        return EMOSParamsV2(
            coefficients=coefficients,
            feature_spec=["mu_ens", "sigma_sq_ens", "alpha"],
            distribution_family="skewed_logistic",
            station=station,
            target=target,
            fitted_date=fitted_date,
            training_n=len(obs),
            crps_score=float(result.fun),
        )
    except Exception as exc:
        logger.warning("Skewed-logistic fit failed: {}; Gaussian fallback.", exc)
        return _gaussian_fallback(ens_mean, ens_std, None, obs, station, target, fitted_date)


def _fit_student_t(
    ens_mean: np.ndarray,
    ens_std: np.ndarray,
    obs: np.ndarray,
    station: str,
    target: str,
    fitted_date: str,
    config: NonGaussianConfig,
) -> EMOSParamsV2:
    """Fit Student-t NGR by minimising mean CRPS."""

    def objective(params: np.ndarray) -> float:
        a, b, log_c, log_d, log_nu = params
        mu = a + b * ens_mean
        sigma = np.maximum(EPSILON, np.exp(log_c) + np.exp(log_d) * ens_std ** 2)
        nu_val = max(np.exp(float(log_nu)), 2.0)
        nu_arr = np.full(len(obs), nu_val)
        crps_vals = TruncatedStudentT.crps(mu, sigma, nu_arr, obs, n_mc=config.n_mc_crps)
        return float(np.mean(crps_vals))

    x0 = np.array([0.0, 1.0, 0.0, 0.0, np.log(10.0)])
    bounds = [(-20, 20), (0.1, 2.0), (-5, 5), (-5, 5), (np.log(2), np.log(100))]

    try:
        result = minimize(
            objective, x0, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": config.max_iter},
        )
        warn_on_bound_clip(
            values=list(result.x),
            bounds=bounds,
            names=list(_STUDENT_T_COEF_NAMES),
            station=station,
            target=target,
            module="student_t",
        )
        a, b, log_c, log_d, log_nu = result.x
        coefficients = {
            "intercept": float(a),
            "mu_slope": float(b),
            "sin_doy": 0.0,
            "cos_doy": 0.0,
            "sin_doy2": 0.0,
            "cos_doy2": 0.0,
            "var_intercept": float(np.exp(log_c)),
            "var_slope": float(np.exp(log_d)),
            "var_sin_doy": 0.0,
            "var_cos_doy": 0.0,
            "nu": max(float(np.exp(log_nu)), 2.0),
        }
        return EMOSParamsV2(
            coefficients=coefficients,
            feature_spec=["mu_ens", "sigma_sq_ens", "nu"],
            distribution_family="student_t",
            station=station,
            target=target,
            fitted_date=fitted_date,
            training_n=len(obs),
            crps_score=float(result.fun),
        )
    except Exception as exc:
        logger.warning("Student-t fit failed: {}; Gaussian fallback.", exc)
        return _gaussian_fallback(ens_mean, ens_std, None, obs, station, target, fitted_date)


def _gaussian_fallback(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray | None,
    observations: np.ndarray,
    station: str,
    target: str,
    fitted_date: str,
) -> EMOSParamsV2:
    """Fallback to Stage 1 seasonal EMOS."""
    from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal

    if doy is None:
        doy = np.full(len(observations), 180.0)  # mid-year placeholder

    try:
        return fit_seasonal(
            ensemble_mean=ensemble_mean,
            ensemble_std=ensemble_std,
            doy=doy,
            observations=observations,
            station=station,
            target=target,
            fitted_date=fitted_date,
        )
    except ValueError:
        # If even seasonal fails (too few samples), return default params.
        return EMOSParamsV2(station=station, target=target, fitted_date=fitted_date)


def predict_non_gaussian(
    ensemble_mean: float,
    ensemble_std: float,
    params: EMOSParamsV2,
    threshold: float,
) -> float:
    """Compute P(T > threshold) for a non-Gaussian fitted distribution.

    Args:
        ensemble_mean: Grand-ensemble mean.
        ensemble_std: Grand-ensemble std.
        params: Fitted non-Gaussian :class:`EMOSParamsV2`.
        threshold: Temperature threshold in °F.

    Returns:
        P(T > threshold) in [0, 1].
    """
    a = params.coefficients.get("intercept", 0.0)
    b = params.coefficients.get("mu_slope", 1.0)
    c = params.coefficients.get("var_intercept", 1.0)
    d = params.coefficients.get("var_slope", 1.0)

    mu = a + b * ensemble_mean
    sigma = max(float(np.sqrt(max(EPSILON, c + d * ensemble_std ** 2))), 1e-6)

    family = params.distribution_family

    if family == "skewed_logistic":
        alpha = params.coefficients.get("alpha", 1.0)
        p_below = float(SkewedLogistic.cdf(np.array([threshold]), mu, sigma, alpha)[0])
        return 1.0 - p_below

    if family == "student_t":
        nu = max(params.coefficients.get("nu", 10.0), 2.0)
        z = (threshold - mu) / sigma
        p_below = float(student_t.cdf(z, df=nu))
        return 1.0 - p_below

    # Gaussian fallback.
    z = (threshold - mu) / sigma
    return float(1.0 - norm.cdf(z))


def predict_non_gaussian_as_forecast(
    ensemble_mean: float,
    ensemble_std: float,
    params: EMOSParamsV2,
):
    """CalibratedForecast-returning sibling of :func:`predict_non_gaussian`.

    Unlike the other per-stage siblings, :func:`predict_non_gaussian` returns
    a scalar threshold-exceedance probability rather than ``(mu, sigma)``.
    This sibling mirrors exactly what :func:`predict_v2` does on the Stage-5
    branch: it derives calibrated Gaussian moments from the classical EMOS
    coefficients (``intercept``, ``mu_slope``, ``var_intercept``, ``var_slope``)
    and wraps them in a :class:`CalibratedForecast` via the dispatcher's
    shared ``_make_forecast`` helper. No ``threshold`` argument is taken —
    downstream callers can use ``fc.prob_above(threshold)`` on the returned
    object, which for Stage-5 params uses the Gaussian approximation (matching
    the existing ``CalibratedForecast`` schema).

    See the package-level docstring in :mod:`kalshibot4.shared.calibration.v2`
    for the overall predict-API convention.
    """
    # Local import avoids a circular import with predict.py.
    from kalshibot4.shared.calibration.v2.predict import _make_forecast

    a = params.coefficients.get("intercept", 0.0)
    b = params.coefficients.get("mu_slope", 1.0)
    c = params.coefficients.get("var_intercept", 1.0)
    d = params.coefficients.get("var_slope", 1.0)
    mu_cal = a + b * ensemble_mean
    sigma_cal = float(np.sqrt(max(EPSILON, c + d * ensemble_std ** 2)))
    return _make_forecast(mu_cal, sigma_cal, ensemble_mean, ensemble_std, params)


# ---------------------------------------------------------------------------
# v4 §3 Day 9-10 (re-spec) — calibrated-distribution blend helpers.
# ---------------------------------------------------------------------------


def fit_skewnorm_residuals(
    ensemble_mean: np.ndarray,
    observations: np.ndarray,
) -> tuple[float, float, float, float]:
    """Fit a skew-normal residual model: obs ≈ a + b·μ_ens + SkewNormal(α, scale).

    Linear baseline via least squares, then ``scipy.stats.skewnorm.fit`` on the
    residuals to recover ``(alpha, loc, scale)``. The residual ``loc`` is folded
    back into the intercept ``a`` so the returned residual distribution is
    centred at zero. Falls back to a symmetric Gaussian (alpha=0) on fit
    failure. ``alpha`` is clipped to ``±25`` to avoid numerically unstable tails.

    Returns:
        Tuple ``(a, b, alpha, scale)``.
    """
    from scipy.stats import skewnorm

    mu_ens = np.asarray(ensemble_mean, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)

    # Linear baseline.
    if len(mu_ens) >= 2 and np.std(mu_ens) > 1e-9:
        b, a = np.polyfit(mu_ens, obs, 1)
    else:
        b, a = 1.0, 0.0
    a = float(a)
    b = float(b)
    residuals = obs - (a + b * mu_ens)

    try:
        alpha, loc, scale = skewnorm.fit(residuals)
        alpha = float(np.clip(alpha, -25.0, 25.0))
        scale = float(max(scale, 1e-6))
        # Fold the residual location into the intercept so the returned residual
        # distribution is centred at zero.
        a = a + float(loc)
    except Exception as exc:
        logger.warning("skewnorm.fit failed ({}); symmetric fallback.", exc)
        alpha = 0.0
        scale = float(max(np.std(residuals), 1e-3))

    return a, b, alpha, scale


def sample_skewnorm_conditional(
    a: float,
    b: float,
    alpha: float,
    scale: float,
    ensemble_mean: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``(n_samples, n_obs)`` samples from ``a + b·μ_ens + SkewNormal(α, scale)``.

    Uses ``scipy.stats.skewnorm.rvs`` for the residual draw with ``loc=0`` (the
    location was folded into ``a`` by :func:`fit_skewnorm_residuals`).
    """
    from scipy.stats import skewnorm

    mu_ens = np.asarray(ensemble_mean, dtype=np.float64)
    n_obs = len(mu_ens)
    locations = a + b * mu_ens
    residuals = skewnorm.rvs(
        a=alpha, loc=0.0, scale=max(scale, 1e-6),
        size=(n_samples, n_obs), random_state=rng,
    )
    return locations[None, :] + residuals


def sample_student_t_conditional(
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw ``(n_samples, n_obs)`` samples from Student-t(μ, σ, ν).

    Uses scaled standard Student-t draws so the distribution has location ``μ``
    and scale ``σ`` (i.e. ``X = μ + σ·T_ν``).
    """
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    nu = max(float(nu), 2.0)
    n_obs = len(mu)
    standard = student_t.rvs(df=nu, size=(n_samples, n_obs), random_state=rng)
    return mu[None, :] + sigma[None, :] * standard


def mixture_crps_monte_carlo(
    samples_d1: np.ndarray,
    samples_d2: np.ndarray,
    weight_d1: float,
    observations: np.ndarray,
    rng: np.random.Generator,
    samples_d1_b: np.ndarray | None = None,
    samples_d2_b: np.ndarray | None = None,
) -> float:
    """Mixture CRPS via the empirical-CDF identity ``CRPS = E|X-y| − ½·E|X-X'|``.

    The mixture is realised as a Bernoulli selector: each Monte-Carlo draw picks
    component D1 with probability ``weight_d1``, D2 with probability ``1-w``. To
    estimate ``E|X-X'|`` correctly *at the boundary cases* ``w=0`` and ``w=1``,
    the function needs an *independent* second draw from each component — pass
    ``samples_d1_b`` / ``samples_d2_b`` for the cleanest estimate. When omitted,
    a within-batch permutation along the MC axis is used as a proxy (slightly
    biased at the corners but acceptable for the optimiser's interior).

    Returns:
        Scalar mean CRPS over the observation axis.
    """
    s1 = np.asarray(samples_d1, dtype=np.float64)
    s2 = np.asarray(samples_d2, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)
    w = float(np.clip(weight_d1, 0.0, 1.0))
    n_mc, n_obs = s1.shape

    selector = rng.random((n_mc, n_obs)) < w
    mix = np.where(selector, s1, s2)

    if samples_d1_b is not None and samples_d2_b is not None:
        s1b = np.asarray(samples_d1_b, dtype=np.float64)
        s2b = np.asarray(samples_d2_b, dtype=np.float64)
        selector2 = rng.random((n_mc, n_obs)) < w
        mix2 = np.where(selector2, s1b, s2b)
    else:
        # Within-batch permutation proxy.
        perm = rng.permutation(n_mc)
        selector2 = rng.random((n_mc, n_obs)) < w
        mix2 = np.where(selector2, s1[perm], s2[perm])

    e_xy = np.mean(np.abs(mix - obs[None, :]), axis=0)
    e_xx = np.mean(np.abs(mix - mix2), axis=0)
    return float(np.mean(e_xy - 0.5 * e_xx))
