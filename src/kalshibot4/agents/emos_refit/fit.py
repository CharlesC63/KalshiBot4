"""Agent 3 — EMOS parameter fitting via L-BFGS-B on mean CRPS.

Runs on Lambda every 6 h: pulls the last 30 days of (ensemble_mean,
ensemble_std, observation) triplets from S3, fits (a, b, c, d) per
(station, target), writes params to S3 + publishes to Redis with a
6.5-hour TTL. Only Agent 3 imports this module.

The trading hot path (Agent 2) never sees the optimizer — it only reads
`shared.calibration.predict` with params loaded from Redis.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from loguru import logger
from scipy.optimize import minimize  # type: ignore[import-not-found]

from kalshibot4.shared.calibration.emos import EPSILON, crps_gaussian_batch
from kalshibot4.shared.models import EMOSParams

# Coefficient input shape accepted by ``_coerce_coefficients``: either an
# ``EMOSParamsV2``-like object with a ``coefficients`` dict, a raw JSON dict,
# or ``None`` (when no incumbent has been written yet).
_RawCoefficients = dict | object | None

MIN_TRAINING_SAMPLES = 5
# Holdout window size used by the weekly deep-refit gate; mirrors the
# value defined in alpha_miner/weekly_regen.py so refit consumers can
# import it from a single place.
HOLDOUT_DAYS = 7
# Holdout improvement ratio used by the weekly deep-refit gate: a new
# fit is marked "improved" only when its holdout CRPS is at least 5%
# lower than the incumbent's (i.e. new < 0.95 * old).
HOLDOUT_MIN_IMPROVEMENT_RATIO = 0.95


def fit(
    ensemble_means: np.ndarray,
    ensemble_stds: np.ndarray,
    observations: np.ndarray,
    station: str = "",
    target: str = "",
) -> EMOSParams:
    """Fit EMOS (a, b, c, d) by minimizing mean CRPS with L-BFGS-B.

    Bounds (ported verbatim from KB3):
        a ∈ [-20, 20]        unconstrained bias correction
        b ∈ [0.5, 1.5]       mean-slope should stay near 1
        c ∈ [eps, 100]       variance floor
        d ∈ [0.1, 10]        variance scaling
    """
    n = len(observations)
    if n < MIN_TRAINING_SAMPLES:
        logger.warning(f"EMOS fit: only {n} samples, returning defaults")
        return EMOSParams(training_n=n, station=station, target=target)

    means = np.asarray(ensemble_means, dtype=np.float64)
    stds = np.asarray(ensemble_stds, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)

    x0 = np.array([0.0, 1.0, 1.0, 1.5])

    def objective(params: np.ndarray) -> float:
        a, b, c, d = params
        mus = a + b * means
        sigmas_sq = np.maximum(EPSILON, c + d * stds**2)
        sigmas = np.sqrt(sigmas_sq)
        return float(np.mean(crps_gaussian_batch(mus, sigmas, obs)))

    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=[
            (-20.0, 20.0),
            (0.5, 1.5),
            (EPSILON, 100.0),
            (0.1, 10.0),
        ],
        options={"maxiter": 500, "ftol": 1e-10},
    )

    if not result.success:
        logger.warning(f"EMOS fit did not converge: {result.message}")

    a, b, c, d = result.x
    params = EMOSParams(
        a=float(a),
        b=float(b),
        c=float(c),
        d=float(d),
        fitted_date=date.today().isoformat(),
        station=station,
        target=target,
        training_n=n,
        crps_score=float(result.fun),
    )
    logger.debug(
        f"EMOS fit[{station}/{target}]: a={params.a:.4f} b={params.b:.4f} "
        f"c={params.c:.4f} d={params.d:.4f} CRPS={params.crps_score:.4f} n={n}"
    )
    return params


# ---------- Weekly deep-refit helpers (Agent 3 / orchestrator) ----------


def _coerce_coefficients(raw: _RawCoefficients) -> dict[str, float] | None:
    """Normalise an S3-loaded EMOSParamsV2 payload to a ``dict[str, float]``.

    Accepts the raw value returned by ``S3Client.get_emos_params_v2_raw``:
    a JSON dict, an :class:`EMOSParamsV2` instance, or ``None`` when no
    incumbent coefficients exist for this (station, target) yet. Returns
    ``None`` in the missing/empty case so the caller can branch on
    "first run vs. holdout-compare" cleanly.
    """
    if raw is None:
        return None
    if isinstance(raw, dict):
        coefs = raw.get("coefficients", raw)
    else:
        coefs = getattr(raw, "coefficients", None)
    if not coefs:
        return None
    return {str(k): float(v) for k, v in dict(coefs).items()}


def score_v2_holdout_crps(
    coefficients: dict[str, float],
    ensemble_means: np.ndarray,
    ensemble_stds: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
) -> float:
    """Score mean Gaussian CRPS for a set of EMOS v2 seasonal coefficients
    on a holdout window.

    Imported lazily from ``shared.calibration.v2`` to keep this module's
    import graph cheap when the v2 path isn't exercised (e.g. v1 unit tests).
    """
    from kalshibot4.shared.calibration.v2.covariates import (
        build_mean_design_matrix,
        build_variance_design_matrix,
        feature_names_mean,
        feature_names_variance,
    )

    means = np.asarray(ensemble_means, dtype=np.float64)
    stds = np.asarray(ensemble_stds, dtype=np.float64)
    doy_arr = np.asarray(doy, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)
    sigma_sq_ens = stds**2

    x_mu = build_mean_design_matrix(means, doy_arr, None)
    z_var = build_variance_design_matrix(sigma_sq_ens, doy_arr, None)
    mu_names = feature_names_mean(0)
    var_names = feature_names_variance(0)

    beta = np.array([coefficients.get(k, 0.0) for k in mu_names], dtype=np.float64)
    gamma = np.array([coefficients.get(k, 0.0) for k in var_names], dtype=np.float64)

    mus = x_mu @ beta
    sigmas_sq = np.maximum(EPSILON, z_var @ gamma)
    sigmas = np.sqrt(sigmas_sq)
    return float(np.mean(crps_gaussian_batch(mus, sigmas, obs)))


# ---------- Online-update / health types (Agent 3-internal) ----------


@dataclass
class CalibrationHealth:
    """Rolling-window health report used by the online updater."""

    station: str = ""
    target: str = ""
    current_crps: float = 0.0
    baseline_crps: float = 0.0
    bias: float = 0.0
    reliability_score: float = 1.0
    status: str = "GREEN"  # GREEN | YELLOW | RED
    reason: str = ""


@dataclass
class RefitDecision:
    """Output of `EMOSOnlineUpdater.add_observation`."""

    should_refit: bool = False
    reason: str = ""
    window_update_pct: float = 0.0
    crps_degradation_pct: float = 0.0
