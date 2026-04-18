"""EMOS calibration — shared `predict` + CRPS helpers.

Ported from KB3 `src/calibration/emos.py` and split along agent boundaries:

- `predict()` + `score()` + CRPS helpers live here (Agent 1 calls these on every
  ingestion cycle; Agent 3 also reuses CRPS during fit).
- `fit()` + `EMOSOnlineUpdater` + `CalibrationHealth` / `RefitDecision` live in
  `kalshibot4.agents.emos_refit` — only Agent 3 needs the optimizer.
- `EMOSParams` and `CalibratedForecast` live in `shared.models` — they cross
  the Redis/S3 boundary and carry a `schema_version`.
- `EMOSParamStore` (file-based persistence) from KB3 is NOT ported; its role
  is replaced by `shared.redis` + `shared.s3`.

Math recap:
    mu_cal = a + b * mu_ens
    sigma_cal^2 = max(epsilon, c + d * sigma_ens^2)
Parameters are fit by minimizing mean CRPS on a 30-day rolling window.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm  # type: ignore[import-not-found]

from kalshibot4.shared.models import CalibratedForecast, EMOSParams

# Minimum variance floor — prevents numerical issues when c + d*sigma^2 goes to zero.
EPSILON = 0.01


def crps_gaussian(mu: float, sigma: float, observation: float) -> float:
    """Closed-form CRPS for a Gaussian forecast distribution.

    CRPS(N(mu, sigma^2), y) = sigma * [z*(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi)]
    where z = (y - mu) / sigma.
    """
    if sigma <= 0:
        return abs(mu - observation)
    z = (observation - mu) / sigma
    return float(
        sigma
        * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    )


def crps_gaussian_batch(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
) -> np.ndarray:
    """Vectorized CRPS over arrays of forecasts and observations."""
    sigmas = np.maximum(sigmas, EPSILON)
    z = (observations - mus) / sigmas
    return sigmas * (
        z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)
    )


def predict(
    ensemble_mean: float,
    ensemble_std: float,
    params: EMOSParams,
) -> CalibratedForecast:
    """Apply fitted EMOS parameters to produce a calibrated Gaussian.

    Args:
        ensemble_mean: Grand-ensemble mean in °F.
        ensemble_std: Grand-ensemble standard deviation in °F.
        params: Fitted EMOS parameters (from Agent 3).

    Returns:
        CalibratedForecast with `prob_above`/`prob_below`/`quantile` helpers.
    """
    mu_cal = params.a + params.b * ensemble_mean
    sigma_sq = max(EPSILON, params.c + params.d * ensemble_std**2)
    sigma_cal = float(np.sqrt(sigma_sq))
    return CalibratedForecast(
        mu_cal=float(mu_cal),
        sigma_cal=sigma_cal,
        params_used=params,
        station=params.station,
        grand_ensemble_mean=float(ensemble_mean),
        grand_ensemble_std=float(ensemble_std),
    )


def score(
    ensemble_means: np.ndarray,
    ensemble_stds: np.ndarray,
    observations: np.ndarray,
    params: EMOSParams,
    brier_thresholds: tuple[int, ...] = (32, 70, 75, 80, 85, 90, 95),
) -> dict:
    """Verification metrics for a fitted set of EMOS parameters.

    Returns a dict with:
        - crps: mean CRPS (lower is better)
        - bias: mean(forecast - obs)
        - sharpness: mean sigma
        - brier_scores: per-threshold Brier scores
        - reliability: empirical vs forecast probability in 10% bins at 80°F
    """
    ensemble_means = np.asarray(ensemble_means, dtype=np.float64)
    ensemble_stds = np.asarray(ensemble_stds, dtype=np.float64)
    observations = np.asarray(observations, dtype=np.float64)

    mus = params.a + params.b * ensemble_means
    sigmas_sq = np.maximum(EPSILON, params.c + params.d * ensemble_stds**2)
    sigmas = np.sqrt(sigmas_sq)

    crps_values = crps_gaussian_batch(mus, sigmas, observations)

    brier_scores: dict[str, float] = {}
    for t in brier_thresholds:
        probs = 1.0 - norm.cdf(t, loc=mus, scale=sigmas)
        outcomes = (observations >= t).astype(float)
        brier_scores[f"{t}F"] = float(np.mean((probs - outcomes) ** 2))

    reliability: dict[str, float] = {}
    probs_80 = 1.0 - norm.cdf(80, loc=mus, scale=sigmas)
    outcomes_80 = (observations >= 80).astype(float)
    bin_edges = np.arange(0.0, 1.1, 0.1)
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs_80 >= lo) & (probs_80 < hi)
        if mask.sum() > 0:
            reliability[f"{int(lo * 100)}-{int(hi * 100)}%"] = float(
                outcomes_80[mask].mean()
            )

    return {
        "crps": float(np.mean(crps_values)),
        "bias": float(np.mean(mus - observations)),
        "sharpness": float(np.mean(sigmas)),
        "brier_scores": brier_scores,
        "reliability": reliability,
    }
