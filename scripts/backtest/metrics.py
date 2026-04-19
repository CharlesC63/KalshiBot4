"""Verification metrics for probabilistic temperature forecasts.

All functions are vectorised with numpy and operate on arrays.
No pandas dependency; callers convert DataFrames to arrays before passing.

Metrics implemented
-------------------
crps_gaussian_batch     : Closed-form CRPS for Gaussian forecasts
crps_sample_batch       : Energy-score CRPS from ensemble samples
crpss                   : CRPS Skill Score vs an arbitrary baseline
brier_score             : Brier score at one or more temperature thresholds
pit_values              : PIT (probability integral transform) values
pit_chi_squared         : Chi-squared uniformity test for PIT histogram
reliability_diagram_data: Binned reliability data for plotting
sharpness               : Mean σ_cal
bias                    : Mean (μ_cal − obs)
mae                     : Mean absolute error of median

References
----------
Gneiting & Raftery (2007) "Strictly Proper Scoring Rules, Prediction,
    and Estimation." JASA 102(477), 359–378.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from loguru import logger
from scipy.stats import chi2, norm

if TYPE_CHECKING:
    from kalshibot4.shared.models import EMOSParamsV2

# ---------------------------------------------------------------------------
# CRPS — Gaussian
# ---------------------------------------------------------------------------

EPSILON = 0.01


def crps_gaussian_batch(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
) -> np.ndarray:
    """Closed-form CRPS for Gaussian forecasts.

    Args:
        mus: Calibrated means, shape (N,).
        sigmas: Calibrated standard deviations, shape (N,).
        observations: Verifying observations, shape (N,).

    Returns:
        CRPS values, shape (N,).
    """
    sigmas = np.maximum(np.asarray(sigmas, dtype=np.float64), EPSILON)
    mus = np.asarray(mus, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)
    z = (obs - mus) / sigmas
    return sigmas * (
        z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)
    )


def crps_by_family(
    params: EMOSParamsV2,
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
    n_mc: int = 10_000,
) -> np.ndarray:
    """Dispatch CRPS computation on ``params.distribution_family``.

    For ``gaussian`` (default), this returns the exact closed-form CRPS
    from :func:`crps_gaussian_batch` — bit-identical to the pre-existing
    Gaussian path. For ``skewed_logistic`` and ``student_t`` (Stage 5), it
    delegates to the Monte-Carlo implementations in
    :mod:`kalshibot4.shared.calibration.v2.distributions`, using the shape
    parameters stored in ``params.coefficients`` (``alpha`` or ``nu``).

    Args:
        params: Fitted :class:`EMOSParamsV2`. Its ``distribution_family``
            and ``coefficients`` determine which backend is used.
        mus: Calibrated location parameters, shape (N,).
        sigmas: Calibrated scale parameters, shape (N,).
        observations: Verifying observations, shape (N,).
        n_mc: Monte-Carlo sample size for non-Gaussian families.

    Returns:
        Per-sample CRPS, shape (N,).
    """
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)

    family = getattr(params, "distribution_family", "gaussian") or "gaussian"

    if family == "gaussian":
        return crps_gaussian_batch(mus, sigmas, obs)

    # Import here to avoid a circular dependency with distributions.py.
    from kalshibot4.shared.calibration.v2.distributions import (
        SkewedLogistic,
        TruncatedStudentT,
    )

    if family == "skewed_logistic":
        alpha_val = float(params.coefficients.get("alpha", 1.0))
        alpha_arr = np.full(len(obs), max(alpha_val, 1e-6), dtype=np.float64)
        return SkewedLogistic.crps(mus, sigmas, alpha_arr, obs, n_mc=n_mc)

    if family == "student_t":
        nu_val = float(params.coefficients.get("nu", 10.0))
        nu_arr = np.full(len(obs), max(nu_val, 2.0), dtype=np.float64)
        return TruncatedStudentT.crps(mus, sigmas, nu_arr, obs, n_mc=n_mc)

    logger.warning(
        "crps_by_family: unknown distribution_family={!r}; falling back to Gaussian.",
        family,
    )
    return crps_gaussian_batch(mus, sigmas, obs)


def crps_sample_batch(
    samples: np.ndarray,
    observations: np.ndarray,
) -> np.ndarray:
    """Energy-score CRPS from ensemble samples (Fair CRPS).

    CRPS = E|X - y| - 0.5 * E|X - X'|

    Args:
        samples: Ensemble draws, shape (N, M).
        observations: Observations, shape (N,).

    Returns:
        CRPS values, shape (N,).
    """
    samples = np.asarray(samples, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)
    n, m = samples.shape
    # E|X - y|
    e_xy = np.mean(np.abs(samples - obs[:, None]), axis=1)
    # E|X - X'|  (unbiased via double-sum formula)
    e_xx = np.zeros(n)
    for j in range(m):
        for k in range(j + 1, m):
            e_xx += np.abs(samples[:, j] - samples[:, k])
    e_xx = 2.0 * e_xx / (m * (m - 1)) if m > 1 else e_xx
    return e_xy - 0.5 * e_xx


def crpss(
    crps_model: np.ndarray,
    crps_baseline: np.ndarray,
) -> float:
    """CRPS Skill Score vs an arbitrary baseline.

    CRPSS = 1 - mean_CRPS_model / mean_CRPS_baseline

    Args:
        crps_model: Per-sample CRPS of the model being evaluated, shape (N,).
        crps_baseline: Per-sample CRPS of the baseline model, shape (N,).

    Returns:
        CRPSS scalar (positive = better than baseline; 1.0 = perfect).
    """
    mean_model = np.mean(np.asarray(crps_model, dtype=np.float64))
    mean_base = np.mean(np.asarray(crps_baseline, dtype=np.float64))
    if mean_base == 0.0:
        return 0.0
    return float(1.0 - mean_model / mean_base)


# ---------------------------------------------------------------------------
# Brier scores
# ---------------------------------------------------------------------------


def brier_score(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
    thresholds: list[int] = (32, 70, 75, 80, 85, 90, 95),
) -> dict[str, float]:
    """Brier scores at each temperature threshold.

    P(T > threshold) is derived from the Gaussian calibrated distribution.

    Args:
        mus: Calibrated means, shape (N,).
        sigmas: Calibrated stds, shape (N,).
        observations: Observations, shape (N,).
        thresholds: Temperature thresholds in °F.

    Returns:
        Dict mapping "XXF" → Brier score.
    """
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.maximum(np.asarray(sigmas, dtype=np.float64), EPSILON)
    obs = np.asarray(observations, dtype=np.float64)

    result: dict[str, float] = {}
    for t in thresholds:
        probs = 1.0 - norm.cdf(t, loc=mus, scale=sigmas)
        outcomes = (obs >= t).astype(float)
        result[f"{t}F"] = float(np.mean((probs - outcomes) ** 2))
    return result


# ---------------------------------------------------------------------------
# PIT
# ---------------------------------------------------------------------------


def pit_values(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
) -> np.ndarray:
    """Probability Integral Transform (PIT) values.

    For a perfectly calibrated Gaussian, PIT values are U[0,1].

    Args:
        mus: Calibrated means, shape (N,).
        sigmas: Calibrated stds, shape (N,).
        observations: Observations, shape (N,).

    Returns:
        PIT values in [0, 1], shape (N,).
    """
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.maximum(np.asarray(sigmas, dtype=np.float64), EPSILON)
    obs = np.asarray(observations, dtype=np.float64)
    return norm.cdf(obs, loc=mus, scale=sigmas)


def pit_chi_squared(
    pit: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Chi-squared uniformity test for PIT histogram.

    Args:
        pit: PIT values in [0, 1], shape (N,).
        n_bins: Number of histogram bins.

    Returns:
        Tuple (chi2_stat, p_value).  Low p-value → poor calibration.
    """
    pit = np.asarray(pit, dtype=np.float64)
    counts, _ = np.histogram(pit, bins=n_bins, range=(0.0, 1.0))
    expected = len(pit) / n_bins
    chi2_stat = float(np.sum((counts - expected) ** 2 / expected))
    p_value = float(1.0 - chi2.cdf(chi2_stat, df=n_bins - 1))
    return chi2_stat, p_value


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------


def reliability_diagram_data(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
    threshold: float = 80.0,
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """Compute reliability diagram data (forecast probability vs observed frequency).

    Args:
        mus: Calibrated means, shape (N,).
        sigmas: Calibrated stds, shape (N,).
        observations: Observations, shape (N,).
        threshold: Temperature threshold in °F.
        n_bins: Number of probability bins.

    Returns:
        Dict with "forecast_prob" and "observed_freq" lists, each of length n_bins.
    """
    mus = np.asarray(mus, dtype=np.float64)
    sigmas = np.maximum(np.asarray(sigmas, dtype=np.float64), EPSILON)
    obs = np.asarray(observations, dtype=np.float64)

    probs = 1.0 - norm.cdf(threshold, loc=mus, scale=sigmas)
    outcomes = (obs >= threshold).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    forecast_prob: list[float] = []
    observed_freq: list[float] = []

    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1])
        if mask.sum() > 0:
            forecast_prob.append(float(probs[mask].mean()))
            observed_freq.append(float(outcomes[mask].mean()))
        else:
            mid = 0.5 * (edges[i] + edges[i + 1])
            forecast_prob.append(float(mid))
            observed_freq.append(float("nan"))

    return {"forecast_prob": forecast_prob, "observed_freq": observed_freq}


# ---------------------------------------------------------------------------
# Summary scalars
# ---------------------------------------------------------------------------


def sharpness(sigmas: np.ndarray) -> float:
    """Mean σ_cal (lower = sharper forecast)."""
    return float(np.mean(np.asarray(sigmas, dtype=np.float64)))


def bias(mus: np.ndarray, observations: np.ndarray) -> float:
    """Mean calibrated mean minus observation."""
    return float(np.mean(
        np.asarray(mus, dtype=np.float64) - np.asarray(observations, dtype=np.float64)
    ))


def mae(mus: np.ndarray, observations: np.ndarray) -> float:
    """Mean absolute error of the calibrated median (= mean for Gaussian)."""
    return float(np.mean(np.abs(
        np.asarray(mus, dtype=np.float64) - np.asarray(observations, dtype=np.float64)
    )))


def _crps_by_family_array(mus, sigmas, obs, families):
    """Per-row CRPS, grouped by family string (default alpha=1.0, nu=10.0)."""
    out = np.empty(len(obs), dtype=np.float64)
    fam_arr = np.asarray(families)
    for fam in np.unique(fam_arr):
        m = fam_arr == fam
        if fam == "skewed_logistic":
            from kalshibot4.shared.calibration.v2.distributions import SkewedLogistic
            out[m] = SkewedLogistic.crps(mus[m], sigmas[m], np.ones(int(m.sum())), obs[m])
        elif fam == "student_t":
            from kalshibot4.shared.calibration.v2.distributions import TruncatedStudentT
            out[m] = TruncatedStudentT.crps(mus[m], sigmas[m], np.full(int(m.sum()), 10.0), obs[m])
        else:
            out[m] = crps_gaussian_batch(mus[m], sigmas[m], obs[m])
    return out


def compute_all_metrics(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
    baseline_crps: np.ndarray | None = None,
    thresholds: list[int] = (32, 70, 75, 80, 85, 90, 95),
    distribution_families: np.ndarray | None = None,
) -> dict:
    """Compute all standard metrics and return as a flat dict.

    Args:
        mus: Calibrated means, shape (N,).
        sigmas: Calibrated stds, shape (N,).
        observations: Observations, shape (N,).
        baseline_crps: Optional baseline CRPS for computing CRPSS.
        thresholds: Brier score thresholds.
        distribution_families: Optional per-row family labels. When None
            (or all-gaussian), CRPS is the bit-identical closed-form
            Gaussian path; otherwise dispatched per-family.

    Returns:
        Dict with all metrics.
    """
    if distribution_families is None:
        crps_vals = crps_gaussian_batch(mus, sigmas, observations)
    else:
        crps_vals = _crps_by_family_array(
            np.asarray(mus, dtype=np.float64),
            np.asarray(sigmas, dtype=np.float64),
            np.asarray(observations, dtype=np.float64),
            np.asarray(distribution_families),
        )
    pit = pit_values(mus, sigmas, observations)
    chi2_stat, chi2_p = pit_chi_squared(pit)
    brier = brier_score(mus, sigmas, observations, list(thresholds))

    result: dict = {
        "crps": float(np.mean(crps_vals)),
        "bias": bias(mus, observations),
        "mae": mae(mus, observations),
        "sharpness": sharpness(sigmas),
        "pit_chi2_stat": chi2_stat,
        "pit_chi2_pvalue": chi2_p,
        "brier_scores": brier,
        "n": len(observations),
    }
    if baseline_crps is not None:
        result["crpss"] = crpss(crps_vals, baseline_crps)

    return result
