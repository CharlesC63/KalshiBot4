"""Covariate matrix builders for v2 seasonal EMOS.

Pure functions: no side-effects, fully vectorised with numpy.

References
----------
Gneiting et al. (2005) "Calibrated Probabilistic Forecasting Using Ensemble
    Model Output Statistics and Minimum CRPS Estimation."
    Monthly Weather Review 133, 1098–1118.
Schulz & Lerch (2021) "Machine Learning Methods for Postprocessing Ensemble
    Forecasts of Wind Gusts." arXiv:2106.09512.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Day-of-year trigonometric features
# ---------------------------------------------------------------------------


def doy_to_rad(doy: np.ndarray) -> np.ndarray:
    """Convert integer day-of-year to fractional year in radians (2π×DOY/365)."""
    return 2.0 * np.pi * np.asarray(doy, dtype=np.float64) / 365.0


def seasonal_features(doy: np.ndarray) -> np.ndarray:
    """Build seasonal (sin/cos) covariate columns from day-of-year.

    Returns an array of shape (N, 4) with columns:
        [sin(2π·DOY/365), cos(2π·DOY/365), sin(4π·DOY/365), cos(4π·DOY/365)]

    Args:
        doy: Array of day-of-year values (1–365/366), shape (N,).

    Returns:
        Feature matrix of shape (N, 4).
    """
    rad = doy_to_rad(np.asarray(doy, dtype=np.float64))
    return np.column_stack([
        np.sin(rad),
        np.cos(rad),
        np.sin(2.0 * rad),
        np.cos(2.0 * rad),
    ])


def build_mean_design_matrix(
    mu_ens: np.ndarray,
    doy: np.ndarray,
    extra_features: np.ndarray | None = None,
) -> np.ndarray:
    """Build the design matrix X for the mean equation.

    Columns: [1, mu_ens, sin1, cos1, sin2, cos2, *extra_features]

    Args:
        mu_ens: Ensemble mean, shape (N,).
        doy: Day-of-year, shape (N,).
        extra_features: Optional additional covariates, shape (N, K).

    Returns:
        Design matrix of shape (N, 6 + K).
    """
    n = len(mu_ens)
    intercept = np.ones(n)
    seas = seasonal_features(doy)  # (N, 4)
    parts = [intercept[:, None], np.asarray(mu_ens)[:, None], seas]
    if extra_features is not None:
        parts.append(np.asarray(extra_features))
    return np.concatenate(parts, axis=1)


def build_variance_design_matrix(
    sigma_sq_ens: np.ndarray,
    doy: np.ndarray,
    extra_features: np.ndarray | None = None,
) -> np.ndarray:
    """Build the design matrix Z for the variance equation.

    Columns: [1, sigma_sq_ens, sin1, cos1, *extra_features]

    Only first harmonic for variance (4 parameters vs 6 for mean) to reduce
    over-fitting risk on shorter windows.

    Args:
        sigma_sq_ens: Ensemble variance (std²), shape (N,).
        doy: Day-of-year, shape (N,).
        extra_features: Optional additional covariates, shape (N, K).

    Returns:
        Design matrix of shape (N, 4 + K).
    """
    n = len(sigma_sq_ens)
    intercept = np.ones(n)
    rad = doy_to_rad(np.asarray(doy, dtype=np.float64))
    sin1 = np.sin(rad)
    cos1 = np.cos(rad)
    parts = [intercept[:, None], np.asarray(sigma_sq_ens)[:, None], sin1[:, None], cos1[:, None]]
    if extra_features is not None:
        parts.append(np.asarray(extra_features))
    return np.concatenate(parts, axis=1)


def feature_names_mean(n_extra: int = 0) -> list[str]:
    """Return ordered feature names for the mean design matrix.

    Note: the second column is the slope on ensemble mean — stored as
    ``"mu_slope"`` (not ``"mu_ens"``), consistent with ``EMOSParamsV2`` defaults
    and ``EMOSParamsV2.from_v1()``.
    """
    base = ["intercept", "mu_slope", "sin_doy", "cos_doy", "sin_doy2", "cos_doy2"]
    return base + [f"extra_mu_{i}" for i in range(n_extra)]


def feature_names_variance(n_extra: int = 0) -> list[str]:
    """Return ordered feature names for the variance design matrix."""
    base = ["var_intercept", "var_slope", "var_sin_doy", "var_cos_doy"]
    return base + [f"extra_var_{i}" for i in range(n_extra)]
