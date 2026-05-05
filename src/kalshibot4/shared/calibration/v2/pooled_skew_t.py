"""Phase D: Pooled Student-t shape parameter for residual distribution.

Adds a globally-pooled shape parameter ν to each pair's calibrated forecast
distribution, replacing the implicit Gaussian assumption with a Student-t.
The (μ, σ) calibration model — including all Stage 1 seasonal harmonics,
Stage 2 microclimate covariates, Phase C1 variance covariates, Phase C2
regime gates, and Phase C3 AIC selection — is unchanged. Only the residual
distribution shape changes.

Why pool ν globally?
    Per-pair ν fitting on n=67–83 samples is unreliable; the MLE has wide
    confidence intervals (σ_ν ≈ ν / √(2k) ≈ 0.5·ν for ν=10, k=80). Pooling
    across all 10 pairs (combined n ≈ 700–800) tightens the CI by √10 ≈ 3.2×
    and reflects the operational claim that all KB4 stations share a similar
    tail-fatness regime conditional on having been Gaussian-corrected.

Workflow
--------
1. Fit each pair's Gaussian (μ, σ) using Stage 1/2/2+C1+C2+C3.
2. Compute in-sample standardized residuals z_i = (y_i - μ_i) / σ_i.
3. Concatenate z_i across all pairs (training fold).
4. MLE-fit a single global ν on the pooled z's.
5. At evaluation time, swap the residual distribution from N(0,1) to t(ν).
6. Per-pair selection: only ship Phase D if the pair's holdout CRPS under
   t(ν_global) is at least 1% better than under N(0, 1).

References
----------
Lange et al. (1989) "Robust statistical modeling using the t distribution."
    JASA 84(408), 881–896.
Hansen (1994) "Autoregressive conditional density estimation."
    International Economic Review 35(3), 705–730.
Schulz & Lerch (2021) "Machine Learning Methods for Postprocessing Ensemble
    Forecasts of Wind Gusts." arXiv:2106.09512 — uses pooled distribution
    shape parameters in limited-data EMOS regimes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from loguru import logger
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t

from kalshibot4.shared.calibration.v2.crps_loss import EPSILON


# FIX-STAGE2-SKEW-T (PHASE_D, 2026-05-05): env-gated rollout.
def _skew_t_enabled() -> bool:
    return os.environ.get("STAGE2_SKEW_T_POOLED", "0") == "1"


# Bounds for the pooled Student-t shape parameter. ν → ∞ is Gaussian limit;
# ν < 2 has infinite variance which is not appropriate for temperature
# residuals after Gaussian centering. The upper bound 100 is generous: at
# ν=100 the t and N PDFs differ by < 0.1% in the centre and the tails are
# Gaussian-indistinguishable for any practical sample size.
NU_MIN = 3.0
NU_MAX = 100.0


@dataclass
class PooledSkewTFit:
    """Result of pooling residuals and fitting a global ν.

    Attributes:
        nu: Fitted Student-t degrees of freedom.
        n_residuals: Total pooled residual count (across all pairs).
        nll: Negative log-likelihood at the MLE.
        gaussian_nll: NLL under the Gaussian-equivalent (ν → ∞) model
            for sanity checking. If gaussian_nll - nll is small (<1%
            relative), pooling Student-t adds no value.
    """
    nu: float
    n_residuals: int
    nll: float
    gaussian_nll: float

    @property
    def relative_improvement_vs_gaussian(self) -> float:
        """Fraction by which Student-t LL beats Gaussian LL (positive = better)."""
        if self.gaussian_nll == 0.0:
            return 0.0
        return (self.gaussian_nll - self.nll) / abs(self.gaussian_nll)


def _student_t_nll(nu: float, z: np.ndarray) -> float:
    """Negative log-likelihood of standardized residuals under t(ν).

    Args:
        nu: Degrees of freedom.
        z: Standardized residuals (mean ≈ 0, std ≈ 1), shape (N,).
    """
    if nu < 2.0:
        return float("inf")
    return float(-np.sum(student_t.logpdf(z, df=nu)))


def _gaussian_nll(z: np.ndarray) -> float:
    """NLL of standardized residuals under N(0, 1).

    Used as a sanity check — if pooled t-MLE doesn't beat this, ν is
    effectively infinite and Phase D adds no value.
    """
    return float(0.5 * np.sum(z ** 2 + np.log(2.0 * np.pi)))


def fit_pooled_nu(residuals: np.ndarray) -> PooledSkewTFit:
    """Fit a single global Student-t shape parameter on pooled residuals.

    Args:
        residuals: Pooled standardized residuals (across all pairs),
            shape (N,). Each element is (y_i - μ_i) / σ_i where μ_i, σ_i
            come from each pair's calibrated Gaussian fit.

    Returns:
        :class:`PooledSkewTFit` with the MLE ν and diagnostic NLLs.
    """
    z = np.asarray(residuals, dtype=np.float64)
    z = z[np.isfinite(z)]
    if len(z) < 50:
        logger.warning(
            "Pooled ν fit: insufficient residuals ({} < 50). "
            "Returning Gaussian-equivalent ν=NU_MAX.",
            len(z),
        )
        return PooledSkewTFit(
            nu=NU_MAX,
            n_residuals=len(z),
            nll=_gaussian_nll(z) if len(z) > 0 else 0.0,
            gaussian_nll=_gaussian_nll(z) if len(z) > 0 else 0.0,
        )

    res = minimize_scalar(
        _student_t_nll,
        bounds=(NU_MIN, NU_MAX),
        method="bounded",
        args=(z,),
        options={"xatol": 1e-3},
    )
    nu_hat = float(res.x)
    nll_hat = float(res.fun)
    gnll = _gaussian_nll(z)

    logger.info(
        "Pooled ν MLE: nu={:.2f} (bounds=[{:.0f}, {:.0f}]), "
        "n_residuals={}, NLL={:.3f}, Gaussian-NLL={:.3f}, Δ={:.3%}",
        nu_hat, NU_MIN, NU_MAX, len(z), nll_hat, gnll,
        (gnll - nll_hat) / abs(gnll) if gnll != 0 else 0.0,
    )

    return PooledSkewTFit(
        nu=nu_hat,
        n_residuals=len(z),
        nll=nll_hat,
        gaussian_nll=gnll,
    )


def standardize_residuals(
    obs: np.ndarray,
    mu_cal: np.ndarray,
    sigma_cal: np.ndarray,
) -> np.ndarray:
    """Compute standardized residuals z = (y - μ) / σ.

    Uses :data:`EPSILON` floor on σ to avoid divide-by-zero when sigma
    saturates the var_intercept floor.
    """
    sigma_safe = np.maximum(np.asarray(sigma_cal, dtype=np.float64), float(np.sqrt(EPSILON)))
    return (np.asarray(obs, dtype=np.float64) - np.asarray(mu_cal, dtype=np.float64)) / sigma_safe


def crps_student_t(
    mu: np.ndarray,
    sigma: np.ndarray,
    nu: float,
    obs: np.ndarray,
    n_mc: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Vectorized CRPS for Student-t(μ, σ, ν) via Monte Carlo.

    Args:
        mu: Location parameters, shape (N,).
        sigma: Scale parameters (Gaussian-equivalent σ; the t scale equals
            σ · sqrt((ν-2)/ν) so the resulting variance equals σ², matching
            the Gaussian fit). Shape (N,).
        nu: Single global degrees-of-freedom (scalar).
        obs: Observations, shape (N,).
        n_mc: Number of MC samples per forecast.
        seed: RNG seed for reproducibility.

    Returns:
        CRPS values, shape (N,).
    """
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    nu = max(float(nu), 2.001)

    # Rescale σ → σ_t so that Var(t·σ_t) = σ² (matches Gaussian variance).
    # Var(t_ν) = ν / (ν - 2) for ν > 2. So scale factor = sqrt((ν-2)/ν).
    sigma_t = sigma * np.sqrt((nu - 2.0) / nu)

    rng = np.random.default_rng(seed)
    n = len(obs)
    # Sample once for E|X-y|.
    samples = student_t.rvs(df=nu, size=(n_mc, n), random_state=rng) * sigma_t[None, :] + mu[None, :]
    e_xy = np.mean(np.abs(samples - obs[None, :]), axis=0)

    # Sample again for E|X-X'|.
    samples2 = student_t.rvs(df=nu, size=(n_mc, n), random_state=rng) * sigma_t[None, :] + mu[None, :]
    e_xx = np.mean(np.abs(samples - samples2), axis=0)

    return e_xy - 0.5 * e_xx


def crps_gaussian_match(
    mu: np.ndarray,
    sigma: np.ndarray,
    obs: np.ndarray,
) -> np.ndarray:
    """Closed-form Gaussian CRPS for the same (μ, σ, y) triples.

    Convenience wrapper used by Phase E to compare Gaussian vs Student-t
    CRPS pair-by-pair. Reuses the v1 batch CRPS implementation.
    """
    from kalshibot4.shared.calibration.v2.crps_loss import crps_gaussian_batch
    return crps_gaussian_batch(
        np.asarray(mu, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(obs, dtype=np.float64),
    )


def per_pair_skew_t_gain(
    mu_holdout: np.ndarray,
    sigma_holdout: np.ndarray,
    obs_holdout: np.ndarray,
    nu_global: float,
    n_mc: int = 1000,
) -> tuple[float, float, float]:
    """Compute the holdout CRPS gain from swapping Gaussian → t(ν_global).

    Args:
        mu_holdout, sigma_holdout, obs_holdout: per-pair holdout arrays.
        nu_global: pooled ν (from fit_pooled_nu on training residuals).
        n_mc: MC samples for the t-CRPS.

    Returns:
        Tuple ``(crps_gauss, crps_t, relative_improvement)`` where
        ``relative_improvement = (crps_gauss - crps_t) / crps_gauss``.
        Positive = Student-t is better.
    """
    crps_g = float(np.mean(crps_gaussian_match(mu_holdout, sigma_holdout, obs_holdout)))
    crps_t = float(np.mean(crps_student_t(mu_holdout, sigma_holdout, nu_global, obs_holdout, n_mc=n_mc)))
    if crps_g <= 0:
        return crps_g, crps_t, 0.0
    rel = (crps_g - crps_t) / crps_g
    return crps_g, crps_t, rel


def predict_skew_t_prob_above(
    mu_cal: float,
    sigma_cal: float,
    nu: float,
    threshold: float,
) -> float:
    """Compute P(T > threshold) under the Student-t-tailed distribution.

    Args:
        mu_cal: Calibrated mean from the Gaussian Stage 1/2 fit.
        sigma_cal: Calibrated standard deviation (Gaussian-equivalent).
        nu: Pooled degrees-of-freedom.
        threshold: Decision boundary in °F.

    Returns:
        P(T > threshold), in [0, 1]. The σ used for the t-CDF is
        rescaled so that Var = σ_cal² (variance-matched).
    """
    nu = max(float(nu), 2.001)
    sigma_t = float(sigma_cal) * float(np.sqrt((nu - 2.0) / nu))
    sigma_t = max(sigma_t, float(np.sqrt(EPSILON)))
    z = (float(threshold) - float(mu_cal)) / sigma_t
    return float(1.0 - student_t.cdf(z, df=nu))
