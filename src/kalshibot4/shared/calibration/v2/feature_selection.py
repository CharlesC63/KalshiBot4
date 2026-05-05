"""Phase C3: per-pair backward stepwise AIC feature selection.

Reduces over-fitting on small training folds (n=67–83 per pair) by pruning
extra microclimate covariates whose marginal contribution doesn't justify
the added parameter cost.

Design notes
------------
* Only the **extra** mu and var covariates (Phase C1 additions) are
  candidates for pruning. The legacy 6 mean params (intercept, mu_slope,
  4 seasonal harmonics) and 4 variance params (var_intercept, var_slope,
  var_sin_doy, var_cos_doy) are protected — they are core EMOS structure,
  not microclimate experiments.
* AIC is computed under the Gaussian likelihood implied by the fitted
  (μ, σ) at each training point::

      LL  = -0.5 · Σ [ log(2π·σ²ᵢ) + (yᵢ - μᵢ)² / σ²ᵢ ]
      AIC = 2·k - 2·LL

  where k is the total number of free parameters in the fit (mean coefs
  + variance coefs, including extras). Using Gaussian-LL keeps Phase C3
  consistent with Stage 1's distribution_family="gaussian"; Phase D will
  switch to a skew-t LL if/when the family is upgraded.
* Backward elimination: at each step, try removing each remaining
  extra (mu or var). Refit with that column dropped, compute AIC. Drop
  the one with the largest AIC reduction. Stop when no removal lowers
  AIC.
* The selection result is encoded back onto :class:`EMOSParamsV2` by
  populating only the kept ``extra_*`` keys in ``coefficients``. Dropped
  features have no key (i.e. predict_seasonal's ``coefficients.get(k,
  0.0)`` returns 0 for them, mathematically equivalent to a zeroed
  coefficient). Logging emits the explicit dropped/kept lists for
  diagnostics.

References
----------
Akaike (1974) "A new look at the statistical model identification."
    IEEE Transactions on Automatic Control 19, 716–723.
Burnham & Anderson (2002) Model Selection and Multimodel Inference.
"""

from __future__ import annotations

import os

import numpy as np
from loguru import logger

from kalshibot4.shared.calibration.v2.crps_loss import EPSILON
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig, fit_seasonal


# FIX-STAGE2-FEATURE-SELECT (PHASE_C3, 2026-05-05): env-gated rollout.
def _feature_select_enabled() -> bool:
    return os.environ.get("STAGE2_FEATURE_SELECT", "0") == "1"


def _gaussian_loglik(
    obs: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
) -> float:
    """Gaussian log-likelihood under heteroscedastic (μ, σ).

    LL = -0.5 · Σ [ log(2π·σ²) + (y-μ)² / σ² ]
    """
    sigma_safe = np.maximum(sigma, np.sqrt(EPSILON))
    var = sigma_safe ** 2
    resid = obs - mu
    ll = -0.5 * np.sum(np.log(2.0 * np.pi * var) + (resid ** 2) / var)
    return float(ll)


def _predict_in_sample(
    params,
    ens_mean: np.ndarray,
    ens_std: np.ndarray,
    doy: np.ndarray,
    extra_mu_features: np.ndarray | None,
    extra_var_features: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict (μ, σ) for every training point — vectorized.

    Used to compute AIC after refit. Mirrors the design-matrix construction
    in :func:`fit_seasonal` so the in-sample fit and the AIC calc see the
    same predictions.
    """
    from kalshibot4.shared.calibration.v2.covariates import (
        build_mean_design_matrix,
        build_variance_design_matrix,
        feature_names_mean,
        feature_names_variance,
    )

    n_extra_mu = extra_mu_features.shape[1] if extra_mu_features is not None else 0
    n_extra_var = extra_var_features.shape[1] if extra_var_features is not None else 0

    X_mu = build_mean_design_matrix(ens_mean, doy, extra_mu_features)
    Z_var = build_variance_design_matrix(ens_std ** 2, doy, extra_var_features)

    mu_names = feature_names_mean(n_extra_mu)
    var_names = feature_names_variance(n_extra_var)

    beta = np.array([params.coefficients.get(k, 0.0) for k in mu_names])
    gamma = np.array([params.coefficients.get(k, 0.0) for k in var_names])

    mu_pred = X_mu @ beta
    var_pred = np.maximum(EPSILON, Z_var @ gamma)
    sigma_pred = np.sqrt(var_pred)
    return mu_pred, sigma_pred


def _aic_from_fit(
    params,
    ens_mean: np.ndarray,
    ens_std: np.ndarray,
    doy: np.ndarray,
    obs: np.ndarray,
    extra_mu_features: np.ndarray | None,
    extra_var_features: np.ndarray | None,
) -> float:
    """Compute AIC for a fitted EMOSParamsV2 under Gaussian LL.

    k = total number of fitted free parameters (legacy 6+4 plus any
    extras present in the design matrices passed in).
    """
    n_extra_mu = extra_mu_features.shape[1] if extra_mu_features is not None else 0
    n_extra_var = extra_var_features.shape[1] if extra_var_features is not None else 0
    k = 6 + n_extra_mu + 4 + n_extra_var

    mu_pred, sigma_pred = _predict_in_sample(
        params, ens_mean, ens_std, doy, extra_mu_features, extra_var_features
    )
    ll = _gaussian_loglik(obs, mu_pred, sigma_pred)
    return 2.0 * k - 2.0 * ll


def _drop_column(matrix: np.ndarray | None, idx: int) -> np.ndarray | None:
    """Return ``matrix`` with column ``idx`` removed; ``None`` if matrix becomes empty."""
    if matrix is None:
        return None
    if matrix.shape[1] <= 1:
        return None  # dropping the only column → no extras left
    return np.delete(matrix, idx, axis=1)


def _refit(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    station: str,
    target: str,
    fitted_date: str,
    config: SeasonalEMOSConfig,
    extra_mu: np.ndarray | None,
    extra_var: np.ndarray | None,
):
    """Wrapper around :func:`fit_seasonal` returning ``None`` on insufficient data."""
    try:
        return fit_seasonal(
            ensemble_mean=ensemble_mean,
            ensemble_std=ensemble_std,
            doy=doy,
            observations=observations,
            station=station,
            target=target,
            fitted_date=fitted_date,
            config=config,
            extra_mu_features=extra_mu,
            extra_var_features=extra_var,
        )
    except ValueError as exc:
        logger.warning("AIC refit failed for {}/{}: {}", station, target, exc)
        return None


def select_features_aic(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    extra_mu_features: np.ndarray | None,
    extra_var_features: np.ndarray | None,
    *,
    station: str,
    target: str,
    fitted_date: str,
    config: SeasonalEMOSConfig | None = None,
):
    """Backward stepwise AIC selection over extra mu/var covariates.

    Starts from the full design (all mu + var extras), iteratively removes
    the one extra whose removal yields the largest AIC reduction, stops
    when no removal lowers AIC.

    Returns a tuple::

        (params, kept_mu_idx, kept_var_idx)

    where ``kept_mu_idx`` and ``kept_var_idx`` are sorted lists of the
    original column indices that survived selection. ``params`` is the
    final refit on the selected design.

    If neither input has any extras (both ``None`` or empty), returns the
    plain seasonal-only fit with empty index lists.

    Args:
        ensemble_mean, ensemble_std, doy, observations: training arrays
            (shape (N,) each).
        extra_mu_features: (N, Kmu) or ``None``.
        extra_var_features: (N, Kvar) or ``None``.
        station, target, fitted_date: passed through to fit_seasonal.
        config: SeasonalEMOSConfig (defaults to a fresh one).
    """
    if config is None:
        config = SeasonalEMOSConfig()

    # Speed: AIC trial fits (and the initial full-design fit) only need to converge
    # well enough to produce a comparable AIC. Use a tight L-BFGS-B budget for trials.
    # The FINAL committed fit (after the drop loop ends) re-runs with the full budget.
    import dataclasses as _dc
    trial_config = _dc.replace(config, max_iter=max(60, min(config.max_iter, 100)))

    Kmu = extra_mu_features.shape[1] if extra_mu_features is not None else 0
    Kvar = extra_var_features.shape[1] if extra_var_features is not None else 0

    # Track surviving original indices.
    kept_mu = list(range(Kmu))
    kept_var = list(range(Kvar))

    # Helper: rebuild matrices using the CURRENT kept_mu / kept_var.
    def _build_extras() -> tuple[np.ndarray | None, np.ndarray | None]:
        mu_mat = (
            extra_mu_features[:, kept_mu] if extra_mu_features is not None and kept_mu else None
        )
        var_mat = (
            extra_var_features[:, kept_var]
            if extra_var_features is not None and kept_var
            else None
        )
        return mu_mat, var_mat

    # Initial fit on full design (use trial budget — we only need AIC0 here).
    mu_mat, var_mat = _build_extras()
    current_params = _refit(
        ensemble_mean, ensemble_std, doy, observations,
        station, target, fitted_date, trial_config, mu_mat, var_mat,
    )
    if current_params is None:
        # Couldn't fit even the full design. Bail.
        logger.warning(
            "AIC selection: full-design refit failed for {}/{}. Returning None.",
            station, target,
        )
        return None, [], []

    current_aic = _aic_from_fit(
        current_params, ensemble_mean, ensemble_std, doy, observations,
        mu_mat, var_mat,
    )
    logger.info(
        "AIC selection start [{}/{}]: Kmu={} Kvar={} AIC0={:.3f}",
        station, target, Kmu, Kvar, current_aic,
    )

    iteration = 0
    while True:
        iteration += 1
        candidates: list[tuple[float, str, int]] = []  # (aic, kind, position_in_kept)

        # Try dropping each kept mu extra.
        for i, _orig_idx in enumerate(kept_mu):
            trial_mu = (
                np.delete(extra_mu_features[:, kept_mu], i, axis=1)
                if extra_mu_features is not None and len(kept_mu) > 0
                else None
            )
            if trial_mu is not None and trial_mu.shape[1] == 0:
                trial_mu = None
            trial_var = (
                extra_var_features[:, kept_var]
                if extra_var_features is not None and kept_var
                else None
            )
            trial_params = _refit(
                ensemble_mean, ensemble_std, doy, observations,
                station, target, fitted_date, trial_config, trial_mu, trial_var,
            )
            if trial_params is None:
                continue
            aic = _aic_from_fit(
                trial_params, ensemble_mean, ensemble_std, doy, observations,
                trial_mu, trial_var,
            )
            candidates.append((aic, "mu", i))

        # Try dropping each kept var extra.
        for j, _orig_idx in enumerate(kept_var):
            trial_var = (
                np.delete(extra_var_features[:, kept_var], j, axis=1)
                if extra_var_features is not None and len(kept_var) > 0
                else None
            )
            if trial_var is not None and trial_var.shape[1] == 0:
                trial_var = None
            trial_mu = (
                extra_mu_features[:, kept_mu]
                if extra_mu_features is not None and kept_mu
                else None
            )
            trial_params = _refit(
                ensemble_mean, ensemble_std, doy, observations,
                station, target, fitted_date, trial_config, trial_mu, trial_var,
            )
            if trial_params is None:
                continue
            aic = _aic_from_fit(
                trial_params, ensemble_mean, ensemble_std, doy, observations,
                trial_mu, trial_var,
            )
            candidates.append((aic, "var", j))

        if not candidates:
            break

        best_aic, best_kind, best_pos = min(candidates, key=lambda t: t[0])
        if best_aic >= current_aic:
            # No removal improves AIC → stop.
            break

        # Commit the drop.
        if best_kind == "mu":
            dropped_orig = kept_mu.pop(best_pos)
            logger.info(
                "AIC selection [{}/{}] iter {}: drop extra_mu_{} "
                "AIC {:.3f} → {:.3f}",
                station, target, iteration, dropped_orig, current_aic, best_aic,
            )
        else:
            dropped_orig = kept_var.pop(best_pos)
            logger.info(
                "AIC selection [{}/{}] iter {}: drop extra_var_{} "
                "AIC {:.3f} → {:.3f}",
                station, target, iteration, dropped_orig, current_aic, best_aic,
            )
        current_aic = best_aic

        # Refit the new current model so we have fresh params for the next pass.
        # Trial budget is fine here — AICs are still being compared.
        mu_mat, var_mat = _build_extras()
        new_params = _refit(
            ensemble_mean, ensemble_std, doy, observations,
            station, target, fitted_date, trial_config, mu_mat, var_mat,
        )
        if new_params is None:
            logger.warning(
                "AIC selection [{}/{}]: refit after drop failed. Reverting last drop.",
                station, target,
            )
            # Revert
            if best_kind == "mu":
                kept_mu.insert(best_pos, dropped_orig)
                kept_mu.sort()
            else:
                kept_var.insert(best_pos, dropped_orig)
                kept_var.sort()
            break
        current_params = new_params

    # FINAL fit on the committed feature set with the FULL config budget — this is
    # the params object that ships downstream (its quality matters, not just its AIC).
    final_mu, final_var = _build_extras()
    final_params = _refit(
        ensemble_mean, ensemble_std, doy, observations,
        station, target, fitted_date, config, final_mu, final_var,
    )
    if final_params is not None:
        current_params = final_params
        current_aic = _aic_from_fit(
            current_params, ensemble_mean, ensemble_std, doy, observations,
            final_mu, final_var,
        )

    logger.info(
        "AIC selection done [{}/{}]: kept_mu={} kept_var={} final AIC={:.3f}",
        station, target, kept_mu, kept_var, current_aic,
    )

    # The final current_params was fit on the kept columns. Its coefficient
    # dict uses canonical names (extra_mu_0..extra_mu_{len-1},
    # extra_var_0..extra_var_{len-1}) — but those indices are POSITIONAL in
    # the trimmed matrix, not the original indices. Rename them so
    # downstream predict, which builds the full design from feature_data,
    # picks up the right coefficients via the original indices.
    coefs = dict(current_params.coefficients)
    # Strip current extra_mu_*/extra_var_* keys (they are positional in the trimmed fit).
    drop_keys = [k for k in coefs if k.startswith("extra_mu_") or k.startswith("extra_var_")]
    trimmed_extra_vals: dict[str, float] = {k: coefs.pop(k) for k in drop_keys}

    # Re-key with original indices.
    for new_pos, orig_idx in enumerate(kept_mu):
        old_key = f"extra_mu_{new_pos}"
        if old_key in trimmed_extra_vals:
            coefs[f"extra_mu_{orig_idx}"] = trimmed_extra_vals[old_key]
    for new_pos, orig_idx in enumerate(kept_var):
        old_key = f"extra_var_{new_pos}"
        if old_key in trimmed_extra_vals:
            coefs[f"extra_var_{orig_idx}"] = trimmed_extra_vals[old_key]

    current_params.coefficients = coefs

    # Trim feature_spec to match — keep legacy 10 plus selected extras with
    # original-index naming.
    legacy_mu = ["intercept", "mu_slope", "sin_doy", "cos_doy", "sin_doy2", "cos_doy2"]
    legacy_var = ["var_intercept", "var_slope", "var_sin_doy", "var_cos_doy"]
    new_spec = (
        legacy_mu
        + [f"extra_mu_{i}" for i in kept_mu]
        + legacy_var
        + [f"extra_var_{j}" for j in kept_var]
    )
    current_params.feature_spec = new_spec

    return current_params, kept_mu, kept_var
