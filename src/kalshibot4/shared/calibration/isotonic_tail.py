"""Phase E.5 — ML isotonic tail correction (FIX-EMOS-7 follow-up).

The classical FIX-EMOS-7 wrapper inflates ``σ_cal`` by a single scalar
``k_st = max(1.0, σ_resid_30d / σ_pred_30d)`` per (station, target). That
catches global tail-fattening but cannot model *non-monotone-tail*
behaviour: e.g. KSEA Tmax forecasts that are well-calibrated near the
median but blow up the predicted residual at z = 2.5σ. This module fits a
non-parametric, monotonic mapping from ``|z_pred|`` (forecast standardized
residual) to ``|z_obs|`` (realized standardized residual) using
:class:`sklearn.isotonic.IsotonicRegression` with ``increasing=True`` and
``out_of_bounds="clip"``.

The output of the isotonic mapping is converted back to a *per-call*
inflation factor ``k_iso(z) = E[|z_obs| | |z_pred| = z]`` and combined
with the classical scalar inside :mod:`tail_calibration`:
``k_final = clip(max(k_classical, k_iso), 1.0, 3.0)``.

Persistence
-----------
The fitted estimator + a small training-summary dict are pickled with
``joblib.dump`` and uploaded to
``s3://<bucket>/coefs/isotonic_tail/<station>/<target>/latest.pkl``. The
populator script (``scripts/populate_tail_cal_residual_stats.py``) is the
only writer; the trading agent only reads via :func:`load_isotonic_model`.

Why isotonic vs. e.g. quantile regression
-----------------------------------------
* Isotonic is monotone-by-construction — a property we want for any
  inflation factor (more dispersion ⇒ no less inflation).
* It is non-parametric — no risk of mis-specifying a Gaussian tail when
  the residuals are e.g. bimodal.
* It is cheap to fit (n log n) and trivially serialisable.

We deliberately do NOT use a tree-based regressor: we want a smooth,
monotone function and not the local-jumpy step structure of a tree.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any

import joblib  # type: ignore[import-untyped]
import numpy as np
from loguru import logger
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]

# Floor for raw |z|. Below this we treat the bin as "core" and skip the
# isotonic correction entirely (k_iso = 1). Stops the wrapper from
# pretending to know about a region where it has no signal.
ISOTONIC_Z_FLOOR = 0.5

# Hard cap on the per-call inflation factor returned by
# `apply_isotonic_correction`. Same as `tail_calibration` cap to keep the
# combined factor bounded in [1, 3].
ISOTONIC_K_CAP = 3.0

# Minimum sample size before we trust a fit. Below this, `fit_isotonic_tail`
# refuses and returns None — the caller must fall back to the classical
# scalar.
MIN_SAMPLES_FOR_FIT = 100


@dataclass(frozen=True)
class IsotonicTailModel:
    """Trained isotonic tail correction for one (station, target).

    The estimator itself is wrapped in a frozen dataclass so callers
    cannot accidentally mutate ``training_n``/``rmse``/``fit_utc`` after
    persistence — those fields are purely audit metadata that should
    travel together with the estimator.
    """

    estimator: IsotonicRegression
    training_n: int
    rmse: float
    z_pred_min: float
    z_pred_max: float
    fit_utc: str


def fit_isotonic_tail(
    z_pred: np.ndarray,
    z_obs: np.ndarray,
    fit_utc: str,
) -> IsotonicTailModel | None:
    """Fit ``IsotonicRegression`` on ``(|z_pred|, |z_obs|)`` pairs.

    Returns ``None`` if the input is degenerate (n < MIN_SAMPLES_FOR_FIT,
    all-zero predictor, NaN/inf, etc.). Caller must treat ``None`` as
    "no model — use classical k_st only".

    ``z_pred`` and ``z_obs`` are 1-D arrays of the SAME length; both are
    raw (signed) standardized residuals. We take ``abs()`` here so the
    isotonic fit always runs on the magnitude.
    """
    if z_pred.shape != z_obs.shape:
        logger.warning(
            "isotonic_tail: shape mismatch z_pred={} z_obs={}",
            z_pred.shape,
            z_obs.shape,
        )
        return None

    mask = np.isfinite(z_pred) & np.isfinite(z_obs)
    n_finite = int(mask.sum())
    if n_finite < MIN_SAMPLES_FOR_FIT:
        logger.warning(
            "isotonic_tail: insufficient finite samples ({} < {})",
            n_finite,
            MIN_SAMPLES_FOR_FIT,
        )
        return None

    x = np.abs(z_pred[mask])
    y = np.abs(z_obs[mask])
    if x.max() <= 0 or y.max() <= 0:
        logger.warning("isotonic_tail: degenerate input (max|z|<=0)")
        return None

    estimator = IsotonicRegression(increasing=True, out_of_bounds="clip")
    estimator.fit(x, y)
    y_hat = estimator.predict(x)
    rmse = float(math.sqrt(float(np.mean((y - y_hat) ** 2))))
    return IsotonicTailModel(
        estimator=estimator,
        training_n=n_finite,
        rmse=rmse,
        z_pred_min=float(x.min()),
        z_pred_max=float(x.max()),
        fit_utc=fit_utc,
    )


def apply_isotonic_correction(
    model: IsotonicTailModel | None,
    z_pred: float,
    *,
    cap: float = ISOTONIC_K_CAP,
) -> float:
    """Return ``k_iso(z) = clip(|z_obs_hat| / |z_pred|, 1.0, cap)``.

    Concretely: the isotonic prediction at ``|z_pred|`` is what we
    EXPECT |z_obs| to look like at that forecast magnitude. If the ratio
    exceeds 1, the forecaster is *under*-dispersed at that ``z`` and we
    inflate σ by exactly that ratio. Returns 1.0 (no-op) when:
    * ``model`` is ``None`` (no fit available),
    * ``|z_pred| < ISOTONIC_Z_FLOOR`` (core of the distribution — no signal),
    * the ratio is non-finite or below 1.

    The cap lives in this module because callers (``tail_calibration``)
    apply their own outer cap on the *combined* factor; keeping a per-leg
    cap protects against a single bad fit blowing through.
    """
    if model is None:
        return 1.0
    z = abs(float(z_pred))
    if z < ISOTONIC_Z_FLOOR:
        return 1.0
    z_obs_hat = float(model.estimator.predict(np.asarray([z]))[0])
    if not np.isfinite(z_obs_hat) or z_obs_hat <= 0:
        return 1.0
    k = z_obs_hat / z
    if not np.isfinite(k) or k < 1.0:
        return 1.0
    return float(min(k, cap))


def model_to_bytes(model: IsotonicTailModel) -> bytes:
    """Serialise a model to a bytes blob ready for ``s3:PutObject``."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getvalue()


def model_from_bytes(blob: bytes) -> IsotonicTailModel | None:
    """Deserialise; returns ``None`` (with a warning) on any failure.

    Joblib pickles are version-sensitive. A failed load must NEVER
    bring down trading — fall back to ``None`` and let the classical
    scalar take over.
    """
    try:
        obj: Any = joblib.load(io.BytesIO(blob))
    except Exception as exc:
        logger.warning("isotonic_tail: failed to deserialise model ({})", exc)
        return None
    if not isinstance(obj, IsotonicTailModel):
        logger.warning(
            "isotonic_tail: unexpected model type {}; ignoring", type(obj)
        )
        return None
    return obj


def s3_key(station: str, target: str) -> str:
    """Canonical S3 key for the latest fitted model.

    Lives under ``coefs/isotonic_tail/`` (parallel to ``coefs/`` for
    EMOS so an oncall scanning the bucket sees both at one prefix).
    """
    return f"coefs/isotonic_tail/{station.upper()}/{target.lower()}/latest.pkl"
