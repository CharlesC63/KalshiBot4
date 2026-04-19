"""Baseline models for backtest comparison.

Each baseline is implemented as a stateless function or class that:
1. Accepts training data (ensemble_mean, ensemble_std, doy, obs) and fits
   parameters.
2. Returns (mu_cal, sigma_cal) arrays for the test set.

Baselines
---------
raw_ensemble            : μ = ensemble_mean, σ = ensemble_std (no calibration)
climatology             : μ = train_obs_mean, σ = train_obs_std
nbm_passthrough         : NBM forecast treated as calibrated (placeholder)
kb3_emos                : Re-implemented KB3-style classical EMOS (4-param NGR)
kb4_v1_emos             : KB4 v1 EMOS via kalshibot4 (read-only reference import)

Isolation note: KB3-style EMOS is **re-implemented** here rather than imported
from any existing calibration module.  This keeps the backtest harness
self-contained and prevents accidental mutation of production code.

References
----------
Gneiting et al. (2005) Monthly Weather Review 133, 1098–1118.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

EPSILON = 0.01


# ---------------------------------------------------------------------------
# Raw ensemble (no calibration)
# ---------------------------------------------------------------------------


def raw_ensemble(
    ensemble_mean_test: np.ndarray,
    ensemble_std_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pass ensemble moments through unchanged."""
    return (
        np.asarray(ensemble_mean_test, dtype=np.float64),
        np.maximum(np.asarray(ensemble_std_test, dtype=np.float64), EPSILON),
    )


# ---------------------------------------------------------------------------
# Climatology baseline
# ---------------------------------------------------------------------------


def climatology(
    obs_train: np.ndarray,
    n_test: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Constant forecast: training observation mean ± std."""
    mu = float(np.mean(obs_train))
    sigma = max(float(np.std(obs_train)), float(np.sqrt(EPSILON)))
    return (
        np.full(n_test, mu),
        np.full(n_test, sigma),
    )


# ---------------------------------------------------------------------------
# NBM passthrough (placeholder — NBM not available in backtest archive)
# ---------------------------------------------------------------------------


def nbm_passthrough(
    ensemble_mean_test: np.ndarray,
    ensemble_std_test: np.ndarray,
    nbm_bias_correction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """NBM treated as a calibrated forecast with optional bias correction.

    In the backtest context, NBM is not directly available so we apply the
    ensemble mean with a constant bias correction as a rough proxy.

    Args:
        ensemble_mean_test: Ensemble mean as NBM proxy, shape (N,).
        ensemble_std_test: Ensemble std as spread proxy, shape (N,).
        nbm_bias_correction: Additive bias correction in °F (default 0).

    Returns:
        (mu, sigma) arrays.
    """
    mu = np.asarray(ensemble_mean_test, dtype=np.float64) + nbm_bias_correction
    sigma = np.maximum(np.asarray(ensemble_std_test, dtype=np.float64), EPSILON)
    return mu, sigma


# ---------------------------------------------------------------------------
# KB3-style EMOS (re-implemented, not imported from production)
# ---------------------------------------------------------------------------


def _crps_gaussian_batch(
    mus: np.ndarray, sigmas: np.ndarray, obs: np.ndarray
) -> np.ndarray:
    """Closed-form CRPS (local copy for isolation)."""
    sigmas = np.maximum(sigmas, EPSILON)
    z = (obs - mus) / sigmas
    return sigmas * (
        z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)
    )


def kb3_emos_fit(
    ensemble_mean_train: np.ndarray,
    ensemble_std_train: np.ndarray,
    obs_train: np.ndarray,
) -> dict[str, float]:
    """Fit KB3-style classical 4-parameter EMOS.

    μ_cal = a + b * μ_ens
    σ²_cal = max(ε, c + d * σ²_ens)

    Uses L-BFGS-B minimising mean CRPS.

    Args:
        ensemble_mean_train: Shape (N,).
        ensemble_std_train: Shape (N,).
        obs_train: Shape (N,).

    Returns:
        Dict {"a": ..., "b": ..., "c": ..., "d": ...}.
    """
    mu_train = np.asarray(ensemble_mean_train, dtype=np.float64)
    std_train = np.asarray(ensemble_std_train, dtype=np.float64)
    obs = np.asarray(obs_train, dtype=np.float64)
    var_train = std_train ** 2

    def objective(params: np.ndarray) -> float:
        a, b, c, d = params
        mus = a + b * mu_train
        sigmas = np.sqrt(np.maximum(EPSILON, c + d * var_train))
        return float(np.mean(_crps_gaussian_batch(mus, sigmas, obs)))

    bounds = [(-20.0, 20.0), (0.5, 1.5), (EPSILON, 100.0), (0.1, 10.0)]
    x0 = np.array([0.0, 1.0, 1.0, 1.0])
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
    a, b, c, d = result.x
    return {"a": float(a), "b": float(b), "c": float(c), "d": float(d)}


def kb3_emos_predict(
    ensemble_mean_test: np.ndarray,
    ensemble_std_test: np.ndarray,
    params: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply KB3-style EMOS parameters to test data.

    Args:
        ensemble_mean_test: Shape (N,).
        ensemble_std_test: Shape (N,).
        params: Dict from :func:`kb3_emos_fit`.

    Returns:
        (mu_cal, sigma_cal) arrays.
    """
    mu = np.asarray(ensemble_mean_test, dtype=np.float64)
    var = np.asarray(ensemble_std_test, dtype=np.float64) ** 2
    a, b, c, d = params["a"], params["b"], params["c"], params["d"]
    mus = a + b * mu
    sigmas = np.sqrt(np.maximum(EPSILON, c + d * var))
    return mus, sigmas


# ---------------------------------------------------------------------------
# KB4 v1 EMOS (imported from production — read-only reference)
# ---------------------------------------------------------------------------


def kb4_v1_emos_predict(
    ensemble_mean_test: np.ndarray,
    ensemble_std_test: np.ndarray,
    a: float = 0.0,
    b: float = 1.0,
    c: float = 1.0,
    d: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """KB4 v1 EMOS predict using the production ``predict`` function.

    This calls the production ``kalshibot4.shared.calibration.emos.predict``
    for each test sample as a **read-only** reference.  Do not modify the
    imported module.

    Args:
        ensemble_mean_test: Shape (N,).
        ensemble_std_test: Shape (N,).
        a, b, c, d: EMOS parameters (defaults = identity transform).

    Returns:
        (mu_cal, sigma_cal) arrays.
    """
    from kalshibot4.shared.calibration.emos import predict
    from kalshibot4.shared.models import EMOSParams

    params = EMOSParams(a=a, b=b, c=c, d=d)
    mus = []
    sigmas = []
    for mu_e, sig_e in zip(
        np.asarray(ensemble_mean_test, dtype=np.float64),
        np.asarray(ensemble_std_test, dtype=np.float64), strict=False,
    ):
        fc = predict(float(mu_e), float(sig_e), params)
        mus.append(fc.mu_cal)
        sigmas.append(fc.sigma_cal)
    return np.array(mus), np.array(sigmas)


# ---------------------------------------------------------------------------
# Kalshi-derived climatology (Task D)
# ---------------------------------------------------------------------------


def climatology_from_kalshi(
    markets_parquet_dir,
    station: str,
    target: str = "high",
):
    """Per-strike base rates from the Kalshi historical-markets archive.

    Reads the partitioned parquet dataset produced by
    ``scripts/backtest/backfill_kalshi_historical.py`` and returns, for the
    requested ``station``/``target`` pair, the fraction of markets at each
    strike that resolved Yes. Useful as a cheap "what did the house expect"
    climatology baseline when comparing to calibrated ensemble forecasts.

    Parameters
    ----------
    markets_parquet_dir:
        Root of the partitioned dataset (e.g. ``data/backtest/kalshi_markets``).
    station:
        ICAO code (case-insensitive).
    target:
        ``"high"`` | ``"low"`` | ``"avg"`` — filters the ``target`` column.

    Returns
    -------
    pandas.DataFrame
        Columns ``strike`` (float, °F), ``strike_type`` (str), ``n`` (int,
        number of markets observed), ``yes_rate`` (float, fraction of YES
        resolutions). Empty DataFrame with those columns if no rows match.

    Notes
    -----
    This function is intentionally additive — it does not modify any of the
    existing baselines (``climatology``, ``kb3_emos``, etc.) and pulls only
    from the backtest-local parquet dataset.
    """
    # Local imports keep the top-level ``baselines`` module light and avoid
    # pulling ``pandas`` into hot statistical paths that only need numpy.
    from pathlib import Path as _Path

    import pandas as pd

    root = _Path(markets_parquet_dir)
    station_dir = root / f"station={station.upper()}"
    empty = pd.DataFrame(columns=["strike", "strike_type", "n", "yes_rate"])
    if not station_dir.exists():
        return empty

    frames: list[pd.DataFrame] = []
    for parquet in station_dir.rglob("*.parquet"):
        try:
            frames.append(pd.read_parquet(parquet))
        except Exception:  # pragma: no cover - defensive
            continue
    if not frames:
        return empty

    df = pd.concat(frames, ignore_index=True)
    df = df[df["target"].astype(str).str.lower() == target.lower()]
    df = df[df["resolution"].isin(["yes", "no"])]
    if df.empty:
        return empty

    df["_yes"] = (df["resolution"] == "yes").astype(int)
    grouped = (
        df.groupby(["strike", "strike_type"], dropna=False)
        .agg(n=("_yes", "size"), yes_rate=("_yes", "mean"))
        .reset_index()
        .sort_values(["strike_type", "strike"])
        .reset_index(drop=True)
    )
    return grouped
