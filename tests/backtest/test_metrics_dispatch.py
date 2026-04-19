"""Integration test for the per-row CRPS family dispatcher in compute_all_metrics.

Covers two contracts from PR #15's follow-up wiring:

1. Bit-identical Gaussian path: when ``distribution_families`` is ``None`` or
   every row is ``"gaussian"``, ``compute_all_metrics`` must return the exact
   same CRPS as the closed-form :func:`crps_gaussian_batch`.
2. Mixed-family dispatch: Gaussian rows in a mixed batch match the closed-form
   Gaussian CRPS; non-Gaussian rows (skewed_logistic) differ from it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.backtest.metrics import compute_all_metrics, crps_gaussian_batch


def _toy_df(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    mus = rng.normal(70.0, 3.0, size=n)
    sigmas = rng.uniform(2.0, 5.0, size=n)
    obs = mus + rng.normal(0.0, 2.0, size=n)
    families = np.array(
        ["gaussian"] * (n // 2) + ["skewed_logistic"] * (n - n // 2)
    )
    return pd.DataFrame({
        "mu_cal": mus,
        "sigma_cal": sigmas,
        "obs": obs,
        "distribution_family": families,
    })


def test_compute_all_metrics_no_families_is_bit_identical_gaussian() -> None:
    """Omitting ``distribution_families`` yields the exact Gaussian CRPS mean."""
    df = _toy_df()
    mus, sigmas, obs = df["mu_cal"].values, df["sigma_cal"].values, df["obs"].values

    baseline = crps_gaussian_batch(mus, sigmas, obs)
    result = compute_all_metrics(mus, sigmas, obs)

    # Bit-identical to the pre-dispatch path.
    np.testing.assert_array_equal(
        np.array([float(np.mean(baseline))]),
        np.array([result["crps"]]),
    )


def test_compute_all_metrics_all_gaussian_families_is_bit_identical() -> None:
    """All-Gaussian family array must match the closed-form path exactly."""
    df = _toy_df()
    mus, sigmas, obs = df["mu_cal"].values, df["sigma_cal"].values, df["obs"].values
    gaussian = np.array(["gaussian"] * len(obs))

    baseline = crps_gaussian_batch(mus, sigmas, obs)
    result = compute_all_metrics(mus, sigmas, obs, distribution_families=gaussian)

    np.testing.assert_array_equal(
        np.array([float(np.mean(baseline))]),
        np.array([result["crps"]]),
    )


def test_compute_all_metrics_mixed_families_dispatch() -> None:
    """Mixed families: non-Gaussian rows differ from closed-form Gaussian CRPS."""
    df = _toy_df()
    mus = df["mu_cal"].values
    sigmas = df["sigma_cal"].values
    obs = df["obs"].values
    families = df["distribution_family"].values

    gaussian_only_mean = float(np.mean(crps_gaussian_batch(mus, sigmas, obs)))
    dispatched = compute_all_metrics(mus, sigmas, obs, distribution_families=families)

    # The mean must differ because ~half the rows go through the skewed-logistic
    # Monte Carlo path with shape alpha=1.0 (symmetric, but MC, not closed-form).
    assert dispatched["crps"] != gaussian_only_mean

    # Gaussian-subset must still be bit-identical when isolated.
    g_mask = families == "gaussian"
    g_only = compute_all_metrics(mus[g_mask], sigmas[g_mask], obs[g_mask])
    g_only_with_family = compute_all_metrics(
        mus[g_mask], sigmas[g_mask], obs[g_mask],
        distribution_families=families[g_mask],
    )
    np.testing.assert_array_equal(
        np.array([g_only["crps"]]), np.array([g_only_with_family["crps"]])
    )
