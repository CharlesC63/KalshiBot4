"""Snapshot regression tests for EMOS stage-fallback paths.

These tests exercise the Stage 2 → Stage 1 and Stage 3 → pooled fallback
paths with fixed seeds and assert predictions against frozen numerical
snapshots captured from the ``main`` (pre-fix) branch.

Purpose: lock the numerical behavior of the fallback branches so that
the provenance-breadcrumb fix (issue #5) is proven to be a pure
side-effect addition — no change to fitted coefficients or predictions.

Any change to these snapshots should be treated as a calibration-behavior
regression and investigated before the snapshots are refreshed.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalshibot4.shared.calibration.v2.microclimate import (
    fit_microclimate,
    predict_microclimate,
)
from kalshibot4.shared.calibration.v2.regimes import fit_per_regime

# ---------------------------------------------------------------------------
# Helpers — deterministic fixtures
# ---------------------------------------------------------------------------


def _make_fallback_training_set(n: int = 300) -> tuple[np.ndarray, ...]:
    """Deterministic training frame used for Stage-2 → Stage-1 fallback."""
    rng = np.random.default_rng(12345)
    mu_ens = rng.normal(75.0, 5.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n]
    obs = mu_ens + rng.normal(0.0, 3.0, n)
    return mu_ens, sig_ens, doy, obs


def _make_regime_training_set(
    n_per_regime: int = 200,
) -> tuple[np.ndarray, ...]:
    """Deterministic regime-labeled training set with one under-sampled regime.

    Labels:
        "A": ``n_per_regime`` samples (above MIN → full fit)
        "B": ``n_per_regime`` samples (above MIN → full fit)
        "C": 10 samples (< _MIN_REGIME_SAMPLES → pooled fallback)
    """
    rng = np.random.default_rng(54321)
    n_c = 10
    n = 2 * n_per_regime + n_c
    mu_ens = rng.normal(75.0, 5.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.5, n)) + 0.5
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n]
    labels = np.array(
        ["A"] * n_per_regime + ["B"] * n_per_regime + ["C"] * n_c,
    )
    obs = np.where(
        labels == "A",
        mu_ens + 4.0 + rng.normal(0.0, 1.0, n),
        np.where(
            labels == "B",
            mu_ens - 4.0 + rng.normal(0.0, 1.0, n),
            mu_ens + rng.normal(0.0, 1.0, n),
        ),
    )
    return mu_ens, sig_ens, doy, obs, labels


# ---------------------------------------------------------------------------
# Stage 2 → Stage 1 fallback (no microclimate feature_data)
# ---------------------------------------------------------------------------


class TestMicroclimateFallbackSnapshot:
    """Pin Stage-2 → Stage-1 fallback coefficients and predictions."""

    def test_non_overlap_station_no_feature_data(self):
        """KATL with feature_data=None must produce the pinned coefficients."""
        mu_ens, sig_ens, doy, obs = _make_fallback_training_set()
        params = fit_microclimate(
            mu_ens,
            sig_ens,
            doy,
            obs,
            station="KATL",
            feature_data=None,
        )

        # Pinned prediction at a canonical probe point.
        mu_hat, sigma_hat = predict_microclimate(
            ensemble_mean=75.0,
            ensemble_std=3.0,
            doy=180,
            params=params,
        )
        assert mu_hat == pytest.approx(_SNAP["katl_fallback_mu"], rel=1e-9, abs=1e-9)
        assert sigma_hat == pytest.approx(
            _SNAP["katl_fallback_sigma"], rel=1e-9, abs=1e-9
        )
        assert params.training_n == 300

    def test_overlap_station_without_feature_data(self):
        """KDEN called without feature_data must fall back to seasonal-only."""
        mu_ens, sig_ens, doy, obs = _make_fallback_training_set()
        params = fit_microclimate(
            mu_ens,
            sig_ens,
            doy,
            obs,
            station="kden",
            feature_data=None,
        )
        mu_hat, sigma_hat = predict_microclimate(
            ensemble_mean=75.0,
            ensemble_std=3.0,
            doy=180,
            params=params,
        )
        assert mu_hat == pytest.approx(_SNAP["kden_fallback_mu"], rel=1e-9, abs=1e-9)
        assert sigma_hat == pytest.approx(
            _SNAP["kden_fallback_sigma"], rel=1e-9, abs=1e-9
        )


# ---------------------------------------------------------------------------
# Stage 3 → pooled fallback (under-sampled regime)
# ---------------------------------------------------------------------------


class TestRegimeFallbackSnapshot:
    """Pin Stage-3 → pooled fallback behavior for an under-sampled regime."""

    def test_undersampled_regime_uses_pooled(self):
        mu_ens, sig_ens, doy, obs, labels = _make_regime_training_set()
        result = fit_per_regime(
            mu_ens,
            sig_ens,
            doy,
            obs,
            labels,
            station="KDEN",
            target="max",
        )
        # "C" has only 10 samples → below _MIN_REGIME_SAMPLES (50) → pooled.
        assert "C" in result
        assert "_pooled" in result
        c_params = result["C"]
        pooled = result["_pooled"]

        # The pooled fallback is aliased as C (object identity preserved).
        assert c_params is pooled

        # Coefficients for "C" equal the pooled fit's coefficients.
        for k in pooled.coefficients:
            assert c_params.coefficients[k] == pytest.approx(
                pooled.coefficients[k], rel=1e-12, abs=1e-12
            )

        # Numerical snapshot of the pooled intercept.
        assert pooled.coefficients["intercept"] == pytest.approx(
            _SNAP["pooled_intercept"], rel=1e-9, abs=1e-9
        )
        assert pooled.coefficients["mu_slope"] == pytest.approx(
            _SNAP["pooled_mu_slope"], rel=1e-9, abs=1e-9
        )

    def test_well_sampled_regimes_are_independent_fits(self):
        """Regimes A and B (200 samples each) must fit independently."""
        mu_ens, sig_ens, doy, obs, labels = _make_regime_training_set()
        result = fit_per_regime(
            mu_ens,
            sig_ens,
            doy,
            obs,
            labels,
            station="KDEN",
        )
        a_int = result["A"].coefficients["intercept"]
        b_int = result["B"].coefficients["intercept"]
        assert a_int == pytest.approx(_SNAP["regime_a_intercept"], rel=1e-9, abs=1e-9)
        assert b_int == pytest.approx(_SNAP["regime_b_intercept"], rel=1e-9, abs=1e-9)


# ---------------------------------------------------------------------------
# Snapshot values (captured from main d2303b9, pre-fix)
# ---------------------------------------------------------------------------


_SNAP: dict[str, float] = {
    # predict_microclimate(75.0, 3.0, 180, params) where params = fallback fit.
    # Captured from main @ d2303b9 before the provenance-breadcrumb fix.
    "katl_fallback_mu": 75.38670187230983,
    "katl_fallback_sigma": 2.6349671083011468,
    "kden_fallback_mu": 75.38670187230983,
    "kden_fallback_sigma": 2.6349671083011468,
    # fit_per_regime pooled coefficients (station=KDEN, target=max).
    "pooled_intercept": -3.7303910192897565,
    "pooled_mu_slope": 1.0490773864185987,
    # well-sampled regime coefficients (same training set).
    "regime_a_intercept": 2.789188817101144,
    "regime_b_intercept": -3.3744764901087634,
}
