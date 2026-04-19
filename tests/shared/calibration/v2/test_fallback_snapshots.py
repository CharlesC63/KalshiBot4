"""In-process invariance tests for EMOS stage-fallback paths.

These tests prove that the provenance-breadcrumb fix for issue #5 is a
pure side-effect addition: fitted coefficients and predictions are
bit-identical to the pre-fix baseline.

Why in-process rather than frozen snapshots:
    The stage-2/3 fallback paths run LAPACK/optimizer code whose numerical
    output varies at the ~1e-4 to ~1e-3 level across different BLAS
    builds (e.g., a developer laptop vs. the CI runner). Frozen
    cross-machine snapshots cannot distinguish that environmental
    variance from a genuine behavior change.

    Instead, we load the pre-fix module source directly from git
    (``d2303b9``, the merge commit on main before this PR) under an
    alternate module name, then invoke *both* implementations inside the
    same Python process with the same RNG seed and compare their outputs
    with ``rel=1e-12`` tolerance. Any behavior change \u2014 even at the
    last bit \u2014 will fail the test.

Purpose: lock the guarantee that issue #5's fix touches only provenance
metadata (a Prometheus counter + ``params.fallback_from``), never the
fitted coefficients or predictions.
"""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from kalshibot4.shared.calibration.v2.microclimate import (
    fit_microclimate,
    predict_microclimate,
)
from kalshibot4.shared.calibration.v2.regimes import fit_per_regime

# ---------------------------------------------------------------------------
# Baseline: load pre-fix module source from git commit d2303b9.
# ---------------------------------------------------------------------------

# Merge commit on main before PR #50 (issue #5). Pre-fix baseline.
_BASELINE_COMMIT = "d2303b9"


def _load_module_from_git(rel_path: str, module_name: str) -> types.ModuleType:
    """Load a module from a historical git commit under an alternate name.

    The module's imports resolve via the live ``sys.path`` so internal
    dependencies (e.g., ``shared.models``) come from the working tree,
    but the module body itself is the one frozen at ``_BASELINE_COMMIT``.
    """
    repo_root = Path(__file__).resolve().parents[4]
    try:
        src = subprocess.check_output(
            ["git", "show", f"{_BASELINE_COMMIT}:{rel_path}"],
            cwd=repo_root,
            text=True,
        )
    except subprocess.CalledProcessError as exc:  # pragma: no cover - CI diag
        pytest.skip(
            f"Cannot load baseline {rel_path}@{_BASELINE_COMMIT}: {exc}"
        )

    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    exec(compile(src, f"<{module_name}>", "exec"), module.__dict__)
    return module


@pytest.fixture(scope="module")
def baseline_microclimate() -> types.ModuleType:
    """Pre-fix ``microclimate`` module from commit d2303b9."""
    return _load_module_from_git(
        "src/kalshibot4/shared/calibration/v2/microclimate.py",
        "_baseline_microclimate_d2303b9",
    )


@pytest.fixture(scope="module")
def baseline_regimes(baseline_microclimate) -> types.ModuleType:
    """Pre-fix ``regimes`` module from commit d2303b9.

    Depends on ``baseline_microclimate`` so the regimes baseline picks up
    the historical ``fit_microclimate`` via its normal import path after
    we splice the baseline module into ``sys.modules`` under the real
    name.
    """
    # Temporarily shadow the live microclimate module so the baseline
    # regimes module binds to the baseline fit_microclimate.
    real_name = "kalshibot4.shared.calibration.v2.microclimate"
    live = sys.modules[real_name]
    sys.modules[real_name] = baseline_microclimate
    try:
        return _load_module_from_git(
            "src/kalshibot4/shared/calibration/v2/regimes.py",
            "_baseline_regimes_d2303b9",
        )
    finally:
        sys.modules[real_name] = live


# ---------------------------------------------------------------------------
# Helpers \u2014 deterministic fixtures
# ---------------------------------------------------------------------------


def _make_fallback_training_set(n: int = 300) -> tuple[np.ndarray, ...]:
    """Deterministic training frame used for Stage-2 \u2192 Stage-1 fallback."""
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
        "A": ``n_per_regime`` samples (above MIN \u2192 full fit)
        "B": ``n_per_regime`` samples (above MIN \u2192 full fit)
        "C": 10 samples (< _MIN_REGIME_SAMPLES \u2192 pooled fallback)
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


def _assert_coeffs_equal(actual, expected, *, rel: float = 1e-12) -> None:
    """Assert two coefficient dicts are numerically identical."""
    assert set(actual) == set(expected)
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], rel=rel, abs=rel), (
            f"coefficient '{key}' drifted: {actual[key]} vs {expected[key]}"
        )


# ---------------------------------------------------------------------------
# Stage 2 \u2192 Stage 1 fallback (no microclimate feature_data)
# ---------------------------------------------------------------------------


class TestMicroclimateFallbackInvariance:
    """Prove Stage-2 \u2192 Stage-1 fallback coefficients are unchanged by the fix."""

    def test_non_overlap_station_no_feature_data(self, baseline_microclimate):
        """KATL with feature_data=None must match the pre-fix coefficients exactly."""
        mu_ens, sig_ens, doy, obs = _make_fallback_training_set()

        post = fit_microclimate(
            mu_ens, sig_ens, doy, obs, station="KATL", feature_data=None,
        )
        pre = baseline_microclimate.fit_microclimate(
            mu_ens, sig_ens, doy, obs, station="KATL", feature_data=None,
        )

        _assert_coeffs_equal(post.coefficients, pre.coefficients)
        # Prediction invariance at a canonical probe point.
        mu_hat_post, sigma_hat_post = predict_microclimate(
            ensemble_mean=75.0, ensemble_std=3.0, doy=180, params=post,
        )
        mu_hat_pre, sigma_hat_pre = baseline_microclimate.predict_microclimate(
            ensemble_mean=75.0, ensemble_std=3.0, doy=180, params=pre,
        )
        assert mu_hat_post == pytest.approx(mu_hat_pre, rel=1e-12, abs=1e-12)
        assert sigma_hat_post == pytest.approx(sigma_hat_pre, rel=1e-12, abs=1e-12)
        assert post.training_n == pre.training_n == 300

        # The fix adds provenance; the pre-fix object will not have it set.
        assert post.fallback_from == "stage2->stage1"

    def test_overlap_station_without_feature_data(self, baseline_microclimate):
        """KDEN called without feature_data must fall back identically."""
        mu_ens, sig_ens, doy, obs = _make_fallback_training_set()

        post = fit_microclimate(
            mu_ens, sig_ens, doy, obs, station="kden", feature_data=None,
        )
        pre = baseline_microclimate.fit_microclimate(
            mu_ens, sig_ens, doy, obs, station="kden", feature_data=None,
        )

        _assert_coeffs_equal(post.coefficients, pre.coefficients)
        mu_hat_post, sigma_hat_post = predict_microclimate(
            ensemble_mean=75.0, ensemble_std=3.0, doy=180, params=post,
        )
        mu_hat_pre, sigma_hat_pre = baseline_microclimate.predict_microclimate(
            ensemble_mean=75.0, ensemble_std=3.0, doy=180, params=pre,
        )
        assert mu_hat_post == pytest.approx(mu_hat_pre, rel=1e-12, abs=1e-12)
        assert sigma_hat_post == pytest.approx(sigma_hat_pre, rel=1e-12, abs=1e-12)
        assert post.fallback_from == "stage2->stage1"


# ---------------------------------------------------------------------------
# Stage 3 \u2192 pooled fallback (under-sampled regime)
# ---------------------------------------------------------------------------


class TestRegimeFallbackInvariance:
    """Prove Stage-3 \u2192 pooled fallback behavior is unchanged by the fix."""

    def test_undersampled_regime_uses_pooled(self, baseline_regimes):
        mu_ens, sig_ens, doy, obs, labels = _make_regime_training_set()

        post = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN", target="max",
        )
        pre = baseline_regimes.fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN", target="max",
        )

        # "C" has only 10 samples \u2192 below _MIN_REGIME_SAMPLES (50) \u2192 pooled.
        assert "C" in post
        assert "_pooled" in post
        c_post, pooled_post = post["C"], post["_pooled"]
        pooled_pre = pre["_pooled"]

        # The pooled fallback is aliased as C (object identity preserved).
        assert c_post is pooled_post

        # Pooled coefficients must be bit-identical to the pre-fix baseline.
        _assert_coeffs_equal(pooled_post.coefficients, pooled_pre.coefficients)

        # Provenance is surfaced on the returned dataclass post-fix.
        assert c_post.fallback_from == "stage3->pooled"

    def test_well_sampled_regimes_are_independent_fits(self, baseline_regimes):
        """Regimes A and B (200 samples each) fit identically to baseline."""
        mu_ens, sig_ens, doy, obs, labels = _make_regime_training_set()

        post = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN",
        )
        pre = baseline_regimes.fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN",
        )

        _assert_coeffs_equal(post["A"].coefficients, pre["A"].coefficients)
        _assert_coeffs_equal(post["B"].coefficients, pre["B"].coefficients)
