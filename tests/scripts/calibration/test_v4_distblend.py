"""Tests for ``scripts/calibration/v4_distblend.py`` (v4 §3 Day 9-10 re-spec)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from kalshibot4.shared.calibration.v2.distributions import (
    fit_skewnorm_residuals,
    mixture_crps_monte_carlo,
    sample_skewnorm_conditional,
    sample_student_t_conditional,
)


def _load_v4_distblend():
    repo_root = Path(__file__).resolve().parents[3]
    path = repo_root / "scripts" / "calibration" / "v4_distblend.py"
    spec = importlib.util.spec_from_file_location("v4_distblend", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_distblend"] = mod
    spec.loader.exec_module(mod)
    return mod


v4_distblend = _load_v4_distblend()


# ---------------------------------------------------------------------------
# Mixture CRPS reduces to single-component CRPS at the extremes (w=0, w=1).
# ---------------------------------------------------------------------------


def test_mixture_crps_reduces_to_d1_at_w_equal_1():
    rng = np.random.default_rng(0)
    n_obs = 9
    n_mc = 2000
    obs = np.array([10.0] * n_obs)
    samples_d1 = rng.normal(loc=10.0, scale=1.0, size=(n_mc, n_obs))
    samples_d1_b = rng.normal(loc=10.0, scale=1.0, size=(n_mc, n_obs))
    samples_d2 = rng.normal(loc=20.0, scale=5.0, size=(n_mc, n_obs))
    samples_d2_b = rng.normal(loc=20.0, scale=5.0, size=(n_mc, n_obs))

    crps_w1 = mixture_crps_monte_carlo(
        samples_d1, samples_d2, 1.0, obs, np.random.default_rng(1),
        samples_d1_b=samples_d1_b, samples_d2_b=samples_d2_b,
    )
    # True CRPS of D1 alone via the empirical-CDF identity:
    e_xy = np.mean(np.abs(samples_d1 - obs[None, :]), axis=0)
    e_xx = np.mean(np.abs(samples_d1 - samples_d1_b), axis=0)
    crps_d1 = float(np.mean(e_xy - 0.5 * e_xx))

    # Within MC noise tolerance.
    assert abs(crps_w1 - crps_d1) < 0.05 * max(abs(crps_d1), 1e-3)


def test_mixture_crps_reduces_to_d2_at_w_equal_0():
    rng = np.random.default_rng(0)
    n_obs = 9
    n_mc = 2000
    obs = np.array([10.0] * n_obs)
    samples_d1 = rng.normal(loc=100.0, scale=50.0, size=(n_mc, n_obs))  # garbage
    samples_d1_b = rng.normal(loc=100.0, scale=50.0, size=(n_mc, n_obs))
    samples_d2 = rng.normal(loc=10.0, scale=1.0, size=(n_mc, n_obs))
    samples_d2_b = rng.normal(loc=10.0, scale=1.0, size=(n_mc, n_obs))

    crps_w0 = mixture_crps_monte_carlo(
        samples_d1, samples_d2, 0.0, obs, np.random.default_rng(1),
        samples_d1_b=samples_d1_b, samples_d2_b=samples_d2_b,
    )
    e_xy = np.mean(np.abs(samples_d2 - obs[None, :]), axis=0)
    e_xx = np.mean(np.abs(samples_d2 - samples_d2_b), axis=0)
    crps_d2 = float(np.mean(e_xy - 0.5 * e_xx))

    assert abs(crps_w0 - crps_d2) < 0.05 * max(abs(crps_d2), 1e-3)


# ---------------------------------------------------------------------------
# Optimizer recovers w≈1 when D1 perfectly forecasts and D2 is noise.
# ---------------------------------------------------------------------------


def test_optimizer_recovers_w_close_to_1_when_d1_is_perfect():
    """Set up a situation where D1 nails the obs and D2 is wide-noise garbage.

    The 1-D minimizer in cmd_solve / _solve_pair should pick weight_t ≥ 0.85.
    """
    from scipy.optimize import minimize_scalar

    rng_master = np.random.default_rng(0)
    n_obs = 9
    n_mc = 3000
    obs = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 12.0, 8.0, 18.0, 22.0])

    # D1: tight Gaussian centred exactly on each obs.
    sigma1 = np.full(n_obs, 0.3)
    samples_d1 = rng_master.normal(
        loc=obs[None, :], scale=sigma1[None, :], size=(n_mc, n_obs),
    )
    # D2: uninformative wide Gaussian centred far away.
    samples_d2 = rng_master.normal(
        loc=100.0, scale=20.0, size=(n_mc, n_obs),
    )

    def objective(w: float) -> float:
        return mixture_crps_monte_carlo(
            samples_d1, samples_d2, w, obs, np.random.default_rng(45),
        )

    result = minimize_scalar(objective, bounds=(0.0, 1.0), method="bounded",
                             options={"xatol": 1e-4})
    assert result.success
    assert result.x >= 0.85, f"expected w ≈ 1.0, got {result.x}"


# ---------------------------------------------------------------------------
# Skew-normal fit: degenerate-symmetric data → alpha ≈ 0.
# ---------------------------------------------------------------------------


def test_fit_skewnorm_residuals_symmetric_data():
    rng = np.random.default_rng(1)
    n = 200
    mu_ens = rng.uniform(50.0, 80.0, size=n)
    obs = mu_ens + rng.normal(loc=0.0, scale=2.0, size=n)  # symmetric residuals
    a, b, alpha, scale = fit_skewnorm_residuals(mu_ens, obs)
    # Linear baseline should pick out roughly identity slope.
    assert 0.7 < b < 1.3, f"slope b={b}"
    # Symmetric residuals → alpha close to 0 (within fitter noise).
    assert abs(alpha) < 5.0, f"alpha={alpha}"
    assert 1.5 < scale < 3.0, f"scale={scale}"


# ---------------------------------------------------------------------------
# JSON schema validation on a synthetic _solve_pair output.
# ---------------------------------------------------------------------------


_REQUIRED_RECORD_KEYS = (
    "station", "target", "n_train", "n_holdout", "n_mc",
    "weight_t", "weight_skewnorm",
    "crps_t_only", "crps_skew_only", "crps_blended",
    "improvement_blend_vs_t_pct", "improvement_blend_vs_skew_pct",
    "skewnorm_a", "skewnorm_b", "skewnorm_alpha", "skewnorm_scale",
    "converged", "nit", "optimizer", "error", "wall_time_seconds",
)


def test_solve_pair_emits_required_schema():
    rng = np.random.default_rng(0)
    n_train, n_hold = 21, 9
    train_means = rng.uniform(50.0, 80.0, n_train)
    train_stds = rng.uniform(1.0, 3.0, n_train)
    train_doy = np.linspace(100, 121, n_train)
    train_obs = train_means + rng.normal(0.0, 1.5, n_train)
    train = (train_means, train_stds, train_doy, train_obs)

    hold_means = rng.uniform(50.0, 80.0, n_hold)
    hold_stds = rng.uniform(1.0, 3.0, n_hold)
    hold_doy = np.linspace(122, 130, n_hold)
    hold_obs = hold_means + rng.normal(0.0, 1.5, n_hold)
    hold = (hold_means, hold_stds, hold_doy, hold_obs)

    rec = v4_distblend._solve_pair(
        "KTEST", "max", train, hold, n_mc=500,
    )

    for key in _REQUIRED_RECORD_KEYS:
        assert key in rec, f"missing key: {key}"
    if rec["converged"]:
        assert 0.0 <= rec["weight_t"] <= 1.0
        assert abs(rec["weight_t"] + rec["weight_skewnorm"] - 1.0) < 1e-6
        assert rec["crps_t_only"] >= 0
        assert rec["crps_skew_only"] >= 0
        assert rec["crps_blended"] >= 0


# ---------------------------------------------------------------------------
# Sample-conditional helpers shape contracts.
# ---------------------------------------------------------------------------


def test_sample_helpers_return_correct_shape():
    rng = np.random.default_rng(0)
    n_obs = 9
    n_mc = 100
    mu = np.linspace(50.0, 80.0, n_obs)
    sigma = np.full(n_obs, 1.5)
    samples_t = sample_student_t_conditional(mu, sigma, 8.0, n_mc, rng)
    assert samples_t.shape == (n_mc, n_obs)

    samples_sn = sample_skewnorm_conditional(0.0, 1.0, 2.0, 1.5, mu, n_mc, rng)
    assert samples_sn.shape == (n_mc, n_obs)
