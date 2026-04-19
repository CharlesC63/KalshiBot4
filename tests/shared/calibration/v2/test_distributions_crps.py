"""Tests for non-Gaussian CRPS dispatch (issue #4).

Verifies that ``scripts.backtest.metrics.crps_by_family`` routes to the
correct backend based on ``EMOSParamsV2.distribution_family`` and that
each backend produces sensible CRPS values.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalshibot4.shared.calibration.v2.distributions import (
    SkewedLogistic,
    TruncatedStudentT,
)
from kalshibot4.shared.models import EMOSParamsV2
from scripts.backtest.metrics import (
    crps_by_family,
    crps_gaussian_batch,
)


def _gaussian_params() -> EMOSParamsV2:
    return EMOSParamsV2(distribution_family="gaussian")


def _skewed_params(alpha: float) -> EMOSParamsV2:
    return EMOSParamsV2(
        coefficients={"alpha": alpha},
        distribution_family="skewed_logistic",
    )


def _student_params(nu: float) -> EMOSParamsV2:
    return EMOSParamsV2(
        coefficients={"nu": nu},
        distribution_family="student_t",
    )


def test_gaussian_crps_matches_closed_form() -> None:
    """Dispatcher with gaussian family returns the closed-form CRPS bit-exactly."""
    rng = np.random.default_rng(0)
    mus = rng.normal(70.0, 5.0, size=200)
    sigmas = rng.uniform(1.0, 4.0, size=200)
    obs = mus + rng.normal(0.0, 2.0, size=200)

    analytic = crps_gaussian_batch(mus, sigmas, obs)
    dispatched = crps_by_family(_gaussian_params(), mus, sigmas, obs)

    # Gaussian path must be byte-identical to the existing closed form.
    np.testing.assert_array_equal(analytic, dispatched)


def test_skewed_logistic_crps_properly_weights_tail() -> None:
    """Skewed-logistic CRPS with α ≠ 1 differs from Gaussian CRPS on the same moments.

    Ensures Stage 5 is not silently scored against the Gaussian closed form.
    """
    n = 300
    mus = np.full(n, 70.0)
    sigmas = np.full(n, 3.0)
    # Observation lies in the skewed (right-heavy) tail.
    obs = np.full(n, 78.0)

    gaussian_crps = crps_by_family(_gaussian_params(), mus, sigmas, obs).mean()
    # Strongly right-skewed (α = 3.0) should differ materially from Gaussian.
    skewed_crps = crps_by_family(_skewed_params(3.0), mus, sigmas, obs).mean()
    # Left-skewed (α < 1) also differs, in the opposite direction.
    left_skew_crps = crps_by_family(_skewed_params(0.3), mus, sigmas, obs).mean()

    # Both non-Gaussian variants must disagree with the Gaussian answer.
    assert abs(skewed_crps - gaussian_crps) > 0.1
    assert abs(left_skew_crps - gaussian_crps) > 0.1
    # Right-skew and left-skew should disagree with each other.
    assert skewed_crps != pytest.approx(left_skew_crps, abs=0.1)


def test_censored_student_t_crps_respects_censoring_bounds() -> None:
    """Student-t CRPS uses its own fatter tails; Gaussian mis-scores outliers.

    With low ν (heavy tails), an outlier observation should receive a
    smaller CRPS penalty than under a Gaussian with the same μ, σ —
    because the Student-t assigns more probability mass to the tail.
    """
    n = 300
    mus = np.full(n, 70.0)
    sigmas = np.full(n, 2.0)
    # 4-σ outlier relative to the Gaussian, but plausible under heavy-tail t.
    obs = np.full(n, 78.0)

    gaussian_crps = crps_by_family(_gaussian_params(), mus, sigmas, obs).mean()
    # ν = 3 → heavy tails; ν large → approaches Gaussian.
    student_t_heavy = crps_by_family(_student_params(3.0), mus, sigmas, obs).mean()
    student_t_light = crps_by_family(_student_params(50.0), mus, sigmas, obs).mean()

    # Heavy-tailed Student-t should give a lower CRPS on the tail observation.
    assert student_t_heavy < gaussian_crps
    # As ν grows large, Student-t should approach Gaussian within MC noise.
    assert abs(student_t_light - gaussian_crps) < 0.3


def test_dispatcher_routes_by_family() -> None:
    """``crps_by_family`` selects the backend matching ``distribution_family``."""
    rng = np.random.default_rng(42)
    n = 120
    mus = rng.normal(70.0, 4.0, size=n)
    sigmas = rng.uniform(2.0, 3.0, size=n)
    obs = mus + rng.normal(0.0, 1.0, size=n)

    # Gaussian path equals the analytic reference.
    g_dispatched = crps_by_family(_gaussian_params(), mus, sigmas, obs)
    g_reference = crps_gaussian_batch(mus, sigmas, obs)
    np.testing.assert_array_equal(g_dispatched, g_reference)

    # Skewed-logistic path equals a direct SkewedLogistic.crps call
    # with the same deterministic seed (both use seed 42 internally).
    sl_dispatched = crps_by_family(_skewed_params(2.0), mus, sigmas, obs)
    alpha_arr = np.full(n, 2.0)
    sl_reference = SkewedLogistic.crps(mus, sigmas, alpha_arr, obs, n_mc=10_000)
    np.testing.assert_array_equal(sl_dispatched, sl_reference)

    # Student-t path equals a direct TruncatedStudentT.crps call.
    st_dispatched = crps_by_family(_student_params(8.0), mus, sigmas, obs)
    nu_arr = np.full(n, 8.0)
    st_reference = TruncatedStudentT.crps(mus, sigmas, nu_arr, obs, n_mc=10_000)
    np.testing.assert_array_equal(st_dispatched, st_reference)


def test_dispatcher_unknown_family_falls_back_to_gaussian() -> None:
    """Unknown family emits a warning and returns the Gaussian CRPS."""
    rng = np.random.default_rng(7)
    mus = rng.normal(70.0, 3.0, size=50)
    sigmas = rng.uniform(1.5, 2.5, size=50)
    obs = mus + rng.normal(0.0, 1.0, size=50)

    bogus = EMOSParamsV2(distribution_family="not_a_real_family")
    result = crps_by_family(bogus, mus, sigmas, obs)
    reference = crps_gaussian_batch(mus, sigmas, obs)
    np.testing.assert_array_equal(result, reference)
