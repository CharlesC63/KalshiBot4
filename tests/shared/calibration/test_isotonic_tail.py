"""Phase E.5 — unit tests for the isotonic-tail module.

Pure-NumPy/scipy tests; no S3 fixtures. The S3 path
(``_load_isotonic_model`` in ``settlement.tail_calibration``) is exercised
by ``tests/shared/settlement/test_tail_calibration.py``.

The fundamental assertion is simple: the isotonic fit must **dominate**
the classical scalar for known fat-tail inputs and **collapse to a no-op**
for calibrated inputs. Anything in between is policy and is not tested
here.
"""

from __future__ import annotations

import io

import joblib  # type: ignore[import-untyped]
import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as student_t

from kalshibot4.shared.calibration.isotonic_tail import (
    ISOTONIC_K_CAP,
    ISOTONIC_Z_FLOOR,
    MIN_SAMPLES_FOR_FIT,
    IsotonicTailModel,
    apply_isotonic_correction,
    fit_isotonic_tail,
    model_from_bytes,
    model_to_bytes,
    s3_key,
)

FIT_UTC = "2026-05-04T00:00:00+00:00"


def _qq_pairs(z_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirrors the populator: pair sorted |z_obs| with unit-Gaussian quantiles."""
    abs_obs = np.sort(np.abs(z_obs))
    n = abs_obs.size
    pp = (np.arange(1, n + 1) - 0.5) / n
    return norm.ppf(0.5 + pp / 2), abs_obs


# --------------------- fit_isotonic_tail ---------------------


def test_fit_refuses_short_input() -> None:
    rng = np.random.default_rng(0)
    z = rng.standard_normal(MIN_SAMPLES_FOR_FIT - 1)
    x, y = _qq_pairs(z)
    assert fit_isotonic_tail(x, y, fit_utc=FIT_UTC) is None


def test_fit_refuses_shape_mismatch() -> None:
    assert fit_isotonic_tail(np.array([1.0, 2.0]), np.array([1.0]), fit_utc=FIT_UTC) is None


def test_fit_refuses_all_zero() -> None:
    z = np.zeros(MIN_SAMPLES_FOR_FIT + 10)
    assert fit_isotonic_tail(z, z, fit_utc=FIT_UTC) is None


def test_fit_calibrated_input_recovers_identity() -> None:
    rng = np.random.default_rng(0)
    z = rng.standard_normal(2_000)
    x, y = _qq_pairs(z)
    model = fit_isotonic_tail(x, y, fit_utc=FIT_UTC)
    assert model is not None
    # On calibrated input, k_iso at every grid point should be ~1.0.
    for z_grid in (1.0, 1.5, 2.0):
        k = apply_isotonic_correction(model, z_grid)
        assert 0.85 <= k <= 1.15  # noise band; widening would mask regressions


def test_fit_under_dispersion_recovers_scale_in_tail() -> None:
    rng = np.random.default_rng(1)
    z = 1.4 * rng.standard_normal(5_000)
    x, y = _qq_pairs(z)
    model = fit_isotonic_tail(x, y, fit_utc=FIT_UTC)
    assert model is not None
    k = apply_isotonic_correction(model, 2.0)
    # Expected: k ~ 1.4. Allow generous noise band.
    assert 1.25 <= k <= 1.55


def test_fit_fat_tail_dominates_classical_at_high_z() -> None:
    rng = np.random.default_rng(2)
    z = student_t.rvs(5, size=5_000, random_state=rng)
    x, y = _qq_pairs(z)
    model = fit_isotonic_tail(x, y, fit_utc=FIT_UTC)
    assert model is not None
    k_low = apply_isotonic_correction(model, 1.0)
    k_high = apply_isotonic_correction(model, 2.5)
    # Monotone increasing — fat tails => k_high > k_low.
    assert k_high >= k_low
    # And the high-z correction should be visibly above 1.
    assert k_high > 1.05


# --------------------- apply_isotonic_correction ---------------------


def test_apply_returns_one_when_model_is_none() -> None:
    assert apply_isotonic_correction(None, 2.0) == 1.0


def test_apply_returns_one_below_z_floor() -> None:
    rng = np.random.default_rng(3)
    z = 1.4 * rng.standard_normal(1_000)
    x, y = _qq_pairs(z)
    model = fit_isotonic_tail(x, y, fit_utc=FIT_UTC)
    assert model is not None
    assert apply_isotonic_correction(model, ISOTONIC_Z_FLOOR / 2) == 1.0


def test_apply_caps_at_isotonic_k_cap() -> None:
    # Build a synthetic model whose estimator predicts something huge.
    rng = np.random.default_rng(4)
    z = 5.0 * rng.standard_normal(1_000)  # very wide
    x, y = _qq_pairs(z)
    model = fit_isotonic_tail(x, y, fit_utc=FIT_UTC)
    assert model is not None
    k = apply_isotonic_correction(model, 2.5, cap=2.0)
    assert k <= 2.0


def test_apply_handles_negative_z() -> None:
    rng = np.random.default_rng(5)
    z = 1.4 * rng.standard_normal(1_000)
    x, y = _qq_pairs(z)
    model = fit_isotonic_tail(x, y, fit_utc=FIT_UTC)
    assert model is not None
    # |z_pred| is taken inside; sign should not matter.
    assert apply_isotonic_correction(model, -2.0) == apply_isotonic_correction(model, 2.0)


# --------------------- serialise / deserialise ---------------------


def test_model_roundtrip_via_bytes() -> None:
    rng = np.random.default_rng(6)
    z = 1.2 * rng.standard_normal(1_000)
    x, y = _qq_pairs(z)
    model = fit_isotonic_tail(x, y, fit_utc=FIT_UTC)
    assert model is not None
    blob = model_to_bytes(model)
    restored = model_from_bytes(blob)
    assert isinstance(restored, IsotonicTailModel)
    assert restored.training_n == model.training_n
    assert restored.rmse == pytest.approx(model.rmse)
    # And the estimator survives — predictions match.
    for z_grid in (0.7, 1.5, 2.5):
        assert apply_isotonic_correction(model, z_grid) == pytest.approx(
            apply_isotonic_correction(restored, z_grid),
        )


def test_model_from_bytes_handles_garbage() -> None:
    assert model_from_bytes(b"not a real pickle") is None


def test_model_from_bytes_rejects_wrong_type() -> None:
    buf = io.BytesIO()
    joblib.dump({"not": "a model"}, buf)
    assert model_from_bytes(buf.getvalue()) is None


# --------------------- s3_key ---------------------


def test_s3_key_normalises_case() -> None:
    assert s3_key("knyc", "TMAX") == "coefs/isotonic_tail/KNYC/tmax/latest.pkl"


def test_isotonic_k_cap_is_at_least_classical_cap() -> None:
    # If someone tightens the per-leg cap below the classical one we'd
    # silently mask classical inflations; trip the test in CI.
    assert ISOTONIC_K_CAP >= 2.0
