"""Pre-refactor snapshot tests for ``fit_gbm`` min_samples gating.

These tests lock the *numerical baseline* of the min-samples gate prior to
the :class:`GBMConfig` refactor (issue #6).  They assert the exact threshold
(500 samples) at which ``fit_gbm`` flips between the microclimate fallback
and a true GBM fit, using the public default arguments only.  If the refactor
changes default behavior these tests fail loudly.

All tests use a fixed PRNG seed and a synthetic dataset designed to never
trigger the "training_exception" fallback — so the only way a sample in this
file can fall back is via the min-samples gate.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from loguru import logger

from kalshibot4.shared.calibration.v2.gbm import (
    _GBM_FALLBACK_REASON_KEY,
    fit_gbm,
)
from kalshibot4.shared.models import EMOSParamsV2

_HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None


def _make_dataset(n: int, seed: int = 2024):
    rng = np.random.default_rng(seed)
    mu = rng.normal(75, 5, n)
    sig = np.abs(rng.normal(3, 0.5, n)) + 0.5
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n]
    obs = mu + rng.normal(0, 3, n)
    return mu, sig, doy, obs


def _capture_logs():
    """Return (sink_list, handler_id) capturing loguru warnings for fit_gbm."""
    sink: list[str] = []
    handler_id = logger.add(lambda msg: sink.append(str(msg)), level="WARNING")
    return sink, handler_id


class TestDefaultMinSamplesThreshold:
    """Lock the default threshold at exactly 500 samples.

    These tests work regardless of whether LightGBM is installed, because
    they inspect loguru warnings to distinguish the *insufficient-samples*
    fallback path from the *lightgbm-not-importable* path.
    """

    def test_n_equals_499_triggers_insufficient_samples_warning(self, monkeypatch):
        """499 < 500 default threshold → insufficient-samples warning emitted.

        We force LightGBM to appear available so the gate is reachable even
        in environments where lightgbm is not installed.
        """
        import kalshibot4.shared.calibration.v2.gbm as gbm_mod

        monkeypatch.setattr(
            gbm_mod, "_try_import_lightgbm", lambda: object()  # truthy stub
        )
        sink, handler_id = _capture_logs()
        try:
            mu, sig, doy, obs = _make_dataset(499)
            params = fit_gbm(mu, sig, doy, obs, n_estimators=20)
        finally:
            logger.remove(handler_id)

        assert isinstance(params, EMOSParamsV2)
        assert _GBM_FALLBACK_REASON_KEY in params.coefficients
        # Insufficient-samples branch must have fired.
        joined = "\n".join(sink)
        assert "insufficient samples 499 < 500" in joined, (
            f"Expected insufficient-samples warning at n=499; got: {joined}"
        )

    def test_n_equals_500_does_not_trigger_insufficient_samples_warning(
        self, monkeypatch
    ):
        """500 ≥ 500 default threshold → insufficient-samples branch NOT taken."""
        import kalshibot4.shared.calibration.v2.gbm as gbm_mod

        monkeypatch.setattr(
            gbm_mod, "_try_import_lightgbm", lambda: object()
        )
        sink, handler_id = _capture_logs()
        try:
            mu, sig, doy, obs = _make_dataset(500)
            # This will almost certainly blow up later (stub isn't a real lgb),
            # but that's fine — we only assert the samples-gate didn't fire.
            try:
                fit_gbm(mu, sig, doy, obs, n_estimators=20)
            except Exception:
                pass
        finally:
            logger.remove(handler_id)

        joined = "\n".join(sink)
        assert "insufficient samples" not in joined, (
            f"n=500 should clear the default min-samples gate; got: {joined}"
        )

    @pytest.mark.skipif(not _HAS_LIGHTGBM, reason="lightgbm not installed")
    def test_n_equals_600_fits_gbm_booster(self):
        """Well above threshold with real LightGBM: booster attaches, no fallback."""
        mu, sig, doy, obs = _make_dataset(600)
        params = fit_gbm(mu, sig, doy, obs, n_estimators=20)
        assert _GBM_FALLBACK_REASON_KEY not in params.coefficients
        assert getattr(params, "_mu_booster_b64", None) is not None


class TestDefaultMinSamplesConstants:
    """Lock the two private constants that form the default threshold."""

    def test_min_samples_factor_constant_is_5(self):
        """Legacy constant remains importable and equals 5 for back-compat."""
        from kalshibot4.shared.calibration.v2 import gbm as gbm_mod

        assert gbm_mod._MIN_SAMPLES_FACTOR == 5

    def test_n_params_proxy_constant_is_100(self):
        """Legacy constant remains importable and equals 100."""
        from kalshibot4.shared.calibration.v2 import gbm as gbm_mod

        assert gbm_mod._GBM_N_PARAMS_PROXY == 100

    def test_default_effective_min_samples_is_500(self):
        """Product of the two constants is exactly 500."""
        from kalshibot4.shared.calibration.v2 import gbm as gbm_mod

        assert gbm_mod._MIN_SAMPLES_FACTOR * gbm_mod._GBM_N_PARAMS_PROXY == 500
