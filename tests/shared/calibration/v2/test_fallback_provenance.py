"""Contract tests for EMOS stage-fallback provenance (issue #5).

Complements the snapshot regression tests in ``test_fallback_snapshots.py``.
Those tests pin numerical behavior; these tests pin observability:

* ``EMOSParamsV2.fallback_from`` is set correctly at every fallback site.
* ``EMOSParamsV2.fallback_from`` is ``None`` on happy-path fits.
* The Prometheus counter ``kb4_emos_stage_fallback_total`` is incremented
  exactly once per fallback event with the expected label set.
"""

from __future__ import annotations

import numpy as np
import pytest
from prometheus_client import REGISTRY

from kalshibot4.shared.calibration.v2.microclimate import fit_microclimate
from kalshibot4.shared.calibration.v2.regimes import fit_per_regime
from kalshibot4.shared.models import EMOSParamsV2

_COUNTER_NAME = "kb4_emos_stage_fallback_total"


def _counter_value(station: str, target: str, stage_from: str, stage_to: str) -> float:
    """Read the counter sample for the given label tuple (0.0 if unset)."""
    val = REGISTRY.get_sample_value(
        _COUNTER_NAME,
        {"station": station, "target": target, "from": stage_from, "to": stage_to},
    )
    return float(val) if val is not None else 0.0


# ---------------------------------------------------------------------------
# Training-data factories
# ---------------------------------------------------------------------------


def _make_basic_frame(n: int = 250) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(99)
    mu_ens = rng.normal(72.0, 4.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.4, n)) + 0.5
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n]
    obs = mu_ens + rng.normal(0.0, 2.5, n)
    return mu_ens, sig_ens, doy, obs


def _make_regime_frame_with_undersampled(
    n_per_full: int = 200, n_under: int = 10
) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(101)
    n = 2 * n_per_full + n_under
    mu_ens = rng.normal(72.0, 4.0, n)
    sig_ens = np.abs(rng.normal(3.0, 0.4, n)) + 0.5
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n]
    labels = np.array(
        ["A"] * n_per_full + ["B"] * n_per_full + ["C"] * n_under,
    )
    obs = mu_ens + rng.normal(0.0, 1.5, n)
    return mu_ens, sig_ens, doy, obs, labels


# ---------------------------------------------------------------------------
# EMOSParamsV2.fallback_from — field contract
# ---------------------------------------------------------------------------


class TestFallbackFromField:
    def test_default_is_none(self):
        """A freshly constructed EMOSParamsV2 has no fallback breadcrumb."""
        p = EMOSParamsV2()
        assert p.fallback_from is None

    def test_microclimate_no_feature_data_sets_stage2_stage1(self):
        mu_ens, sig_ens, doy, obs = _make_basic_frame()
        params = fit_microclimate(
            mu_ens, sig_ens, doy, obs,
            station="KATL", target="max", feature_data=None,
        )
        assert params.fallback_from == "stage2->stage1"

    def test_microclimate_with_features_has_no_fallback(self):
        """Stage 2 with real covariates must NOT mark fallback_from."""
        n = 250
        mu_ens, sig_ens, doy, obs = _make_basic_frame(n)
        # A minimal KDEN feature_data that build_station_covariates accepts.
        rng = np.random.default_rng(33)
        feature_data = {
            "wind_direction_700hpa": rng.uniform(0, 360, n),
            "wind_speed_700hpa": rng.uniform(0, 15, n),
            "temperature_700hpa": rng.normal(-5, 3, n),
            "temperature_850hpa": rng.normal(8, 3, n),
            "relative_humidity_850hpa": rng.uniform(40, 90, n),
            "boundary_layer_height": rng.uniform(500, 3500, n),
        }
        params = fit_microclimate(
            mu_ens, sig_ens, doy, obs,
            station="kden", target="max", feature_data=feature_data,
        )
        assert params.fallback_from is None

    def test_regime_undersampled_sets_stage3_pooled(self):
        mu_ens, sig_ens, doy, obs, labels = _make_regime_frame_with_undersampled()
        result = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels,
            station="KDEN", target="max",
        )
        # "C" has only 10 samples → pooled fallback → stage3->pooled.
        assert result["C"].fallback_from == "stage3->pooled"

    def test_regime_well_sampled_has_no_fallback(self):
        """Well-sampled regime fits must NOT be marked as a Stage-3 fallback.

        The Stage 2 sub-fit will still be marked stage2->stage1 because the
        test omits feature_data, but the per-regime dispatch itself did not
        fall back: fallback_from carries the *last* transition recorded on
        the params object, which for a Stage-2 fit is stage2->stage1.
        """
        mu_ens, sig_ens, doy, obs, labels = _make_regime_frame_with_undersampled()
        result = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels,
            station="KDEN", target="max",
        )
        # A and B were fit per-regime (no Stage-3 fallback). Since the inner
        # Stage-2 fit had no feature_data, the field reflects stage2->stage1.
        for key in ("A", "B"):
            assert result[key].fallback_from == "stage2->stage1", (
                f"regime {key}: expected stage2->stage1 from inner Stage-2 "
                f"collapse, got {result[key].fallback_from!r}"
            )


# ---------------------------------------------------------------------------
# Prometheus counter — emission contract
# ---------------------------------------------------------------------------


class TestFallbackCounter:
    def test_microclimate_fallback_increments_once(self):
        before = _counter_value("KXYZ", "max", "stage2", "stage1")
        mu_ens, sig_ens, doy, obs = _make_basic_frame()
        fit_microclimate(
            mu_ens, sig_ens, doy, obs,
            station="KXYZ", target="max", feature_data=None,
        )
        after = _counter_value("KXYZ", "max", "stage2", "stage1")
        assert after == pytest.approx(before + 1.0), (
            f"expected counter to increment by 1, got {before} -> {after}"
        )

    def test_microclimate_with_features_does_not_increment(self):
        n = 250
        mu_ens, sig_ens, doy, obs = _make_basic_frame(n)
        rng = np.random.default_rng(44)
        feature_data = {
            "wind_direction_700hpa": rng.uniform(0, 360, n),
            "wind_speed_700hpa": rng.uniform(0, 15, n),
            "temperature_700hpa": rng.normal(-5, 3, n),
            "temperature_850hpa": rng.normal(8, 3, n),
            "relative_humidity_850hpa": rng.uniform(40, 90, n),
            "boundary_layer_height": rng.uniform(500, 3500, n),
        }
        before = _counter_value("kden", "max", "stage2", "stage1")
        fit_microclimate(
            mu_ens, sig_ens, doy, obs,
            station="kden", target="max", feature_data=feature_data,
        )
        after = _counter_value("kden", "max", "stage2", "stage1")
        assert after == pytest.approx(before), (
            f"happy-path fit must not increment counter: {before} -> {after}"
        )

    def test_regime_undersampled_increments_stage3_pooled(self):
        station = "KDEN2"  # unique station label to isolate this test's delta
        before = _counter_value(station, "max", "stage3", "pooled")
        mu_ens, sig_ens, doy, obs, labels = _make_regime_frame_with_undersampled()
        fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels,
            station=station, target="max",
        )
        after = _counter_value(station, "max", "stage3", "pooled")
        # Exactly one under-sampled regime ("C") triggers a stage3->pooled
        # event for this (station, target) label tuple.
        assert after == pytest.approx(before + 1.0), (
            f"expected exactly one stage3->pooled event, got {before} -> {after}"
        )
