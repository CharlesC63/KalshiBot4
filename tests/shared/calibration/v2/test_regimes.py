"""Tests for Stage 3: Regime-dependent EMOS.

Verifies:
1. Regime classifier is deterministic given input.
2. Per-regime fit produces different params across regimes on synthetic 2-regime data.
"""

from __future__ import annotations

import numpy as np

from kalshibot4.shared.calibration.v2.regimes import (
    detect_regime,
    fit_per_regime,
    predict_per_regime,
)
from kalshibot4.shared.models import EMOSParamsV2

RNG = np.random.default_rng(2024)


class TestDetectRegime:
    # ------------------------------------------------------------------ #
    # KDEN                                                                  #
    # ------------------------------------------------------------------ #
    def test_kden_downslope(self):
        state = {"wind_direction_700hpa": 270.0, "wind_speed_700hpa": 10.0}
        regime = detect_regime("KDEN", state)
        assert regime == "downslope"

    def test_kden_upslope(self):
        state = {"wind_direction_700hpa": 110.0, "wind_speed_700hpa": 5.0}
        regime = detect_regime("kden", state)
        assert regime == "upslope"

    def test_kden_quiescent(self):
        state = {"wind_direction_700hpa": 180.0, "wind_speed_700hpa": 3.0}
        regime = detect_regime("KDEN", state)
        assert regime == "quiescent"

    def test_kden_deterministic(self):
        state = {"wind_direction_700hpa": 270.0, "wind_speed_700hpa": 10.0}
        assert detect_regime("KDEN", state) == detect_regime("KDEN", state)

    # ------------------------------------------------------------------ #
    # KLAX                                                                  #
    # ------------------------------------------------------------------ #
    def test_klax_marine_layer(self):
        state = {
            "relative_humidity_850hpa": 90.0,
            "wind_direction_850hpa": 250.0,  # onshore
            "relative_humidity_2m": 75.0,
            "wind_speed_850hpa": 3.0,
        }
        regime = detect_regime("KLAX", state)
        assert regime == "marine_layer"

    def test_klax_santa_ana(self):
        state = {
            "relative_humidity_850hpa": 30.0,
            "wind_direction_850hpa": 40.0,   # offshore NE
            "relative_humidity_2m": 15.0,
            "wind_speed_850hpa": 8.0,
        }
        regime = detect_regime("klax", state)
        assert regime == "santa_ana"

    def test_klax_neither(self):
        state = {
            "relative_humidity_850hpa": 60.0,
            "wind_direction_850hpa": 180.0,
            "relative_humidity_2m": 55.0,
            "wind_speed_850hpa": 5.0,
        }
        regime = detect_regime("KLAX", state)
        assert regime == "neither"

    # ------------------------------------------------------------------ #
    # KMDW                                                                  #
    # ------------------------------------------------------------------ #
    def test_kmdw_lake_breeze(self):
        # Wind from 070° (onshore), weak, during peak time, positive contrast.
        state = {
            "wind_direction_925hpa": 70.0,
            "wind_speed_925hpa": 3.0,
            "temperature_2m": 28.0,
            "soil_temperature_0cm": 15.0,  # large positive contrast
            "hour_utc": 19.0,
        }
        regime = detect_regime("KMDW", state)
        assert regime == "lake_breeze"

    def test_kmdw_offshore(self):
        # Wind from west (270°) — not in lake sector.
        state = {
            "wind_direction_925hpa": 270.0,
            "wind_speed_925hpa": 12.0,
            "temperature_2m": 20.0,
            "soil_temperature_0cm": 18.0,
            "hour_utc": 14.0,
        }
        regime = detect_regime("kmdw", state)
        assert regime == "offshore"

    # ------------------------------------------------------------------ #
    # Unknown station                                                        #
    # ------------------------------------------------------------------ #
    def test_unknown_station_returns_none(self):
        state = {"wind_direction_700hpa": 270.0}
        assert detect_regime("KATL", state) is None

    def test_deterministic_across_calls(self):
        state = {"wind_direction_700hpa": 270.0, "wind_speed_700hpa": 10.0}
        r1 = detect_regime("KDEN", state)
        r2 = detect_regime("KDEN", state)
        assert r1 == r2


class TestFitPerRegime:
    def _make_regime_data(self, n_per_regime: int = 200):
        """Generate synthetic data with two clear regimes.

        Regime A: true mu = ens_mean + 5 (warm bias)
        Regime B: true mu = ens_mean - 5 (cold bias)
        """
        rng = np.random.default_rng(77)
        n = n_per_regime * 2
        mu_ens = rng.normal(75, 5, n)
        sig_ens = np.abs(rng.normal(3, 0.5, n)) + 0.5
        doy = np.tile(np.arange(1, 366), 2)[:n]
        labels = np.array(["A"] * n_per_regime + ["B"] * n_per_regime)

        obs = np.where(
            labels == "A",
            mu_ens + 5 + rng.normal(0, 1, n),
            mu_ens - 5 + rng.normal(0, 1, n),
        )
        return mu_ens, sig_ens, doy, obs, labels

    def test_fit_returns_dict_with_regimes(self):
        mu_ens, sig_ens, doy, obs, labels = self._make_regime_data()
        result = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN", target="max"
        )
        assert "A" in result
        assert "B" in result
        assert "_pooled" in result

    def test_per_regime_params_differ(self):
        """Regime A and B should have different intercepts (different biases)."""
        mu_ens, sig_ens, doy, obs, labels = self._make_regime_data(300)
        result = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN"
        )
        a_intercept = result["A"].coefficients.get("intercept", 0.0)
        b_intercept = result["B"].coefficients.get("intercept", 0.0)
        # A is warm-biased (+5), B is cold-biased (-5), so intercepts should differ.
        assert abs(a_intercept - b_intercept) > 0.5, (
            f"Regime intercepts should differ: A={a_intercept:.3f} B={b_intercept:.3f}"
        )

    def test_all_params_are_emos_v2(self):
        mu_ens, sig_ens, doy, obs, labels = self._make_regime_data()
        result = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KLAX"
        )
        for key, params in result.items():
            assert isinstance(params, EMOSParamsV2), f"Expected EMOSParamsV2 for key {key}"

    def test_predict_per_regime_dispatches(self):
        mu_ens, sig_ens, doy, obs, labels = self._make_regime_data()
        result = fit_per_regime(
            mu_ens, sig_ens, doy, obs, labels, station="KDEN"
        )
        synoptic_state = {"wind_direction_700hpa": 270.0, "wind_speed_700hpa": 10.0}
        mu, sigma, regime = predict_per_regime(
            ensemble_mean=75.0,
            ensemble_std=3.0,
            doy=180,
            synoptic_state=synoptic_state,
            params_by_regime=result,
            station="KDEN",
        )
        assert np.isfinite(mu)
        assert sigma > 0
        assert regime == "downslope"
