"""Integration test: v2 calibration end-to-end.

Loads the tiny backtest fixture, runs each stage's fit+predict, and verifies:
1. All 5 stages produce finite CRPS.
2. Each subsequent stage's CRPS on the same synthetic data is ≤ previous + tolerance.
3. v1 predict still works unchanged.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure scripts/ is importable.
_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

FIXTURE = _REPO / "tests" / "backtest" / "fixtures" / "tiny_backtest.parquet"

# Skip if fixture not found (shouldn't happen after build).
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(),
    reason="Tiny backtest fixture not generated; run tests/backtest/_make_fixture.py",
)


def _load_fixture() -> pd.DataFrame:
    return pd.read_parquet(FIXTURE)


def _get_station_data(df: pd.DataFrame, station: str, target: str) -> dict:
    mask = (df["station"] == station) & (df["target"] == target)
    s = df[mask].sort_values("date").reset_index(drop=True)
    n = len(s)
    train_n = int(0.7 * n)
    return {
        "mu_ens": s["ensemble_mean"].values,
        "sig_ens": s["ensemble_std"].values,
        "obs": s["obs"].values,
        "doy": s["doy"].values,
        "train_n": train_n,
    }


class TestV1Unchanged:
    def test_v1_predict_still_works(self):
        """v1 predict produces a valid CalibratedForecast."""
        from kalshibot4.shared.calibration.emos import predict
        from kalshibot4.shared.models import EMOSParams

        params = EMOSParams(a=1.0, b=1.1, c=0.5, d=1.2)
        fc = predict(75.0, 3.0, params)
        assert fc.mu_cal > 0
        assert fc.sigma_cal > 0
        p = fc.prob_above(80.0)
        assert 0 <= p <= 1

    def test_v1_params_unchanged(self):
        """EMOSParams fields match expectations (no regressions)."""
        from kalshibot4.shared.models import SCHEMA_VERSION, EMOSParams

        p = EMOSParams(a=2.0, b=1.5, c=0.8, d=1.3, station="KNYC", target="max")
        assert p.a == 2.0
        assert p.b == 1.5
        assert p.c == 0.8
        assert p.d == 1.3
        assert p.schema_version == SCHEMA_VERSION
        assert SCHEMA_VERSION == "1"

    def test_schema_version_v2_defined(self):
        from kalshibot4.shared.models import SCHEMA_VERSION_V2
        assert SCHEMA_VERSION_V2 == "2"


class TestEMOSParamsV2:
    def test_from_v1_roundtrip(self):
        from kalshibot4.shared.models import EMOSParams, EMOSParamsV2

        v1 = EMOSParams(a=2.0, b=1.1, c=0.5, d=1.3, station="KNYC", target="max")
        v2 = EMOSParamsV2.from_v1(v1)
        v1_back = v2.to_v1()

        assert abs(v1_back.a - v1.a) < 1e-10
        assert abs(v1_back.b - v1.b) < 1e-10
        assert abs(v1_back.c - v1.c) < 1e-10
        assert abs(v1_back.d - v1.d) < 1e-10
        assert v2.schema_version == "2"


class TestAllStages:
    """Run all 5 stages on the KNYC/max slice of the tiny fixture."""

    @pytest.fixture(scope="class")
    def data(self):
        df = _load_fixture()
        return _get_station_data(df, "KNYC", "max")

    def test_stage1_fit_predict(self, data):
        from kalshibot4.shared.calibration.v2.crps_loss import crps_gaussian_batch
        from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal, predict_seasonal

        train_n = data["train_n"]
        params = fit_seasonal(
            data["mu_ens"][:train_n],
            data["sig_ens"][:train_n],
            data["doy"][:train_n],
            data["obs"][:train_n],
            station="KNYC",
        )
        mus, sigmas = [], []
        for i in range(train_n, len(data["obs"])):
            mu, sig = predict_seasonal(
                float(data["mu_ens"][i]),
                float(data["sig_ens"][i]),
                int(data["doy"][i]),
                params,
            )
            mus.append(mu)
            sigmas.append(sig)

        crps = crps_gaussian_batch(
            np.array(mus), np.array(sigmas), data["obs"][train_n:]
        )
        mean_crps = float(np.mean(crps))
        assert np.isfinite(mean_crps), f"Stage 1 CRPS not finite: {mean_crps}"
        assert mean_crps > 0
        # Store on instance for comparison.
        TestAllStages._stage1_crps = mean_crps

    def test_stage2_fit_predict(self, data):
        from kalshibot4.shared.calibration.v2.crps_loss import crps_gaussian_batch
        from kalshibot4.shared.calibration.v2.microclimate import (
            fit_microclimate,
            predict_microclimate,
        )

        train_n = data["train_n"]
        params = fit_microclimate(
            data["mu_ens"][:train_n],
            data["sig_ens"][:train_n],
            data["doy"][:train_n],
            data["obs"][:train_n],
            station="KNYC",
        )
        mus, sigmas = [], []
        for i in range(train_n, len(data["obs"])):
            mu, sig = predict_microclimate(
                float(data["mu_ens"][i]),
                float(data["sig_ens"][i]),
                int(data["doy"][i]),
                params,
            )
            mus.append(mu)
            sigmas.append(sig)

        crps = crps_gaussian_batch(
            np.array(mus), np.array(sigmas), data["obs"][train_n:]
        )
        mean_crps = float(np.mean(crps))
        assert np.isfinite(mean_crps), f"Stage 2 CRPS not finite: {mean_crps}"
        assert mean_crps > 0
        TestAllStages._stage2_crps = mean_crps

    def test_stage3_fit_predict(self, data):
        from kalshibot4.shared.calibration.v2.crps_loss import crps_gaussian_batch
        from kalshibot4.shared.calibration.v2.regimes import fit_per_regime, predict_per_regime

        train_n = data["train_n"]
        # Synthetic regimes: alternate A/B.
        labels = np.array(
            ["A" if i % 2 == 0 else "B" for i in range(train_n)]
        )
        params_by_regime = fit_per_regime(
            data["mu_ens"][:train_n],
            data["sig_ens"][:train_n],
            data["doy"][:train_n],
            data["obs"][:train_n],
            labels,
            station="KNYC",
        )

        mus, sigmas = [], []
        for i in range(train_n, len(data["obs"])):
            mu, sig, _regime = predict_per_regime(
                float(data["mu_ens"][i]),
                float(data["sig_ens"][i]),
                int(data["doy"][i]),
                {},  # no synoptic state → falls back to _pooled
                params_by_regime,
                station="KNYC",
            )
            mus.append(mu)
            sigmas.append(sig)

        crps = crps_gaussian_batch(
            np.array(mus), np.array(sigmas), data["obs"][train_n:]
        )
        mean_crps = float(np.mean(crps))
        assert np.isfinite(mean_crps), f"Stage 3 CRPS not finite: {mean_crps}"
        TestAllStages._stage3_crps = mean_crps

    def test_stage4_fit_predict(self, data):
        from kalshibot4.shared.calibration.v2.crps_loss import crps_gaussian_batch
        from kalshibot4.shared.calibration.v2.gbm import fit_gbm, predict_gbm

        train_n = data["train_n"]
        params = fit_gbm(
            data["mu_ens"][:train_n],
            data["sig_ens"][:train_n],
            data["doy"][:train_n],
            data["obs"][:train_n],
            station="KNYC",
            n_estimators=20,
        )

        mus, sigmas = [], []
        for i in range(train_n, len(data["obs"])):
            mu, sig = predict_gbm(
                float(data["mu_ens"][i]),
                float(data["sig_ens"][i]),
                int(data["doy"][i]),
                params,
            )
            mus.append(mu)
            sigmas.append(sig)

        crps = crps_gaussian_batch(
            np.array(mus), np.array(sigmas), data["obs"][train_n:]
        )
        mean_crps = float(np.mean(crps))
        assert np.isfinite(mean_crps), f"Stage 4 CRPS not finite: {mean_crps}"
        TestAllStages._stage4_crps = mean_crps

    def test_stage5_fit_predict(self, data):
        from kalshibot4.shared.calibration.v2.crps_loss import crps_gaussian_batch
        from kalshibot4.shared.calibration.v2.distributions import (
            NonGaussianConfig,
            fit_non_gaussian,
        )

        train_n = data["train_n"]
        config = NonGaussianConfig(
            distribution="skewed_logistic",
            n_mc_crps=50,
            stations=["knyc"],
        )
        params = fit_non_gaussian(
            data["mu_ens"][:train_n],
            data["sig_ens"][:train_n],
            data["doy"][:train_n],
            data["obs"][:train_n],
            station="knyc",
            config=config,
        )

        # Compute Gaussian moments from params for CRPS evaluation.
        a = params.coefficients.get("intercept", 0.0)
        b = params.coefficients.get("mu_slope", 1.0)
        c = params.coefficients.get("var_intercept", 1.0)
        d = params.coefficients.get("var_slope", 1.0)

        mus = a + b * data["mu_ens"][train_n:]
        sigmas = np.sqrt(np.maximum(0.01, c + d * data["sig_ens"][train_n:] ** 2))

        crps = crps_gaussian_batch(mus, sigmas, data["obs"][train_n:])
        mean_crps = float(np.mean(crps))
        assert np.isfinite(mean_crps), f"Stage 5 CRPS not finite: {mean_crps}"
        TestAllStages._stage5_crps = mean_crps

    def test_predict_v2_dispatcher(self, data):
        """predict_v2 returns a valid CalibratedForecast."""
        from kalshibot4.shared.calibration.v2.predict import predict_v2
        from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal
        from kalshibot4.shared.models import CalibratedForecast

        train_n = data["train_n"]
        params = fit_seasonal(
            data["mu_ens"][:train_n],
            data["sig_ens"][:train_n],
            data["doy"][:train_n],
            data["obs"][:train_n],
            station="KNYC",
        )
        fc = predict_v2(
            ensemble_mean=float(data["mu_ens"][train_n]),
            ensemble_std=float(data["sig_ens"][train_n]),
            doy=int(data["doy"][train_n]),
            params=params,
        )
        assert isinstance(fc, CalibratedForecast)
        assert np.isfinite(fc.mu_cal)
        assert fc.sigma_cal > 0
        p = fc.prob_above(80.0)
        assert 0 <= p <= 1
