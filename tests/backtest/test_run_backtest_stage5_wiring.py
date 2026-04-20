"""Tests for the Stage 5 non-Gaussian wiring in ``scripts.backtest.run_backtest``.

Verifies that:

1. ``run_stage_5`` dispatches to ``fit_non_gaussian`` with the expected
   train-window arrays and station/target metadata.
2. ``run_stage_5`` unpacks ``mu_cal`` / ``sigma_cal`` from the
   ``CalibratedForecast`` returned by ``predict_non_gaussian_as_forecast``.
3. Stations outside ``NonGaussianConfig.stations`` still run end-to-end
   (Gaussian fallback happens inside ``fit_non_gaussian`` — the harness
   does not special-case it).
4. ``run_stage_n(stage=5, ...)`` routes through ``run_stage_5``.

All tests are offline — no network I/O, no LightGBM, no parquet.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

_REPO = pathlib.Path(__file__).parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.backtest import run_backtest as rb  # noqa: E402


def _station_df(station: str, n_days: int = 12) -> pd.DataFrame:
    """Tiny per-station max-temp frame with enough rows to fit a seasonal EMOS."""
    dates = pd.date_range("2024-06-01", periods=n_days, freq="D")
    rng = np.random.default_rng(seed=hash(station) & 0xFFFF)
    obs = 78.0 + rng.normal(0, 2.0, size=n_days)
    return pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "station": [station] * n_days,
            "target": ["max"] * n_days,
            "ensemble_mean": 78.0 + rng.normal(0, 1.0, size=n_days),
            "ensemble_std": np.full(n_days, 1.5),
            "obs": obs,
        }
    )


class _FakeForecast:
    """Minimal stand-in for ``CalibratedForecast`` — only ``mu_cal`` / ``sigma_cal`` used."""

    def __init__(self, mu_cal: float, sigma_cal: float):
        self.mu_cal = float(mu_cal)
        self.sigma_cal = float(sigma_cal)


# ---------------------------------------------------------------------------
# 1. run_stage_5 dispatches to fit_non_gaussian
# ---------------------------------------------------------------------------


def test_run_stage_5_dispatches_to_fit_non_gaussian(monkeypatch):
    df = _station_df("KDEN", n_days=10)
    captured: dict[str, object] = {}

    def _fake_fit(
        ensemble_mean,
        ensemble_std,
        doy,
        observations,
        station="",
        target="",
        fitted_date="",
        config=None,
    ):
        captured["ensemble_mean"] = np.asarray(ensemble_mean)
        captured["ensemble_std"] = np.asarray(ensemble_std)
        captured["doy"] = np.asarray(doy)
        captured["observations"] = np.asarray(observations)
        captured["station"] = station
        captured["target"] = target
        captured["config"] = config
        from kalshibot4.shared.models import EMOSParamsV2
        return EMOSParamsV2(station=station, target=target)

    def _fake_predict(mu_e, sig_e, params):
        return _FakeForecast(float(mu_e), float(sig_e))

    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.distributions.fit_non_gaussian", _fake_fit
    )
    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.distributions.predict_non_gaussian_as_forecast",
        _fake_predict,
    )

    train_idx = np.arange(0, 8)
    test_idx = np.arange(8, 10)
    mus, sigmas, family = rb.run_stage_5(train_idx, test_idx, df)

    assert captured["ensemble_mean"].shape == (8,)
    assert captured["observations"].shape == (8,)
    assert captured["doy"].shape == (8,)
    assert captured["station"] == "KDEN"
    assert captured["target"] == "max"
    # Default (None) was passed through so fit_non_gaussian uses its own default.
    assert captured["config"] is None
    assert mus.shape == (2,)
    assert sigmas.shape == (2,)
    assert family


# ---------------------------------------------------------------------------
# 2. run_stage_5 extracts mu_cal / sigma_cal from CalibratedForecast
# ---------------------------------------------------------------------------


def test_run_stage_5_returns_mu_sigma_from_calibrated_forecast(monkeypatch):
    df = _station_df("KLAX", n_days=10)

    def _fake_fit(*args, **kwargs):
        from kalshibot4.shared.models import EMOSParamsV2
        return EMOSParamsV2()

    # Return per-row distinct mu/sigma so we can assert unpacking by value.
    calls: list[tuple[float, float]] = []

    def _fake_predict(mu_e, sig_e, params):
        calls.append((float(mu_e), float(sig_e)))
        return _FakeForecast(mu_cal=float(mu_e) + 100.0, sigma_cal=float(sig_e) * 2.0)

    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.distributions.fit_non_gaussian", _fake_fit
    )
    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.distributions.predict_non_gaussian_as_forecast",
        _fake_predict,
    )

    train_idx = np.arange(0, 8)
    test_idx = np.arange(8, 10)
    mus, sigmas, _family = rb.run_stage_5(train_idx, test_idx, df)

    # Each test row triggered one predict call.
    assert len(calls) == len(test_idx)
    expected_mus = np.array([e + 100.0 for e, _ in calls])
    expected_sigmas = np.array([s * 2.0 for _, s in calls])
    np.testing.assert_allclose(mus, expected_mus)
    np.testing.assert_allclose(sigmas, expected_sigmas)


# ---------------------------------------------------------------------------
# 3. Stations outside config.stations still run end-to-end (real fit path)
# ---------------------------------------------------------------------------


def test_run_stage_5_station_not_in_config_falls_back_gracefully():
    # KNYC is NOT in the default NonGaussianConfig.stations (["kden","klax"]).
    # The fallback path runs inside ``fit_non_gaussian`` — the harness must
    # still produce (mus, sigmas, family) without raising.
    df = _station_df("KNYC", n_days=12)
    mus, sigmas, family = rb.run_stage_5(
        np.arange(0, 10), np.arange(10, 12), df
    )
    assert mus.shape == (2,)
    assert sigmas.shape == (2,)
    assert np.all(sigmas > 0)
    assert family  # populated (gaussian after fallback)


# ---------------------------------------------------------------------------
# 4. run_stage_n dispatches stage=5 through run_stage_5
# ---------------------------------------------------------------------------


def test_run_stage_n_dispatches_stage_5_correctly(monkeypatch):
    df = _station_df("KDEN", n_days=10)
    sentinel = (np.array([1.0, 2.0]), np.array([0.5, 0.6]), "sentinel_family")

    called: dict[str, object] = {}

    def _fake_stage_5(train_idx, test_idx, df_arg, non_gaussian_config=None):
        called["train_idx"] = train_idx
        called["test_idx"] = test_idx
        called["df"] = df_arg
        return sentinel

    monkeypatch.setattr(rb, "run_stage_5", _fake_stage_5)

    train_idx = np.arange(0, 8)
    test_idx = np.arange(8, 10)
    mus, sigmas, family = rb.run_stage_n(5, train_idx, test_idx, df)

    assert called["train_idx"] is train_idx
    assert called["test_idx"] is test_idx
    assert family == "sentinel_family"
    np.testing.assert_array_equal(mus, sentinel[0])
    np.testing.assert_array_equal(sigmas, sentinel[1])
