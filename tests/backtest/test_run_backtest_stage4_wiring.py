"""Tests for the Stage 4 EMOS-GB wiring in ``scripts.backtest.run_backtest``.

Mirrors ``test_run_backtest_stage2_wiring.py``. Verifies:

1. ``run_stage_4`` routes to ``fit_gbm`` / ``predict_gbm`` with the right
   slice of feature_data.
2. When LightGBM is not importable, the gbm module's internal fallback
   lets ``run_stage_4`` complete without raising and return arrays of the
   expected shape.
3. The "no microclimate for station" warning fires once per station per
   process, via ``_GBM_WARNED`` (distinct from ``_MICROCLIMATE_WARNED``).
4. ``run_stage_n(4, ...)`` dispatches to ``run_stage_4`` and NOT to the
   Stage 2 proxy branch used for stages 3 / 5.

All tests are offline; LightGBM is neither installed nor required here.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.backtest import run_backtest as rb  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_warned_sets():
    """Isolate module-level warn-once state across tests."""
    rb._GBM_WARNED.clear()
    rb._MICROCLIMATE_WARNED.clear()
    yield
    rb._GBM_WARNED.clear()
    rb._MICROCLIMATE_WARNED.clear()


# ---------------------------------------------------------------------------
# Helpers: tiny KNYC fixture frame + microclimate shard (mirrors Stage 2 tests).
# ---------------------------------------------------------------------------


def _knyc_df(n_days: int = 8) -> pd.DataFrame:
    dates = pd.date_range("2024-08-01", periods=n_days, freq="D")
    rng = np.random.default_rng(seed=0)
    obs = 80.0 + rng.normal(0, 2.0, size=n_days)
    return pd.DataFrame(
        {
            "date": [d.strftime("%Y-%m-%d") for d in dates],
            "station": ["KNYC"] * n_days,
            "target": ["max"] * n_days,
            "ensemble_mean": 80.0 + rng.normal(0, 1.0, size=n_days),
            "ensemble_std": np.full(n_days, 1.5),
            "obs": obs,
        }
    )


def _write_microclimate_shard(root: pathlib.Path, dates: list[str]) -> None:
    df = pd.DataFrame(
        {
            "date": dates,
            "station": ["KNYC"] * len(dates),
            "source": ["OPEN_METEO_HISTORICAL_FORECAST_gfs_seamless"] * len(dates),
            "cloud_cover": np.linspace(20.0, 80.0, len(dates)),
            "wind_speed_10m": np.linspace(1.0, 5.0, len(dates)),
            "shortwave_radiation": np.linspace(100.0, 500.0, len(dates)),
            "wind_direction_850hpa": np.linspace(170.0, 200.0, len(dates)),
        }
    )
    out_dir = root / "station=KNYC" / "year=2024" / "month=08"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "data.parquet", index=False)


# ---------------------------------------------------------------------------
# 1. run_stage_4 dispatches to fit_gbm / predict_gbm
# ---------------------------------------------------------------------------


def test_run_stage_4_dispatches_to_gbm(tmp_path, monkeypatch):
    df = _knyc_df(n_days=8)
    _write_microclimate_shard(tmp_path, df["date"].tolist())

    captured: dict[str, object] = {}

    def _fake_fit(
        ensemble_mean,
        ensemble_std,
        doy,
        observations,
        station="",
        target="",
        feature_data=None,
        **kwargs,
    ):
        captured["fit_feature_data"] = feature_data
        captured["fit_train_n"] = len(observations)
        from kalshibot4.shared.models import EMOSParamsV2
        return EMOSParamsV2(station=station, target=target)

    def _fake_predict(mu_e, sig_e, doy, params, feature_data=None):
        captured.setdefault("predict_feature_datas", []).append(feature_data)  # type: ignore[union-attr]
        return float(mu_e), float(sig_e)

    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.fit_gbm", _fake_fit
    )
    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.predict_gbm", _fake_predict
    )

    train_idx = np.arange(0, 6)
    test_idx = np.arange(6, 8)
    mus, sigmas, family = rb.run_stage_4(
        train_idx, test_idx, df, microclimate_root=tmp_path
    )

    # Fit got a non-None feature_data dict keyed by KNYC's FEATURES list,
    # plus ``hour_utc`` injected by FIX-STAGE2-MICRO (KMDW lake-breeze gate).
    fit_fd = captured["fit_feature_data"]
    assert isinstance(fit_fd, dict)
    assert set(fit_fd.keys()) == {
        "cloud_cover",
        "wind_speed_10m",
        "shortwave_radiation",
        "wind_direction_850hpa",
        "hour_utc",
    }
    assert all(v.shape == (len(train_idx),) for v in fit_fd.values())
    assert captured["fit_train_n"] == len(train_idx)

    # Predict got a per-row dict of length-1 arrays, one call per test row.
    predicts = captured["predict_feature_datas"]
    assert len(predicts) == len(test_idx)
    for pf in predicts:
        assert isinstance(pf, dict)
        for arr in pf.values():
            assert arr.shape == (1,)

    assert mus.shape == (len(test_idx),)
    assert sigmas.shape == (len(test_idx),)
    assert family


# ---------------------------------------------------------------------------
# 2. LightGBM-unavailable fallback: harness completes with valid arrays.
# ---------------------------------------------------------------------------


def test_run_stage_4_lightgbm_unavailable_falls_back_cleanly(tmp_path, monkeypatch):
    df = _knyc_df(n_days=12)
    _write_microclimate_shard(tmp_path, df["date"].tolist())

    # Pin ``_try_import_lightgbm`` to None so fit_gbm delegates to
    # _microclimate_fallback and predict_gbm delegates to predict_seasonal.
    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm._try_import_lightgbm",
        lambda: None,
    )

    mus, sigmas, family = rb.run_stage_4(
        np.arange(0, 10), np.arange(10, 12), df, microclimate_root=tmp_path
    )

    assert mus.shape == (2,)
    assert sigmas.shape == (2,)
    assert np.all(np.isfinite(mus))
    assert np.all(np.isfinite(sigmas))
    assert family


# ---------------------------------------------------------------------------
# 3. Warn-once-per-station on missing microclimate
# ---------------------------------------------------------------------------


def test_run_stage_4_warns_once_per_station_on_missing_microclimate(
    tmp_path, monkeypatch
):
    df = _knyc_df(n_days=8)

    warn_calls: list[str] = []

    def _fake_warn(msg, *args, **kwargs):
        warn_calls.append(str(msg))

    from loguru import logger as lg
    monkeypatch.setattr(lg, "warning", _fake_warn)

    def _fake_fit(*args, **kwargs):
        from kalshibot4.shared.models import EMOSParamsV2
        return EMOSParamsV2()

    def _fake_predict(mu_e, sig_e, doy, params, feature_data=None):
        return float(mu_e), float(sig_e)

    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.fit_gbm", _fake_fit
    )
    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.predict_gbm", _fake_predict
    )

    rb.run_stage_4(np.arange(0, 6), np.arange(6, 8), df, microclimate_root=tmp_path)
    rb.run_stage_4(np.arange(0, 6), np.arange(6, 8), df, microclimate_root=tmp_path)

    stage4_warnings = [
        m for m in warn_calls if "Stage 4" in m and "no microclimate" in m.lower()
    ]
    assert len(stage4_warnings) == 1, warn_calls
    # Sanity: Stage 2's warn-once set is untouched by Stage 4.
    assert "KNYC" not in rb._MICROCLIMATE_WARNED
    assert "KNYC" in rb._GBM_WARNED


# ---------------------------------------------------------------------------
# 4. run_stage_n dispatch
# ---------------------------------------------------------------------------


def test_run_stage_n_dispatches_stage_4_correctly(tmp_path, monkeypatch):
    df = _knyc_df(n_days=8)

    called: dict[str, bool] = {"stage_2": False, "stage_4": False}

    def _fake_stage_2(train_idx, test_idx, df_arg, microclimate_root=None):
        called["stage_2"] = True
        return np.zeros(len(test_idx)), np.ones(len(test_idx)), "gaussian"

    def _fake_stage_4(
        train_idx, test_idx, df_arg, microclimate_root=None, gbm_config=None
    ):
        called["stage_4"] = True
        return np.zeros(len(test_idx)), np.ones(len(test_idx)), "gaussian"

    monkeypatch.setattr(rb, "run_stage_2", _fake_stage_2)
    monkeypatch.setattr(rb, "run_stage_4", _fake_stage_4)

    rb.run_stage_n(4, np.arange(0, 6), np.arange(6, 8), df)
    assert called["stage_4"] is True
    assert called["stage_2"] is False

    # And stage=3 still flows through the Stage 2 proxy branch, unchanged.
    called["stage_2"] = False
    called["stage_4"] = False
    rb.run_stage_n(3, np.arange(0, 6), np.arange(6, 8), df)
    assert called["stage_2"] is True
    assert called["stage_4"] is False


# ---------------------------------------------------------------------------
# 5. Driver-supplied ``gbm_config`` propagates to ``fit_gbm``.
# ---------------------------------------------------------------------------


def test_run_stage_4_gbm_config_is_forwarded(tmp_path, monkeypatch):
    """Backtest drivers can pass a ``GBMConfig`` override so short-window
    runs (tw=180 → ~180 samples/fold) don't trip the default
    ``min_samples=500`` threshold and fall back to microclimate.
    """
    from kalshibot4.shared.calibration.v2.gbm import GBMConfig

    df = _knyc_df(n_days=8)
    _write_microclimate_shard(tmp_path, df["date"].tolist())

    captured: dict[str, object] = {}

    def _fake_fit(
        ensemble_mean,
        ensemble_std,
        doy,
        observations,
        station="",
        target="",
        feature_data=None,
        gbm_config=None,
        **kwargs,
    ):
        captured["gbm_config"] = gbm_config
        from kalshibot4.shared.models import EMOSParamsV2
        return EMOSParamsV2(station=station, target=target)

    def _fake_predict(mu_e, sig_e, doy, params, feature_data=None):
        return float(mu_e), float(sig_e)

    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.fit_gbm", _fake_fit
    )
    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.predict_gbm", _fake_predict
    )

    override = GBMConfig(min_samples=100, n_estimators=50)
    rb.run_stage_4(
        np.arange(0, 6),
        np.arange(6, 8),
        df,
        microclimate_root=tmp_path,
        gbm_config=override,
    )

    assert captured["gbm_config"] is override
    assert captured["gbm_config"].min_samples == 100
    assert captured["gbm_config"].n_estimators == 50


def test_run_stage_n_threads_gbm_config_to_stage_4(tmp_path, monkeypatch):
    """``run_stage_n(4, ..., gbm_config=cfg)`` forwards ``cfg`` to
    ``run_stage_4``; other stages ignore it.
    """
    from kalshibot4.shared.calibration.v2.gbm import GBMConfig

    df = _knyc_df(n_days=8)

    captured: dict[str, object] = {}

    def _fake_stage_4(train_idx, test_idx, df_arg, microclimate_root=None, gbm_config=None):
        captured["gbm_config"] = gbm_config
        return np.zeros(len(test_idx)), np.ones(len(test_idx)), "gaussian"

    monkeypatch.setattr(rb, "run_stage_4", _fake_stage_4)

    override = GBMConfig(min_samples=75)
    rb.run_stage_n(4, np.arange(0, 6), np.arange(6, 8), df, gbm_config=override)
    assert captured["gbm_config"] is override


def test_run_stage_4_without_gbm_config_passes_none(tmp_path, monkeypatch):
    """Omitting ``gbm_config`` still works; fit_gbm receives None and
    applies its own defaults. Preserves backward compatibility.
    """
    df = _knyc_df(n_days=8)
    _write_microclimate_shard(tmp_path, df["date"].tolist())

    captured: dict[str, object] = {}

    def _fake_fit(*args, gbm_config=None, **kwargs):
        captured["gbm_config"] = gbm_config
        from kalshibot4.shared.models import EMOSParamsV2
        return EMOSParamsV2()

    def _fake_predict(mu_e, sig_e, doy, params, feature_data=None):
        return float(mu_e), float(sig_e)

    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.fit_gbm", _fake_fit
    )
    monkeypatch.setattr(
        "kalshibot4.shared.calibration.v2.gbm.predict_gbm", _fake_predict
    )

    rb.run_stage_4(
        np.arange(0, 6),
        np.arange(6, 8),
        df,
        microclimate_root=tmp_path,
    )

    assert captured["gbm_config"] is None
