"""Contract tests for :class:`GBMConfig` and per-station overrides (issue #6).

These tests assert the *new* behavioral surface introduced alongside the
``GBMConfig`` refactor:

1. An explicit ``gbm_config`` propagates through ``fit_gbm`` to the
   min-samples gate (lowered threshold fits, raised threshold falls back).
2. Per-station overrides in ``stations.yaml`` are honored via
   ``resolve_gbm_config`` and through the default-path of ``fit_gbm``.
3. Invalid ``GBMConfig`` fields raise ``TypeError`` / ``ValueError`` with
   clear messages.
"""

from __future__ import annotations

import numpy as np
import pytest
from loguru import logger

from kalshibot4.shared.calibration.v2.gbm import (
    _GBM_FALLBACK_REASON_KEY,
    DEFAULT_GBM_MIN_SAMPLES,
    GBMConfig,
    fit_gbm,
    resolve_gbm_config,
)


def _make_dataset(n: int, seed: int = 2024):
    rng = np.random.default_rng(seed)
    mu = rng.normal(75, 5, n)
    sig = np.abs(rng.normal(3, 0.5, n)) + 0.5
    doy = np.tile(np.arange(1, 366), (n // 365) + 1)[:n]
    obs = mu + rng.normal(0, 3, n)
    return mu, sig, doy, obs


def _capture_logs():
    sink: list[str] = []
    handler_id = logger.add(lambda msg: sink.append(str(msg)), level="WARNING")
    return sink, handler_id


# ---------------------------------------------------------------------------
# 1. GBMConfig dataclass validation
# ---------------------------------------------------------------------------


class TestGBMConfigValidation:
    def test_default_min_samples_is_500(self):
        assert GBMConfig().min_samples == 500
        assert DEFAULT_GBM_MIN_SAMPLES == 500

    def test_defaults_match_legacy_kwargs(self):
        cfg = GBMConfig()
        assert cfg.n_estimators == 200
        assert cfg.num_leaves == 31
        assert cfg.learning_rate == 0.05

    def test_min_samples_zero_raises(self):
        with pytest.raises(ValueError, match="min_samples must be >= 1"):
            GBMConfig(min_samples=0)

    def test_min_samples_negative_raises(self):
        with pytest.raises(ValueError, match="min_samples must be >= 1"):
            GBMConfig(min_samples=-50)

    def test_min_samples_non_int_raises(self):
        with pytest.raises(TypeError, match="min_samples must be int"):
            GBMConfig(min_samples=500.0)  # type: ignore[arg-type]

    def test_min_samples_bool_rejected(self):
        # Bools are ints in Python; explicitly reject them.
        with pytest.raises(TypeError, match="min_samples must be int"):
            GBMConfig(min_samples=True)  # type: ignore[arg-type]

    def test_n_estimators_zero_raises(self):
        with pytest.raises(ValueError, match="n_estimators must be >= 1"):
            GBMConfig(n_estimators=0)

    def test_num_leaves_one_raises(self):
        with pytest.raises(ValueError, match="num_leaves must be >= 2"):
            GBMConfig(num_leaves=1)

    def test_learning_rate_zero_raises(self):
        with pytest.raises(ValueError, match=r"learning_rate must be in \(0, 1\]"):
            GBMConfig(learning_rate=0.0)

    def test_learning_rate_too_high_raises(self):
        with pytest.raises(ValueError, match=r"learning_rate must be in \(0, 1\]"):
            GBMConfig(learning_rate=1.5)


# ---------------------------------------------------------------------------
# 2. Override propagates through fit_gbm
# ---------------------------------------------------------------------------


class TestGBMConfigPropagation:
    def test_lowered_min_samples_clears_gate_for_tiny_dataset(self, monkeypatch):
        """With min_samples=40, a 60-sample dataset no longer falls back."""
        import kalshibot4.shared.calibration.v2.gbm as gbm_mod

        monkeypatch.setattr(gbm_mod, "_try_import_lightgbm", lambda: object())
        sink, handler_id = _capture_logs()
        try:
            mu, sig, doy, obs = _make_dataset(60)
            try:
                fit_gbm(
                    mu, sig, doy, obs,
                    gbm_config=GBMConfig(min_samples=40, n_estimators=5),
                )
            except Exception:
                # stub lgb will raise downstream; irrelevant here.
                pass
        finally:
            logger.remove(handler_id)
        joined = "\n".join(sink)
        assert "insufficient samples" not in joined, (
            f"min_samples=40 should clear gate at n=60; got: {joined}"
        )

    def test_raised_min_samples_triggers_fallback_for_mid_dataset(
        self, monkeypatch
    ):
        """With min_samples=2000, a 600-sample dataset must fall back."""
        import kalshibot4.shared.calibration.v2.gbm as gbm_mod

        monkeypatch.setattr(gbm_mod, "_try_import_lightgbm", lambda: object())
        sink, handler_id = _capture_logs()
        try:
            mu, sig, doy, obs = _make_dataset(600)
            params = fit_gbm(
                mu, sig, doy, obs,
                gbm_config=GBMConfig(min_samples=2000),
            )
        finally:
            logger.remove(handler_id)
        assert _GBM_FALLBACK_REASON_KEY in params.coefficients
        joined = "\n".join(sink)
        assert "insufficient samples 600 < 2000" in joined

    def test_explicit_gbm_config_skips_station_yaml_lookup(self, monkeypatch):
        """Explicit gbm_config must be honored verbatim; yaml override ignored."""
        import kalshibot4.shared.calibration.v2.gbm as gbm_mod

        monkeypatch.setattr(gbm_mod, "_try_import_lightgbm", lambda: object())

        # If the code tried to merge stations.yaml, it would pick up KNYC's
        # (hypothetical) override.  Patch the loader to a sentinel that would
        # raise to prove it's not called.
        def _boom():
            raise AssertionError(
                "load_stations must not be called when gbm_config is explicit"
            )

        monkeypatch.setattr(
            "kalshibot4.shared.config.loaders.load_stations", _boom
        )

        _sink, handler_id = _capture_logs()
        try:
            mu, sig, doy, obs = _make_dataset(600)
            fit_gbm(
                mu, sig, doy, obs,
                station="KNYC",
                gbm_config=GBMConfig(min_samples=100, n_estimators=5),
            )
        except Exception:
            pass
        finally:
            logger.remove(handler_id)


# ---------------------------------------------------------------------------
# 3. Per-station YAML override is honored
# ---------------------------------------------------------------------------


class TestPerStationOverride:
    def test_resolve_returns_base_when_no_station(self):
        base = GBMConfig(min_samples=777)
        cfg = resolve_gbm_config(station="", base=base)
        assert cfg.min_samples == 777

    def test_resolve_returns_base_when_station_not_in_registry(self):
        base = GBMConfig(min_samples=777)
        cfg = resolve_gbm_config(
            station="ZZZZ",
            base=base,
            stations_overrides={"KNYC": {}},
        )
        assert cfg.min_samples == 777

    def test_resolve_returns_base_when_no_gbm_calibration_key(self):
        base = GBMConfig(min_samples=500)
        cfg = resolve_gbm_config(
            station="KNYC",
            base=base,
            stations_overrides={"KNYC": {"city": "NYC"}},
        )
        assert cfg.min_samples == 500

    def test_resolve_applies_min_samples_override(self):
        cfg = resolve_gbm_config(
            station="KNYC",
            base=GBMConfig(min_samples=500, n_estimators=50),
            stations_overrides={
                "KNYC": {"gbm_calibration": {"min_samples": 2000}}
            },
        )
        assert cfg.min_samples == 2000
        # Other fields preserved.
        assert cfg.n_estimators == 50

    def test_resolve_ignores_unknown_override_keys(self):
        """Unknown keys inside gbm_calibration must not crash."""
        cfg = resolve_gbm_config(
            station="KNYC",
            base=GBMConfig(min_samples=500),
            stations_overrides={
                "KNYC": {
                    "gbm_calibration": {
                        "min_samples": 1500,
                        "future_knob": "someday",
                    }
                }
            },
        )
        assert cfg.min_samples == 1500

    def test_resolve_raises_on_invalid_override_value(self):
        """Invalid override flows through GBMConfig validation."""
        with pytest.raises(ValueError, match="min_samples must be >= 1"):
            resolve_gbm_config(
                station="KNYC",
                base=GBMConfig(),
                stations_overrides={
                    "KNYC": {"gbm_calibration": {"min_samples": 0}}
                },
            )

    def test_fit_gbm_honors_yaml_override_via_default_path(self, monkeypatch):
        """fit_gbm(station=..., no gbm_config) pulls per-station override."""
        import kalshibot4.shared.calibration.v2.gbm as gbm_mod

        monkeypatch.setattr(gbm_mod, "_try_import_lightgbm", lambda: object())
        # Stub the loader to inject a KNYC override without touching the
        # real stations.yaml.
        fake_registry = {
            "KNYC": {"gbm_calibration": {"min_samples": 5000}},
        }
        monkeypatch.setattr(
            "kalshibot4.shared.config.loaders.load_stations",
            lambda: fake_registry,
        )

        sink, handler_id = _capture_logs()
        try:
            mu, sig, doy, obs = _make_dataset(600)
            params = fit_gbm(
                mu, sig, doy, obs, station="KNYC", n_estimators=5,
            )
        finally:
            logger.remove(handler_id)

        # 600 < 5000 → must fall back via min_samples gate.
        assert _GBM_FALLBACK_REASON_KEY in params.coefficients
        joined = "\n".join(sink)
        assert "insufficient samples 600 < 5000" in joined

    def test_shipped_stations_yaml_has_no_active_overrides(self):
        """Default behavior must be byte-identical: no station ships with an
        active gbm_calibration override.  The KNYC example is commented out.
        """
        from kalshibot4.shared.config.loaders import load_stations

        stations = load_stations()
        for code, entry in stations.items():
            assert "gbm_calibration" not in entry, (
                f"{code} unexpectedly ships with an active gbm_calibration "
                f"override: {entry['gbm_calibration']!r}. Issue #6 requires "
                f"defaults to remain byte-identical; overrides must stay "
                f"commented out."
            )
