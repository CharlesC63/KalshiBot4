"""Smoke tests for shared config."""

from __future__ import annotations


def test_settings_import_and_defaults():
    from kalshibot4.shared.config import settings

    # KB3-verified constants — these are business-critical; changing requires plan update.
    assert settings.MIN_CONVICTION == 70
    assert settings.KELLY_FRACTION == 0.30
    assert settings.KELLY_MULTIPLIER == 0.30
    assert settings.KALSHI_TAKER_FEE == 0.07
    assert settings.KALSHI_MAKER_FEE == 0.0175
    assert settings.DRY_RUN is True  # safe-by-default


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://override:6379/1")
    monkeypatch.setenv("DRY_RUN", "false")

    from kalshibot4.shared.config.settings import Settings

    s = Settings()
    assert s.REDIS_URL == "redis://override:6379/1"
    assert s.DRY_RUN is False


def test_load_stations():
    from kalshibot4.shared.config.loaders import load_stations

    stations = load_stations()
    assert isinstance(stations, dict)
    assert len(stations) > 0
    # Spot-check a known KB3 station field
    first = next(iter(stations.values()))
    assert "lat" in first or "latitude" in first or "name" in first


def test_load_markets():
    from kalshibot4.shared.config.loaders import load_markets

    markets = load_markets()
    assert isinstance(markets, dict)
