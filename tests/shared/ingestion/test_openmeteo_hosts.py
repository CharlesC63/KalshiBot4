"""Tests for ``kalshibot4.shared.ingestion.openmeteo_hosts``.

No network is touched. This module is pure config; we only verify the
URL + auth-params it returns for each of the seven Open-Meteo APIs in
both the free-tier and Pro-tier modes.
"""

from __future__ import annotations

import pytest

from kalshibot4.shared.ingestion.openmeteo_hosts import (
    SUPPORTED_APIS,
    get_openmeteo_host,
)

# Expected free-tier hosts, keyed by API name.
_EXPECTED_FREE = {
    "forecast": "https://api.open-meteo.com/v1/forecast",
    "ensemble": "https://ensemble-api.open-meteo.com/v1/ensemble",
    "archive": "https://archive-api.open-meteo.com/v1/archive",
    "historical_forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "marine": "https://marine-api.open-meteo.com/v1/marine",
    "air_quality": "https://air-quality-api.open-meteo.com/v1/air-quality",
    "flood": "https://flood-api.open-meteo.com/v1/flood",
}

# Expected Pro per-API hosts, keyed by API name.
_EXPECTED_PRO = {
    "forecast": "https://customer-api.open-meteo.com/v1/forecast",
    "ensemble": "https://customer-ensemble-api.open-meteo.com/v1/ensemble",
    "archive": "https://customer-archive-api.open-meteo.com/v1/archive",
    "historical_forecast": (
        "https://customer-historical-forecast-api.open-meteo.com/v1/forecast"
    ),
    "marine": "https://customer-marine-api.open-meteo.com/v1/marine",
    "air_quality": "https://customer-air-quality-api.open-meteo.com/v1/air-quality",
    "flood": "https://customer-flood-api.open-meteo.com/v1/flood",
}


class TestSupportedApis:
    def test_seven_apis_covered(self):
        assert set(SUPPORTED_APIS) == set(_EXPECTED_FREE.keys())
        assert len(SUPPORTED_APIS) == 7

    def test_expected_tables_match(self):
        # Sanity check: the two expected tables cover the same set of keys.
        assert set(_EXPECTED_FREE.keys()) == set(_EXPECTED_PRO.keys())


class TestFreeTier:
    """When no key is available the free host must be returned with no params."""

    @pytest.fixture(autouse=True)
    def _clear_env(self, monkeypatch):
        monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)

    @pytest.mark.parametrize("api,expected", list(_EXPECTED_FREE.items()))
    def test_returns_free_host_and_empty_params(self, api, expected):
        url, params = get_openmeteo_host(api)
        assert url == expected
        assert params == {}

    def test_empty_env_treated_as_unset(self, monkeypatch):
        monkeypatch.setenv("OPEN_METEO_API_KEY", "")
        url, params = get_openmeteo_host("forecast")
        assert url == _EXPECTED_FREE["forecast"]
        assert params == {}

    def test_whitespace_only_env_treated_as_unset(self, monkeypatch):
        monkeypatch.setenv("OPEN_METEO_API_KEY", "   ")
        url, params = get_openmeteo_host("forecast")
        assert url == _EXPECTED_FREE["forecast"]
        assert params == {}


class TestProTierViaEnv:
    """When ``OPEN_METEO_API_KEY`` is set, Pro host + apikey are returned."""

    @pytest.fixture(autouse=True)
    def _set_env(self, monkeypatch):
        monkeypatch.setenv("OPEN_METEO_API_KEY", "test-secret-123")

    @pytest.mark.parametrize("api,expected", list(_EXPECTED_PRO.items()))
    def test_returns_pro_host_and_apikey(self, api, expected):
        url, params = get_openmeteo_host(api)
        assert url == expected
        assert params == {"apikey": "test-secret-123"}

    def test_forecast_pro_host_specifically(self):
        # Explicit callout from the task spec.
        url, params = get_openmeteo_host("forecast")
        assert url == "https://customer-api.open-meteo.com/v1/forecast"
        assert params == {"apikey": "test-secret-123"}


class TestProTierViaArgument:
    """The explicit ``api_key`` argument overrides the env var."""

    def test_explicit_key_takes_precedence(self, monkeypatch):
        monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
        url, params = get_openmeteo_host("ensemble", api_key="explicit-key")
        assert url == _EXPECTED_PRO["ensemble"]
        assert params == {"apikey": "explicit-key"}

    def test_explicit_key_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("OPEN_METEO_API_KEY", "env-key")
        url, params = get_openmeteo_host("ensemble", api_key="explicit-key")
        assert url == _EXPECTED_PRO["ensemble"]
        assert params == {"apikey": "explicit-key"}

    def test_empty_explicit_key_falls_back_to_env(self, monkeypatch):
        monkeypatch.setenv("OPEN_METEO_API_KEY", "env-key")
        url, params = get_openmeteo_host("ensemble", api_key="")
        assert url == _EXPECTED_PRO["ensemble"]
        assert params == {"apikey": "env-key"}

    def test_empty_explicit_key_and_no_env_returns_free(self, monkeypatch):
        monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
        url, params = get_openmeteo_host("ensemble", api_key="")
        assert url == _EXPECTED_FREE["ensemble"]
        assert params == {}


class TestReturnedDictIsFresh:
    """Callers commonly ``**extra_auth`` into their own params dict; make sure
    the returned dict isn't a shared reference that could be mutated across
    calls."""

    def test_returned_params_are_independent(self, monkeypatch):
        monkeypatch.setenv("OPEN_METEO_API_KEY", "key1")
        _, p1 = get_openmeteo_host("forecast")
        _, p2 = get_openmeteo_host("forecast")
        assert p1 is not p2
        p1["extra"] = "mutated"
        assert "extra" not in p2


class TestUnknownApiRaises:
    def test_unknown_api_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown Open-Meteo API"):
            get_openmeteo_host("not_a_real_api")  # type: ignore[arg-type]
