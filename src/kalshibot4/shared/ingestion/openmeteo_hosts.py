"""Open-Meteo host routing: free vs. Pro per-API subdomains.

Open-Meteo's Pro tier uses **per-API** customer subdomains, not a single
super-host. PR #40 (catalog, §1.4 / §5.1) verified the mapping from docs:

    Forecast             → customer-api.open-meteo.com/v1/forecast
    Ensemble             → customer-ensemble-api.open-meteo.com/v1/ensemble
    Historical (Archive) → customer-archive-api.open-meteo.com/v1/archive
    Historical Forecast  → customer-historical-forecast-api.open-meteo.com/v1/forecast
    Marine               → customer-marine-api.open-meteo.com/v1/marine
    Air-Quality          → customer-air-quality-api.open-meteo.com/v1/air-quality
    Flood                → customer-flood-api.open-meteo.com/v1/flood

Auth is via an ``apikey=<key>`` query parameter. The key lives in
``OPEN_METEO_API_KEY`` (typically sourced from ``.env.local`` — never
committed).

This module is **pure config**: it performs no network I/O. When the env
var is unset, callers get back the free-tier host and an empty params
dict, preserving today's behavior byte-for-byte.
"""

from __future__ import annotations

import os
from typing import Literal

OpenMeteoApi = Literal[
    "forecast",
    "ensemble",
    "archive",
    "historical_forecast",
    "marine",
    "air_quality",
    "flood",
]

# Free-tier hosts. See https://open-meteo.com/en/docs for each endpoint.
_FREE_HOSTS: dict[str, str] = {
    # https://open-meteo.com/en/docs
    "forecast": "https://api.open-meteo.com/v1/forecast",
    # https://open-meteo.com/en/docs/ensemble-api
    "ensemble": "https://ensemble-api.open-meteo.com/v1/ensemble",
    # https://open-meteo.com/en/docs/historical-weather-api
    "archive": "https://archive-api.open-meteo.com/v1/archive",
    # https://open-meteo.com/en/docs/historical-forecast-api
    "historical_forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    # https://open-meteo.com/en/docs/marine-weather-api
    "marine": "https://marine-api.open-meteo.com/v1/marine",
    # https://open-meteo.com/en/docs/air-quality-api
    "air_quality": "https://air-quality-api.open-meteo.com/v1/air-quality",
    # https://open-meteo.com/en/docs/flood-api
    "flood": "https://flood-api.open-meteo.com/v1/flood",
}

# Pro per-API hosts. See https://open-meteo.com/en/pricing — every API gets
# its own ``customer-<api>-api.open-meteo.com`` (or ``customer-api`` for the
# flagship Forecast endpoint). Confirmed in PR #40 catalog §1.4 / §5.1.
_PRO_HOSTS: dict[str, str] = {
    # https://open-meteo.com/en/docs (Pro)
    "forecast": "https://customer-api.open-meteo.com/v1/forecast",
    # https://open-meteo.com/en/docs/ensemble-api (Pro)
    "ensemble": "https://customer-ensemble-api.open-meteo.com/v1/ensemble",
    # https://open-meteo.com/en/docs/historical-weather-api (Pro)
    "archive": "https://customer-archive-api.open-meteo.com/v1/archive",
    # https://open-meteo.com/en/docs/historical-forecast-api (Pro)
    "historical_forecast": (
        "https://customer-historical-forecast-api.open-meteo.com/v1/forecast"
    ),
    # https://open-meteo.com/en/docs/marine-weather-api (Pro)
    "marine": "https://customer-marine-api.open-meteo.com/v1/marine",
    # https://open-meteo.com/en/docs/air-quality-api (Pro)
    "air_quality": "https://customer-air-quality-api.open-meteo.com/v1/air-quality",
    # https://open-meteo.com/en/docs/flood-api (Pro)
    "flood": "https://customer-flood-api.open-meteo.com/v1/flood",
}

SUPPORTED_APIS: tuple[str, ...] = tuple(_FREE_HOSTS.keys())


def get_openmeteo_host(
    api: OpenMeteoApi, api_key: str | None = None
) -> tuple[str, dict[str, str]]:
    """Return ``(base_url, extra_query_params)`` for an Open-Meteo endpoint.

    Resolution order for the API key:

    1. The explicit ``api_key`` argument, if provided and non-empty.
    2. The ``OPEN_METEO_API_KEY`` environment variable, if set and non-empty.

    When a key is resolved, the Pro per-API host is returned alongside
    ``{"apikey": <key>}``. Otherwise the free host is returned with an
    empty params dict.

    Args:
        api: One of the seven supported Open-Meteo APIs.
        api_key: Optional explicit key, e.g. ``settings.OPEN_METEO_API_KEY``.
            Overrides the env var when non-empty.

    Returns:
        A two-tuple of (base URL, extra query params). The extra params
        dict is always a fresh copy so callers may mutate it freely.

    Raises:
        ValueError: if ``api`` is not a recognized endpoint.
    """
    if api not in _FREE_HOSTS:
        raise ValueError(
            f"Unknown Open-Meteo API {api!r}; expected one of {SUPPORTED_APIS}"
        )

    key = (api_key or os.environ.get("OPEN_METEO_API_KEY", "") or "").strip()
    if key:
        return _PRO_HOSTS[api], {"apikey": key}
    return _FREE_HOSTS[api], {}


__all__ = ["OpenMeteoApi", "SUPPORTED_APIS", "get_openmeteo_host"]
