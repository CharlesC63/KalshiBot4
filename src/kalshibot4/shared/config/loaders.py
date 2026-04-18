"""YAML config loaders for stations.yaml and markets.yaml.

Uses `importlib.resources` so config files resolve correctly whether installed
as a wheel, run from source, or packaged in a Lambda zip.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Any

import yaml


def _load_yaml(filename: str) -> dict[str, Any]:
    pkg = resources.files("kalshibot4.shared.config")
    with (pkg / filename).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def load_stations() -> dict[str, dict[str, Any]]:
    """Return {station_code: {lat, lon, nws_grid, ticker_prefix, ...}} from stations.yaml."""
    return _load_yaml("stations.yaml").get("stations", {})


@lru_cache(maxsize=1)
def load_markets() -> dict[str, Any]:
    """Return the raw markets.yaml contents."""
    return _load_yaml("markets.yaml")
