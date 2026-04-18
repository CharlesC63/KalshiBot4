"""Feature registry for station-specific microclimate covariates.

Each station module exports:
    FEATURES       : List[str]  — Open-Meteo variable names to request
    FEATURE_ORDER  : List[str]  — ordered derived covariate names
    DERIVED        : Dict[str, Callable] — derived feature functions
    build_covariates(data) -> np.ndarray  — full covariate matrix builder

The "default" fallback returns no extra features (seasonal-only EMOS).
The five overlap-city stations have bespoke feature modules.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Station → module mapping.
_REGISTRY: dict[str, str] = {
    "knyc": "kalshibot4.shared.calibration.v2.features.knyc",
    "kmdw": "kalshibot4.shared.calibration.v2.features.kmdw",
    "kmia": "kalshibot4.shared.calibration.v2.features.kmia",
    "klax": "kalshibot4.shared.calibration.v2.features.klax",
    "kden": "kalshibot4.shared.calibration.v2.features.kden",
}


def get_feature_module(station: str) -> Any:
    """Return the feature module for a station, or ``None`` for seasonal-only.

    Args:
        station: ICAO station identifier (case-insensitive).

    Returns:
        Module with FEATURES / FEATURE_ORDER / DERIVED / build_covariates,
        or ``None`` if no bespoke module exists (seasonal-only fallback).
    """
    import importlib

    key = station.lower()
    module_path = _REGISTRY.get(key)
    if module_path is None:
        return None
    return importlib.import_module(module_path)


def get_feature_names(station: str) -> list[str]:
    """Return the ordered derived covariate names for a station.

    Returns an empty list for seasonal-only (default) stations.
    """
    mod = get_feature_module(station)
    if mod is None:
        return []
    return list(mod.FEATURE_ORDER)


def get_open_meteo_variables(station: str) -> list[str]:
    """Return Open-Meteo variable names to request for a station."""
    mod = get_feature_module(station)
    if mod is None:
        return []
    return list(mod.FEATURES)


def build_station_covariates(
    station: str,
    feature_data: dict[str, np.ndarray],
) -> np.ndarray | None:
    """Build the extra covariate matrix for a station.

    Args:
        station: ICAO identifier.
        feature_data: Dict mapping Open-Meteo variable name → numpy array.

    Returns:
        Covariate matrix of shape (N, K), or ``None`` for seasonal-only.
    """
    mod = get_feature_module(station)
    if mod is None:
        return None
    return mod.build_covariates(feature_data)


OVERLAP_CITIES: list[str] = sorted(_REGISTRY.keys())
