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


# FIX-STAGE2-JOINT-EN (2026-05-04): suffix used in ``feature_data`` to mark
# hour-specific values that should be substituted into a *parallel* covariate
# build (joint-pool schema). When any key in ``feature_data`` ends with this
# suffix, ``build_station_covariates`` builds the covariate matrix twice
# — once with daily-mean values, once with hourly-substituted values —
# and concatenates them column-wise into an ``(N, 2K)`` matrix. The
# elastic-net penalty in :mod:`...seasonal` then weights / sparsifies the
# redundant pair. See council synthesis 2026-05-04.
_JOINT_HOUR_SUFFIX: str = "__h"


def _has_joint_hour_keys(feature_data: dict[str, np.ndarray]) -> bool:
    """Return True if ``feature_data`` carries any hourly-substitute keys."""
    return any(k.endswith(_JOINT_HOUR_SUFFIX) for k in feature_data.keys())


def _hourly_substituted_view(
    feature_data: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Return a copy of ``feature_data`` where each ``{var}__h`` value has
    replaced the corresponding ``{var}`` entry. Variables without an ``__h``
    sibling are passed through unchanged. ``hour_utc`` (if present) is
    preserved on the substituted view.
    """
    out: dict[str, np.ndarray] = {}
    for k, v in feature_data.items():
        if k.endswith(_JOINT_HOUR_SUFFIX):
            continue
        hk = f"{k}{_JOINT_HOUR_SUFFIX}"
        if hk in feature_data:
            out[k] = feature_data[hk]
        else:
            out[k] = v
    return out


def build_station_covariates(
    station: str,
    feature_data: dict[str, np.ndarray],
) -> np.ndarray | None:
    """Build the extra covariate matrix for a station.

    Args:
        station: ICAO identifier.
        feature_data: Dict mapping Open-Meteo variable name → numpy array.
            FIX-STAGE2-JOINT-EN: when keys ending in ``__h`` are present,
            the matrix is doubled in width (daily-mean block then
            hourly-substituted block) so the EMOS regressor can weight
            both jointly under elastic-net regularisation.

    Returns:
        Covariate matrix of shape ``(N, K)`` (legacy daily-only mode)
        or ``(N, 2K)`` (joint-pool mode), or ``None`` for seasonal-only.
    """
    mod = get_feature_module(station)
    if mod is None:
        return None
    daily_view = {k: v for k, v in feature_data.items()
                  if not k.endswith(_JOINT_HOUR_SUFFIX)}
    daily_block = mod.build_covariates(daily_view)
    if not _has_joint_hour_keys(feature_data):
        return daily_block
    hourly_view = _hourly_substituted_view(feature_data)
    hourly_block = mod.build_covariates(hourly_view)
    return np.column_stack([daily_block, hourly_block])


def get_joint_feature_names(station: str) -> list[str]:
    """Return the doubled covariate names used in joint-pool mode.

    Each base name ``X`` becomes two columns: ``X_d`` (daily mean) then
    ``X_h`` (hourly slice). Returns the legacy single list for
    seasonal-only stations.
    """
    base = get_feature_names(station)
    if not base:
        return []
    return [f"{n}_d" for n in base] + [f"{n}_h" for n in base]


OVERLAP_CITIES: list[str] = sorted(_REGISTRY.keys())
