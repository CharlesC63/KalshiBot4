"""Microclimate features for KMDW (Midway Airport, Chicago).

Chicago's lake-breeze is one of the strongest mesoscale boundary-layer
circulations in the continental US.  When thermal contrast is high between
the cool Lake Michigan surface and the warm inland surface, an onshore
(easterly at ~060°–110°) circulation develops, typically between 14–21 UTC
in summer.  KMDW lies ~8 mi south-west of the lake shore and is often on the
cold side of the lake-breeze front.

The ``lake_breeze_probability`` function returns a [0,1] gate that is active
when:
  - 925 hPa wind is from 030°–110° (lake-to-land direction)
  - 925 hPa wind speed is weak (< 15 kt large-scale flow)
  - Valid hour is between 18–21 UTC (peak sea-breeze heating window)
  - land–lake thermal contrast is positive (land warmer than lake)

References
----------
Laird et al. (2001) "Lake Michigan Lake Breezes: Climatology, Local Forcing,
    and Large-Scale Environment." J. Applied Meteorology 40, 409-424.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

FEATURES: list[str] = [
    "wind_direction_925hpa",   # degrees
    "wind_speed_925hpa",       # m/s
    "temperature_2m",          # °C (land)
    "soil_temperature_0cm",    # °C (proxy for lake surface in absence of SST)
]

FEATURE_ORDER: list[str] = [
    "lake_breeze_probability",
    "onshore_wind_component",
    "thermal_contrast",
]


def _wind_in_lake_sector(wind_dir: np.ndarray) -> np.ndarray:
    """Boolean mask: wind from 030°–110° (onshore lake sector)."""
    wd = np.asarray(wind_dir, dtype=np.float64) % 360.0
    return ((wd >= 30.0) & (wd <= 110.0)).astype(np.float64)


def _weak_large_scale_flow(wind_speed_ms: np.ndarray, threshold_ms: float = 7.5) -> np.ndarray:
    """Boolean mask: 925 hPa wind speed below large-scale-flow threshold (~15 kt)."""
    return (np.asarray(wind_speed_ms, dtype=np.float64) < threshold_ms).astype(np.float64)


def lake_breeze_probability(
    wind_dir_925: np.ndarray,
    wind_speed_925: np.ndarray,
    land_lake_thermal_contrast: np.ndarray,
    hour_utc: np.ndarray,
) -> np.ndarray:
    """Lake-breeze gate probability for KMDW.

    Returns a [0,1] continuous probability that a lake breeze is active.
    All four conditions must be met for a high probability:
      - Wind from 030°–110°
      - Weak large-scale flow (< 7.5 m/s at 925 hPa)
      - Valid hour 18–21 UTC
      - Positive land–lake thermal contrast (land warmer)

    Args:
        wind_dir_925: 925 hPa wind direction in degrees, shape (N,).
        wind_speed_925: 925 hPa wind speed in m/s, shape (N,).
        land_lake_thermal_contrast: Land 2m temp minus lake SST in °C, shape (N,).
        hour_utc: UTC hour (0–23), shape (N,).

    Returns:
        Probability in [0, 1], shape (N,).
    """
    direction_gate = _wind_in_lake_sector(wind_dir_925)
    speed_gate = _weak_large_scale_flow(wind_speed_925)
    hour_arr = np.asarray(hour_utc, dtype=np.float64)
    time_gate = ((hour_arr >= 18) & (hour_arr <= 21)).astype(np.float64)
    contrast_arr = np.asarray(land_lake_thermal_contrast, dtype=np.float64)
    thermal_gate = np.clip(contrast_arr / 10.0, 0.0, 1.0)  # saturates at 10°C contrast

    return direction_gate * speed_gate * time_gate * thermal_gate


def onshore_wind_component(wind_dir_925: np.ndarray) -> np.ndarray:
    """Onshore (easterly) wind component: cos(wind_dir - 90°)."""
    theta = np.deg2rad(np.asarray(wind_dir_925, dtype=np.float64) - 90.0)
    return np.cos(theta)


def thermal_contrast(temperature_2m: np.ndarray, soil_temperature_0cm: np.ndarray) -> np.ndarray:
    """Approximate land–lake thermal contrast.

    Uses soil surface temperature as a proxy for the lake surface temperature
    when SST is unavailable.

    Args:
        temperature_2m: 2 m air temperature (°C), shape (N,).
        soil_temperature_0cm: Soil surface temperature (°C), shape (N,).

    Returns:
        Contrast in °C (positive = land warmer), shape (N,).
    """
    return (
        np.asarray(temperature_2m, dtype=np.float64)
        - np.asarray(soil_temperature_0cm, dtype=np.float64)
    )


DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "lake_breeze_probability": lambda d: lake_breeze_probability(
        d["wind_direction_925hpa"],
        d["wind_speed_925hpa"],
        thermal_contrast(d["temperature_2m"], d["soil_temperature_0cm"]),
        d.get("hour_utc", np.zeros(len(d["temperature_2m"]))),
    ),
    "onshore_wind_component": lambda d: onshore_wind_component(d["wind_direction_925hpa"]),
    "thermal_contrast": lambda d: thermal_contrast(d["temperature_2m"], d["soil_temperature_0cm"]),
}

# FIX-STAGE2-VAR-FEATURES (PHASE_C1): KMDW variance modulators per A2 §6.
# wind_speed_925hpa: weak synoptic flow + lake-breeze regime tightens tmax
# spread; strong flow reverts to seasonal sigma. thermal_contrast magnitude
# proxies the lake-temperature differential which drives the diurnal range.
VAR_FEATURE_ORDER: list[str] = [
    "wind_speed_925hpa",
    "thermal_contrast",
]

VAR_DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "wind_speed_925hpa": lambda d: np.asarray(d["wind_speed_925hpa"], dtype=np.float64),
    "thermal_contrast": lambda d: thermal_contrast(d["temperature_2m"], d["soil_temperature_0cm"]),
}


def build_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Assemble covariate matrix in FEATURE_ORDER from raw Open-Meteo data."""
    cols = [DERIVED[name](feature_data) for name in FEATURE_ORDER]
    return np.column_stack(cols)


def build_var_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Variance-equation covariate matrix (PHASE_C1)."""
    cols = [VAR_DERIVED[name](feature_data) for name in VAR_FEATURE_ORDER]
    return np.column_stack(cols)
