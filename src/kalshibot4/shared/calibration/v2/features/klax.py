"""Microclimate features for KLAX (Los Angeles International Airport).

KLAX lies on the coastal plain ~2 miles from the Pacific shoreline.  Its
temperature distribution is strongly bimodal:

1. **Marine-layer regime** — a persistent stratocumulus deck capped by the
   subsidence inversion. Surface temperature is suppressed, morning fog is
   common, and the diurnal range is narrow. Characterised by 925 hPa RH > 85%
   and onshore (westerly) flow.

2. **Santa Ana regime** — offshore (N–NE) flow descending from the inland
   plateau. Temperatures spike well above climatology (+10–20°F), humidity
   crashes (RH < 20% at surface), and the marine layer is completely eroded.
   Associated with fire weather. Characterised by 700 hPa offshore flow,
   low RH, and warm 850 hPa temperatures.

3. **Transitional / neither** — typical summer afternoon with partial burn-off.

References
----------
Hughes & Hall (2010) "Local and Large-Scale Controls on the Spatial Variability
    of Temperature in the Los Angeles Basin." Journal of Climate 23, 1348-1368.
Abatzoglou et al. (2013) "The role of teleconnections in extreme California
    droughts." Journal of Climate 26, 6814-6831.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

FEATURES: list[str] = [
    "cloud_cover_low",         # % low cloud (proxies marine layer at 925 hPa)
    "wind_direction_850hpa",   # degrees
    "wind_speed_850hpa",       # m/s
    "relative_humidity_850hpa", # %
    "temperature_850hpa",      # °C
    "wind_direction_10m",      # degrees (surface)
    "relative_humidity_2m",    # % (surface)
]

FEATURE_ORDER: list[str] = [
    "marine_layer_proxy",
    "santa_ana_indicator",
    "onshore_component_surface",
    "sst_gradient_proxy",
]


def marine_layer_proxy(
    cloud_cover_low: np.ndarray,
    relative_humidity_850hpa: np.ndarray,
    wind_direction_850hpa: np.ndarray,
) -> np.ndarray:
    """Marine-layer proxy combining low cloud, 850 hPa RH, and onshore flow.

    Args:
        cloud_cover_low: Low cloud cover in percent [0–100], shape (N,).
        relative_humidity_850hpa: 850 hPa RH in percent [0–100], shape (N,).
        wind_direction_850hpa: 850 hPa wind direction in degrees, shape (N,).

    Returns:
        Marine-layer proxy in [0, 1], shape (N,).
    """
    cloud_frac = np.clip(
        np.asarray(cloud_cover_low, dtype=np.float64) / 100.0, 0.0, 1.0
    )
    rh_frac = np.clip(
        np.asarray(relative_humidity_850hpa, dtype=np.float64) / 100.0, 0.0, 1.0
    )
    # Onshore at 850 hPa for LAX = westerly / south-westerly (210°–300°).
    wd = np.asarray(wind_direction_850hpa, dtype=np.float64) % 360.0
    onshore_850 = ((wd >= 210) & (wd <= 310)).astype(np.float64)
    return cloud_frac * rh_frac * onshore_850


def santa_ana_indicator(
    wind_direction_850hpa: np.ndarray,
    wind_speed_850hpa: np.ndarray,
    relative_humidity_2m: np.ndarray,
    temperature_850hpa: np.ndarray,
) -> np.ndarray:
    """Santa Ana wind indicator.

    Active when 850 hPa flow is from the N–NE (offshore) with warm, dry
    conditions.

    Args:
        wind_direction_850hpa: 850 hPa wind direction in degrees, shape (N,).
        wind_speed_850hpa: 850 hPa wind speed in m/s, shape (N,).
        relative_humidity_2m: 2 m RH in percent, shape (N,).
        temperature_850hpa: 850 hPa temperature in °C, shape (N,).

    Returns:
        Santa-Ana indicator in [0, 1], shape (N,).
    """
    wd = np.asarray(wind_direction_850hpa, dtype=np.float64) % 360.0
    # N–NE offshore sector: 0°–60° or 330°–360°
    offshore = ((wd <= 60.0) | (wd >= 330.0)).astype(np.float64)
    speed = np.clip(np.asarray(wind_speed_850hpa, dtype=np.float64) / 15.0, 0.0, 1.0)
    # Low RH → Santa Ana. Saturates at 20% RH.
    rh = np.asarray(relative_humidity_2m, dtype=np.float64)
    rh_factor = np.clip(1.0 - rh / 40.0, 0.0, 1.0)
    # Warm 850 hPa — above 10°C is unusual for marine air.
    t850 = np.asarray(temperature_850hpa, dtype=np.float64)
    warm_factor = np.clip((t850 - 5.0) / 15.0, 0.0, 1.0)
    return offshore * speed * rh_factor * warm_factor


def onshore_component_surface(wind_direction_10m: np.ndarray) -> np.ndarray:
    """Surface onshore (westerly) component: cos(wind_dir - 270°)."""
    theta = np.deg2rad(np.asarray(wind_direction_10m, dtype=np.float64) - 270.0)
    return np.cos(theta)


def sst_gradient_proxy(
    temperature_850hpa: np.ndarray,
    relative_humidity_850hpa: np.ndarray,
) -> np.ndarray:
    """Proxy for sea-surface temperature gradient effect.

    Cold, moist 850 hPa air with high RH suggests nearby cold SST
    (California Current upwelling). Returns higher values when SST
    influence is likely strong.

    Args:
        temperature_850hpa: 850 hPa temperature in °C, shape (N,).
        relative_humidity_850hpa: 850 hPa RH in percent, shape (N,).

    Returns:
        SST-gradient proxy in [0, 1], shape (N,).
    """
    t850 = np.asarray(temperature_850hpa, dtype=np.float64)
    rh850 = np.asarray(relative_humidity_850hpa, dtype=np.float64)
    cold_factor = np.clip(1.0 - (t850 + 10.0) / 20.0, 0.0, 1.0)
    moist_factor = np.clip(rh850 / 100.0, 0.0, 1.0)
    return cold_factor * moist_factor


DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "marine_layer_proxy": lambda d: marine_layer_proxy(
        d["cloud_cover_low"], d["relative_humidity_850hpa"], d["wind_direction_850hpa"]
    ),
    "santa_ana_indicator": lambda d: santa_ana_indicator(
        d["wind_direction_850hpa"],
        d["wind_speed_850hpa"],
        d["relative_humidity_2m"],
        d["temperature_850hpa"],
    ),
    "onshore_component_surface": lambda d: onshore_component_surface(d["wind_direction_10m"]),
    "sst_gradient_proxy": lambda d: sst_gradient_proxy(
        d["temperature_850hpa"], d["relative_humidity_850hpa"]
    ),
}

# FIX-STAGE2-VAR-FEATURES (PHASE_C1, 2026-05-05): per-station variance-equation
# covariates. KLAX heuristic per Hughes & Hall 2010 + PHASE_A2 §6 (marine-layer
# regime). Marine-layer days have suppressed daytime spread (low cloud caps the
# inversion); Santa-Ana / clear-air days have high tmax variance. Surface RH
# proxies for the marine layer; cloud_cover_low proxies for the stratocumulus
# deck. Both belong on log(sigma).
VAR_FEATURE_ORDER: list[str] = [
    "cloud_cover_low_frac",
    "relative_humidity_2m_frac",
]

VAR_DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "cloud_cover_low_frac": lambda d: np.clip(
        np.asarray(d["cloud_cover_low"], dtype=np.float64) / 100.0, 0.0, 1.0
    ),
    "relative_humidity_2m_frac": lambda d: np.clip(
        np.asarray(d["relative_humidity_2m"], dtype=np.float64) / 100.0, 0.0, 1.0
    ),
}


def build_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Assemble covariate matrix in FEATURE_ORDER from raw Open-Meteo data."""
    cols = [DERIVED[name](feature_data) for name in FEATURE_ORDER]
    return np.column_stack(cols)


def build_var_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Variance-equation covariate matrix (PHASE_C1)."""
    cols = [VAR_DERIVED[name](feature_data) for name in VAR_FEATURE_ORDER]
    return np.column_stack(cols)
