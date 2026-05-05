"""Microclimate features for KMIA (Miami International Airport).

Miami's temperature regime is dominated by:
1. Sea-breeze convergence — onshore flow from the Atlantic (east) meets the
   Gulf coast (west) flow, producing a convergence zone that is often aligned
   with the coast.  When the sea breeze is active it brings cooler, moister
   marine air inland and caps the afternoon temperature.
2. CAPE and convective timing — deep convection, often triggered by sea-breeze
   convergence, produces heavy rainfall that dramatically cools the afternoon
   max via evaporative cooling.
3. Urban heat island modulation at night — the dense urban core of Miami is
   significantly warmer than the surrounding water surfaces, especially on calm
   nights.  This raises the daily minimum temperature.

References
----------
Blanchard & Lopez (1985) "Spatial patterns of convection in south Florida."
    Monthly Weather Review 113, 1282-1298.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

FEATURES: list[str] = [
    "wind_direction_10m",       # degrees
    "wind_speed_10m",           # m/s
    "cape",                     # J/kg
    "precipitation",            # mm/h
    "temperature_2m",           # °C
    "dew_point_2m",             # °C
]

FEATURE_ORDER: list[str] = [
    "onshore_component",
    "cape_norm",
    "convective_cooling",
    "nocturnal_uhi_index",
]


def onshore_component(wind_direction_10m: np.ndarray) -> np.ndarray:
    """Onshore (easterly) component: cos(wind_dir - 90°).

    At Miami, onshore = from the east (Atlantic). Positive = onshore.
    """
    theta = np.deg2rad(np.asarray(wind_direction_10m, dtype=np.float64) - 90.0)
    return np.cos(theta)


def cape_norm(cape: np.ndarray, max_cape: float = 3000.0) -> np.ndarray:
    """Normalise CAPE by representative South Florida maximum (3000 J/kg)."""
    return np.clip(np.asarray(cape, dtype=np.float64) / max_cape, 0.0, 1.0)


def convective_cooling(
    cape: np.ndarray,
    precipitation: np.ndarray,
) -> np.ndarray:
    """Proxy for convective evaporative cooling.

    High CAPE × high precipitation → strong afternoon temperature cap.
    Normalised so that typical extreme event ~ 1.

    Args:
        cape: CAPE in J/kg, shape (N,).
        precipitation: Precipitation in mm/h, shape (N,).

    Returns:
        Cooling proxy in [0, 1], shape (N,).
    """
    cape_arr = np.asarray(cape, dtype=np.float64)
    precip_arr = np.asarray(precipitation, dtype=np.float64)
    raw = (cape_arr / 2000.0) * (precip_arr / 10.0)
    return np.clip(raw, 0.0, 1.0)


def nocturnal_uhi_index(
    temperature_2m: np.ndarray,
    dew_point_2m: np.ndarray,
) -> np.ndarray:
    """Nocturnal UHI proxy: high temperature + low dew point depression.

    Urban surfaces stay warm at night and the low dew-point depression
    (high humidity) in Miami indicates limited radiative cooling.

    Args:
        temperature_2m: 2 m temperature in °C, shape (N,).
        dew_point_2m: 2 m dew point in °C, shape (N,).

    Returns:
        UHI proxy normalised to approximate [0, 1], shape (N,).
    """
    temp = np.asarray(temperature_2m, dtype=np.float64)
    dp = np.asarray(dew_point_2m, dtype=np.float64)
    dew_depression = np.clip(temp - dp, 0.0, 20.0)
    # High temp + low depression → high nocturnal UHI.
    return np.clip(temp / 35.0, 0.0, 1.0) * (1.0 - dew_depression / 20.0)


DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "onshore_component": lambda d: onshore_component(d["wind_direction_10m"]),
    "cape_norm": lambda d: cape_norm(d["cape"]),
    "convective_cooling": lambda d: convective_cooling(d["cape"], d["precipitation"]),
    "nocturnal_uhi_index": lambda d: nocturnal_uhi_index(
        d["temperature_2m"], d["dew_point_2m"]
    ),
}

# FIX-STAGE2-VAR-FEATURES (PHASE_C1): KMIA variance modulators per A2 §6.
# cape_norm: convective regime widens both tmax and tmin spread (uncertain
# evaporative cooling timing). wind_speed_10m: stronger synoptic flow erodes
# UHI and tightens nocturnal spread.
VAR_FEATURE_ORDER: list[str] = [
    "cape_norm",
    "wind_speed_10m",
]

VAR_DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "cape_norm": lambda d: cape_norm(d["cape"]),
    "wind_speed_10m": lambda d: np.asarray(d["wind_speed_10m"], dtype=np.float64),
}


def build_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Assemble covariate matrix in FEATURE_ORDER from raw Open-Meteo data."""
    cols = [DERIVED[name](feature_data) for name in FEATURE_ORDER]
    return np.column_stack(cols)


def build_var_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Variance-equation covariate matrix (PHASE_C1)."""
    cols = [VAR_DERIVED[name](feature_data) for name in VAR_FEATURE_ORDER]
    return np.column_stack(cols)
