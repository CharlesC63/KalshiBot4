"""Microclimate features for KNYC (Central Park, New York City).

KNYC sits in Central Park and exhibits a modest cool-island effect relative
to the surrounding urban fabric.  The primary modulating factors are:

1. Cloud cover — overcast skies suppress daytime heating and reduce the
   night-time cooling deficit, tightening the diurnal amplitude.
2. Near-surface wind speed — stronger winds mix the cool park air with the
   warmer street canyons, eroding the cool-island signature.
3. Downwelling shortwave radiation — drives the afternoon temperature peak
   and interacts non-linearly with cloud cover.
4. 925 hPa wind direction — determines whether maritime air (onshore,
   from the south) or continental air (offshore, from the north/west)
   advects over the city.

The ``uhi_modulation_index`` (UHI = urban heat island) captures the
interaction between cloud cover and wind speed: on calm, clear days the
island is cool; on windy or overcast days it is neutralised.

References
----------
Rizwan et al. (2008) "A review on the generation, determination and
    mitigation of Urban Heat Island." J. Environmental Sciences 20, 120-128.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Open-Meteo variable names required for this station.
# ---------------------------------------------------------------------------

FEATURES: list[str] = [
    "cloud_cover",           # % (0–100)
    "wind_speed_10m",        # m/s
    "shortwave_radiation",   # W/m²
    "wind_direction_850hpa", # degrees (925 hPa proxy; OM uses 850 for GFS)
]

# Ordered list of derived feature names (what appears in the covariate matrix).
FEATURE_ORDER: list[str] = [
    "cloud_cover_frac",
    "wind_speed_10m",
    "shortwave_radiation_norm",
    "uhi_modulation_index",
    "onshore_component",
]


# ---------------------------------------------------------------------------
# Derived feature functions
# ---------------------------------------------------------------------------

def cloud_cover_frac(cloud_cover: np.ndarray) -> np.ndarray:
    """Convert cloud cover [0-100] to fraction [0-1]."""
    return np.clip(np.asarray(cloud_cover, dtype=np.float64) / 100.0, 0.0, 1.0)


def shortwave_radiation_norm(shortwave_radiation: np.ndarray) -> np.ndarray:
    """Normalise shortwave radiation by approximate clear-sky maximum (900 W/m²)."""
    return np.clip(np.asarray(shortwave_radiation, dtype=np.float64) / 900.0, 0.0, 1.0)


def uhi_modulation_index(
    cloud_cover: np.ndarray,
    wind_speed_10m: np.ndarray,
) -> np.ndarray:
    """Urban-heat-island modulation index.

    UHI is suppressed by cloud cover (less solar forcing) and strong winds
    (mechanical mixing).  Index is high (→ 1) when conditions are calm
    and clear, low (→ 0) when cloudy or windy.

    Formula:
        UHI_mod = (1 - cloud_frac) × exp(-wind_speed / 5.0)

    Args:
        cloud_cover: Cloud cover in percent [0–100], shape (N,).
        wind_speed_10m: 10 m wind speed in m/s, shape (N,).

    Returns:
        Modulation index in [0, 1], shape (N,).
    """
    cloud_frac = cloud_cover_frac(cloud_cover)
    wind = np.asarray(wind_speed_10m, dtype=np.float64)
    return (1.0 - cloud_frac) * np.exp(-wind / 5.0)


def onshore_component(wind_direction_850hpa: np.ndarray) -> np.ndarray:
    """Compute the onshore (southerly) wind component for KNYC.

    Onshore flow at NYC is predominantly from the south (180°).
    Returns cos(wind_dir - 180°), so +1 = pure onshore, -1 = pure offshore.

    Args:
        wind_direction_850hpa: Wind direction at 850 hPa in degrees.

    Returns:
        Onshore component in [-1, 1], shape (N,).
    """
    theta = np.deg2rad(np.asarray(wind_direction_850hpa, dtype=np.float64) - 180.0)
    return np.cos(theta)


DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "cloud_cover_frac": lambda d: cloud_cover_frac(d["cloud_cover"]),
    "wind_speed_10m": lambda d: np.asarray(d["wind_speed_10m"], dtype=np.float64),
    "shortwave_radiation_norm": lambda d: shortwave_radiation_norm(d["shortwave_radiation"]),
    "uhi_modulation_index": lambda d: uhi_modulation_index(
        d["cloud_cover"], d["wind_speed_10m"]
    ),
    "onshore_component": lambda d: onshore_component(d["wind_direction_850hpa"]),
}

# FIX-STAGE2-VAR-FEATURES (PHASE_C1, 2026-05-05): per-station variance-equation
# covariates. KNYC heuristic per Allen et al. 2019 RDNGR + UHI literature
# (Founda 2017): cloud cover and wind speed at the target hour modulate
# tmax/tmin spread. Cloudy days have tighter daytime spread; calm clear nights
# have wider tmin spread (radiative-cooling regime).
VAR_FEATURE_ORDER: list[str] = [
    "cloud_cover_frac",
    "wind_speed_10m",
]

VAR_DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "cloud_cover_frac": lambda d: cloud_cover_frac(d["cloud_cover"]),
    "wind_speed_10m": lambda d: np.asarray(d["wind_speed_10m"], dtype=np.float64),
}


def build_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Assemble covariate matrix in FEATURE_ORDER from raw Open-Meteo data.

    Args:
        feature_data: Dict mapping Open-Meteo variable name → array.

    Returns:
        Matrix of shape (N, len(FEATURE_ORDER)).
    """
    cols = [DERIVED[name](feature_data) for name in FEATURE_ORDER]
    return np.column_stack(cols)


def build_var_covariates(feature_data: dict[str, np.ndarray]) -> np.ndarray:
    """Variance-equation covariate matrix (PHASE_C1)."""
    cols = [VAR_DERIVED[name](feature_data) for name in VAR_FEATURE_ORDER]
    return np.column_stack(cols)
