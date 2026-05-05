"""Microclimate features for KDEN (Denver International Airport).

KDEN sits at 5,430 ft MSL on the high plains 25 miles NE of Denver, at the
foot of the Rocky Mountain Front Range.  Its temperature distribution is
strongly regime-dependent:

1. **Downslope (Chinook) regime** — west-to-south-west 700 hPa flow
   descends the Front Range, compressing adiabatically (+10–25°F above
   climatology).  The ``downslope_index`` quantifies this.

2. **Upslope (cold surge) regime** — east-to-south-east 700 hPa flow drives
   cold, moist air up the Front Range from the Great Plains, capping
   temperatures and producing cloud/precip.  The ``upslope_index``
   quantifies this.

3. **Denver Cyclonic Vorticity Zone (DCVZ)** — a mesoscale convergence
   triggered by the interaction of the mountain-plains solenoid and
   differential boundary-layer heating.  Associated with afternoon
   thunderstorm initiation.

References
----------
Markowski & Richardson (2010) *Mesoscale Meteorology in Midlatitudes*,
    Chapter 14 (mesoscale mountain flow).
Szoke et al. (1984) "DCVZ: an important mesoscale convergence zone on the
    Colorado plains." Monthly Weather Review 112, 1726–1739.
Allen (2019) "Prediction of Hourly Temperature at Mountain Sites Using an
    Analog Approach." PhD dissertation, University of Colorado.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# NOTE on boundary_layer_height (BLH):
# Open-Meteo's BLH archive has a contiguous data gap from 2024-04-19 through
# 2024-09-01 (136/366 days NaN in our 1yr overlap-5 backfill). Any fold that
# touches a NaN day triggers seasonal-only fallback in _slice_feature_data,
# which cost KDEN its microclimate signal in PROVISIONAL_v0.5 (v0.3 parity
# rather than genuine Stage 2). Until we have a clean >1yr BLH archive (or an
# honest DOY-climatology imputer), drop BLH from the feature set. The
# ``mixing_height_norm`` helper is retained below for restoration later.
FEATURES: list[str] = [
    "wind_direction_700hpa",   # degrees
    "wind_speed_700hpa",       # m/s
    "temperature_700hpa",      # °C
    "temperature_850hpa",      # °C
    "relative_humidity_850hpa", # %
]

FEATURE_ORDER: list[str] = [
    "downslope_index",
    "upslope_index",
    "dcvz_proxy",
    "700_850_lapse_rate",
]


def downslope_index(
    wind_direction_700hpa: np.ndarray,
    wind_speed_700hpa: np.ndarray,
) -> np.ndarray:
    """Chinook/downslope index for KDEN.

    Quantifies the component of 700 hPa flow from the west–south-west
    (optimal downslope direction for KDEN = 270°).

    Formula:
        downslope = wind_speed × max(0, cos(wind_dir - 270°))

    This is zero when flow is not from the west and increases linearly
    with both westerly-ness and speed.

    Args:
        wind_direction_700hpa: 700 hPa wind direction in degrees, shape (N,).
        wind_speed_700hpa: 700 hPa wind speed in m/s, shape (N,).

    Returns:
        Downslope index (m/s), shape (N,).
    """
    wd = np.asarray(wind_direction_700hpa, dtype=np.float64)
    ws = np.asarray(wind_speed_700hpa, dtype=np.float64)
    theta = np.deg2rad(wd - 270.0)
    component = np.maximum(0.0, np.cos(theta))
    return ws * component


def upslope_index(
    wind_direction_700hpa: np.ndarray,
    wind_speed_700hpa: np.ndarray,
) -> np.ndarray:
    """Upslope/cold-surge index for KDEN.

    E–SE flow drives cold air up the Front Range (optimal upslope = 120°).

    Args:
        wind_direction_700hpa: 700 hPa wind direction in degrees, shape (N,).
        wind_speed_700hpa: 700 hPa wind speed in m/s, shape (N,).

    Returns:
        Upslope index (m/s), shape (N,).
    """
    wd = np.asarray(wind_direction_700hpa, dtype=np.float64)
    ws = np.asarray(wind_speed_700hpa, dtype=np.float64)
    theta = np.deg2rad(wd - 120.0)
    component = np.maximum(0.0, np.cos(theta))
    return ws * component


def mixing_height_norm(
    boundary_layer_height: np.ndarray,
    max_height: float = 4000.0,
) -> np.ndarray:
    """Normalise boundary-layer mixing height to [0, 1].

    Args:
        boundary_layer_height: BLH in metres, shape (N,).
        max_height: Saturation height (representative Denver summer max).

    Returns:
        Normalised height in [0, 1], shape (N,).
    """
    return np.clip(
        np.asarray(boundary_layer_height, dtype=np.float64) / max_height, 0.0, 1.0
    )


def dcvz_proxy(
    wind_direction_700hpa: np.ndarray,
    wind_speed_700hpa: np.ndarray,
    relative_humidity_850hpa: np.ndarray,
) -> np.ndarray:
    """Denver Cyclonic Vorticity Zone convergence proxy.

    The DCVZ is associated with:
    - Weak to moderate 700 hPa wind shear (southerly 700 hPa flow)
    - Moist boundary layer at 850 hPa (high RH)
    - Combined indicator: (southerly_factor) × rh_factor

    Args:
        wind_direction_700hpa: 700 hPa wind direction in degrees, shape (N,).
        wind_speed_700hpa: 700 hPa wind speed in m/s, shape (N,).
        relative_humidity_850hpa: 850 hPa RH in percent, shape (N,).

    Returns:
        DCVZ convergence proxy in [0, 1], shape (N,).
    """
    wd = np.asarray(wind_direction_700hpa, dtype=np.float64)
    ws = np.asarray(wind_speed_700hpa, dtype=np.float64)
    # Southerly 700 hPa component (180° = due south).
    theta = np.deg2rad(wd - 180.0)
    southerly = np.clip(np.cos(theta), 0.0, 1.0)
    # Moderate wind: DCVZ weakens in strong flow.
    speed_factor = np.clip(1.0 - ws / 20.0, 0.0, 1.0)
    rh850 = np.clip(
        np.asarray(relative_humidity_850hpa, dtype=np.float64) / 100.0, 0.0, 1.0
    )
    return southerly * speed_factor * rh850


def lapse_rate_700_850(
    temperature_700hpa: np.ndarray,
    temperature_850hpa: np.ndarray,
    dz_m: float = 1500.0,
) -> np.ndarray:
    """700–850 hPa lapse rate (°C / km).

    Positive = stable, negative = unstable (superadiabatic).

    Args:
        temperature_700hpa: 700 hPa temperature in °C, shape (N,).
        temperature_850hpa: 850 hPa temperature in °C, shape (N,).
        dz_m: Layer thickness in metres (approx 1500 m between levels).

    Returns:
        Lapse rate in °C/km, shape (N,).
    """
    t700 = np.asarray(temperature_700hpa, dtype=np.float64)
    t850 = np.asarray(temperature_850hpa, dtype=np.float64)
    # lapse rate = -(dT/dz) in °C/km; 850→700 hPa is ≈ +1500 m.
    return -(t700 - t850) / (dz_m / 1000.0)


DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "downslope_index": lambda d: downslope_index(
        d["wind_direction_700hpa"], d["wind_speed_700hpa"]
    ),
    "upslope_index": lambda d: upslope_index(
        d["wind_direction_700hpa"], d["wind_speed_700hpa"]
    ),
    # ``mixing_height_norm`` temporarily removed pending BLH data-gap fix.
    # "mixing_height_norm": lambda d: mixing_height_norm(d["boundary_layer_height"]),
    "dcvz_proxy": lambda d: dcvz_proxy(
        d["wind_direction_700hpa"],
        d["wind_speed_700hpa"],
        d["relative_humidity_850hpa"],
    ),
    "700_850_lapse_rate": lambda d: lapse_rate_700_850(
        d["temperature_700hpa"], d["temperature_850hpa"]
    ),
}

# FIX-STAGE2-VAR-FEATURES (PHASE_C1, 2026-05-05): per-station variance-equation
# covariates. KDEN heuristic per Allen 2019 + PHASE_A2 §6 (downslope/nocturnal
# stable BL regime). Strong 700hPa flow (downslope events) widens tmax spread
# significantly; lapse rate flips the variance regime — stable layers cap
# afternoon mixing and tighten tmax. Both belong on log(sigma).
VAR_FEATURE_ORDER: list[str] = [
    "wind_speed_700hpa",
    "700_850_lapse_rate",
]

VAR_DERIVED: dict[str, Callable[..., np.ndarray]] = {
    "wind_speed_700hpa": lambda d: np.asarray(
        d["wind_speed_700hpa"], dtype=np.float64
    ),
    "700_850_lapse_rate": lambda d: lapse_rate_700_850(
        d["temperature_700hpa"], d["temperature_850hpa"]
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
