"""Stage 3: Regime-dependent EMOS.

Detects the current large-scale atmospheric regime for select stations
(KDEN, KLAX, KMDW) and dispatches to a separate :class:`EMOSParamsV2`
fitted specifically for that regime.  Stations without a regime classifier
receive ``None`` and are handled by the microclimate (Stage 2) path.

References
----------
Messner et al. (2017) "Heteroscedastic Censored and Truncated Regression
    with crch." The R Journal 8, 173–181.
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from kalshibot4.shared.calibration.v2.microclimate import fit_microclimate
from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig
from kalshibot4.shared.metrics.prometheus import EMOS_STAGE_FALLBACK_TOTAL
from kalshibot4.shared.models import EMOSParamsV2

# ---------------------------------------------------------------------------
# Regime classifier
# ---------------------------------------------------------------------------

_KDEN_DOWNSLOPE_SPEED_MS = 7.5   # ~15 kt
_KLAX_ML_RH_THRESHOLD = 85.0     # %
_KMDW_LAKE_BREEZE_THRESHOLD = 0.5
_KMDW_OFFSHORE_THRESHOLD = 0.1

# FIX-STAGE2-REGIME-C2 (PHASE_C2, 2026-05-05): per-target gates added per
# PHASE_B_synthesis_and_roadmap.md §3. KNYC sea-breeze, KMIA convective.
_KNYC_ONSHORE_DIR_MIN = 90.0     # 850 hPa onshore sector lower bound
_KNYC_ONSHORE_DIR_MAX = 270.0    # 850 hPa onshore sector upper bound
_KMIA_ONSHORE_DIR_MIN = 45.0     # 10 m onshore sector lower bound (Atlantic)
_KMIA_ONSHORE_DIR_MAX = 135.0    # 10 m onshore sector upper bound
_KMIA_CONVECTIVE_CAPE_THRESHOLD_J_KG = 1500.0  # KMIA/min convective gate


def detect_regime(station: str, metar_state: dict) -> str | None:
    """Classify the current atmospheric regime for a station.

    Args:
        station: ICAO station identifier (case-insensitive).
        metar_state: Dict of atmospheric variables at a single time step.
            Expected keys vary by station (see per-station docstrings below).

    Returns:
        Regime string or ``None`` if the station has no regime classifier.

    KDEN regimes
    ------------
    - ``"downslope"`` — 700 hPa flow from W–SW (235°–305°) with speed > 15 kt.
    - ``"upslope"``  — 700 hPa flow from E–SE (75°–145°).
    - ``"quiescent"`` — all other conditions.

    KLAX regimes
    ------------
    - ``"marine_layer"`` — 925 hPa (proxied by 850 hPa) RH > 85% + onshore.
    - ``"santa_ana"``    — offshore N–NE 850 hPa + low surface RH.
    - ``"neither"``      — transition.

    KMDW regimes
    ------------
    - ``"lake_breeze"`` — lake-breeze gate > 0.5.
    - ``"offshore"``    — lake-breeze gate < 0.1.
    - ``"mixed"``       — intermediate.
    """
    key = station.lower()

    if key == "kden":
        return _detect_kden(metar_state)
    if key == "klax":
        return _detect_klax(metar_state)
    if key == "kmdw":
        return _detect_kmdw(metar_state)
    # FIX-STAGE2-REGIME-C2 (PHASE_C2): KNYC + KMIA classifiers.
    # These use ``target`` from metar_state when present so callers can
    # gate on different signals for max vs min (e.g. KMIA/min uses cape).
    if key == "knyc":
        return _detect_knyc(metar_state)
    if key == "kmia":
        return _detect_kmia(metar_state)
    return None


def _detect_kden(state: dict) -> str:
    wd = float(state.get("wind_direction_700hpa", 0.0))
    ws = float(state.get("wind_speed_700hpa", 0.0))
    # Downslope: W–SW sector (235°–305°) with speed > threshold.
    wd_mod = wd % 360.0
    in_downslope_sector = 235.0 <= wd_mod <= 305.0
    in_upslope_sector = 75.0 <= wd_mod <= 145.0
    if in_downslope_sector and ws > _KDEN_DOWNSLOPE_SPEED_MS:
        return "downslope"
    if in_upslope_sector:
        return "upslope"
    return "quiescent"


def _detect_klax(state: dict) -> str:
    rh850 = float(state.get("relative_humidity_850hpa", 50.0))
    wd850 = float(state.get("wind_direction_850hpa", 270.0)) % 360.0
    rh2m = float(state.get("relative_humidity_2m", 60.0))
    ws850 = float(state.get("wind_speed_850hpa", 0.0))

    # Onshore at 850 hPa: 210°–310°.
    onshore_850 = 210.0 <= wd850 <= 310.0
    # Offshore: 0°–60° or 330°–360°.
    offshore_850 = wd850 <= 60.0 or wd850 >= 330.0

    if rh850 >= _KLAX_ML_RH_THRESHOLD and onshore_850:
        return "marine_layer"
    if offshore_850 and rh2m < 30.0 and ws850 > 5.0:
        return "santa_ana"
    return "neither"


def _detect_knyc(state: dict) -> str:
    """KNYC sea-breeze gate (PHASE_C2, primary fix for KNYC/max -7.04%).

    Sea-breeze regime mixing is the most likely failure for KNYC/max in the
    sigma_fix table.  We split on 850 hPa wind direction at the target hour
    (h19 UTC for tmax, h09 UTC for tmin):

    - ``"onshore"``  — wind from 90°–270° (S–SSW maritime air)
    - ``"offshore"`` — otherwise (continental N–W flow)

    See PHASE_B_synthesis_and_roadmap.md §3.
    """
    wd850 = float(state.get("wind_direction_850hpa", 270.0)) % 360.0
    if _KNYC_ONSHORE_DIR_MIN <= wd850 <= _KNYC_ONSHORE_DIR_MAX:
        return "onshore"
    return "offshore"


def _detect_kmia(state: dict) -> str:
    """KMIA gate (PHASE_C2, target-aware).

    For KMIA/max: gate on Atlantic onshore vs offshore at 10 m (45°–135°).
    For KMIA/min: gate on previous-day CAPE (>1500 J/kg => convective regime
      where evaporatively-cooled outflow widens the early-morning low spread).

    The classifier reads ``target`` from ``state`` (added by the caller).
    Default behaviour (no target key) uses the wind-direction split.
    """
    target = str(state.get("target", "max")).lower()

    if target == "min":
        # KMIA/min convective gate. Caller should pass prev-day cape_max in
        # ``cape``; if absent, fall back to the same-day value.
        cape = float(state.get("cape", 0.0))
        if cape > _KMIA_CONVECTIVE_CAPE_THRESHOLD_J_KG:
            return "convective"
        return "quiescent"

    # tmax (default): sea-breeze gate on 10 m wind direction.
    wd10 = float(state.get("wind_direction_10m", 0.0)) % 360.0
    if _KMIA_ONSHORE_DIR_MIN <= wd10 <= _KMIA_ONSHORE_DIR_MAX:
        return "onshore"
    return "offshore"


def _detect_kmdw(state: dict) -> str:
    from kalshibot4.shared.calibration.v2.features.kmdw import lake_breeze_probability

    wd925 = np.array([float(state.get("wind_direction_925hpa", 270.0))])
    ws925 = np.array([float(state.get("wind_speed_925hpa", 0.0))])
    t2m = np.array([float(state.get("temperature_2m", 20.0))])
    soil = np.array([float(state.get("soil_temperature_0cm", 15.0))])
    hour = np.array([float(state.get("hour_utc", 0.0))])

    from kalshibot4.shared.calibration.v2.features.kmdw import thermal_contrast
    contrast = thermal_contrast(t2m, soil)
    gate = float(lake_breeze_probability(wd925, ws925, contrast, hour)[0])

    if gate >= _KMDW_LAKE_BREEZE_THRESHOLD:
        return "lake_breeze"
    if gate < _KMDW_OFFSHORE_THRESHOLD:
        return "offshore"
    return "mixed"


# ---------------------------------------------------------------------------
# Vectorised regime labelling for fit-time use
# ---------------------------------------------------------------------------


def compute_regime_labels(
    station: str,
    target: str,
    feature_data: dict[str, np.ndarray] | None,
) -> np.ndarray | None:
    """Return a length-N array of regime labels for an entire training window.

    Iterates :func:`detect_regime` row-by-row using ``feature_data`` so the
    classifier semantics stay identical to the predict-time path.  Returns
    ``None`` when:

    - the station has no classifier (returns ``None`` from ``detect_regime``);
    - or ``feature_data`` is ``None`` / missing required keys.

    PHASE_C2 (2026-05-05): used by the regime-gated backtest path to drive
    :func:`fit_per_regime`.

    Args:
        station: ICAO identifier (case-insensitive).
        target: "max" or "min" (passed through to per-target classifiers).
        feature_data: Dict of Open-Meteo arrays, all length N.

    Returns:
        ``np.ndarray`` of dtype ``object`` (str), shape (N,), or ``None``.
    """
    if feature_data is None:
        return None

    # Probe with the first row to discover whether the station has a classifier.
    n = next(iter(feature_data.values())).shape[0]
    if n == 0:
        return None
    probe_state = {k: float(v[0]) for k, v in feature_data.items()}
    probe_state["target"] = target
    probe = detect_regime(station, probe_state)
    if probe is None:
        return None

    labels = np.empty(n, dtype=object)
    for i in range(n):
        state = {k: float(v[i]) for k, v in feature_data.items()}
        state["target"] = target
        lbl = detect_regime(station, state)
        labels[i] = lbl if lbl is not None else "_pooled"
    return labels


def regime_split_is_viable(
    labels: np.ndarray,
    min_minority_fraction: float = 0.40,
    min_minority_count: int = 30,
) -> bool:
    """Return True iff the smallest non-pooled regime is large enough to fit.

    Implements the PHASE_B §3 guard: only split when minority ≥ 40 % AND
    >= 30 samples.  When False, callers should fall back to a single pooled
    fit (regime=None) and skip ``fit_per_regime``.

    PHASE_C2 (2026-05-05).
    """
    if labels is None or len(labels) == 0:
        return False
    real = labels[labels != "_pooled"]
    if len(real) == 0:
        return False
    unique, counts = np.unique(real, return_counts=True)
    if len(unique) < 2:
        return False
    minority = counts.min()
    if minority < min_minority_count:
        return False
    if minority / len(real) < min_minority_fraction:
        return False
    return True


# ---------------------------------------------------------------------------
# Per-regime fitting / prediction
# ---------------------------------------------------------------------------

# Minimum samples per regime fold (must be ≥ seasonal MIN).
_MIN_REGIME_SAMPLES = 50


def fit_per_regime(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    doy: np.ndarray,
    observations: np.ndarray,
    regime_labels: np.ndarray,
    station: str,
    target: str = "",
    fitted_date: str = "",
    feature_data: dict[str, np.ndarray] | None = None,
    config: SeasonalEMOSConfig | None = None,
) -> dict[str, EMOSParamsV2]:
    """Fit separate Stage 2 models for each unique regime label.

    Regimes with fewer than ``_MIN_REGIME_SAMPLES`` samples fall back to the
    pooled (all-data) microclimate fit.

    Args:
        ensemble_mean: Shape (N,).
        ensemble_std: Shape (N,).
        doy: Day-of-year, shape (N,).
        observations: Shape (N,).
        regime_labels: String label per sample, shape (N,).
        station: ICAO station identifier.
        target: "max" or "min".
        fitted_date: ISO date string.
        feature_data: Optional dict of extra covariates (same N rows).
        config: Optional fit config.

    Returns:
        Dict mapping regime name → :class:`EMOSParamsV2`.
    """
    labels = np.asarray(regime_labels)
    unique_regimes = sorted(set(labels))

    # Pooled fallback model.
    pooled = fit_microclimate(
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
        doy=doy,
        observations=observations,
        station=station,
        feature_data=feature_data,
        target=target,
        fitted_date=fitted_date,
        config=config,
    )

    result: dict[str, EMOSParamsV2] = {}

    for regime in unique_regimes:
        mask = labels == regime
        n = int(mask.sum())
        if n < _MIN_REGIME_SAMPLES:
            logger.warning(
                "Regime '{}' for {}/{} has only {} samples (< {}); "
                "using pooled model.",
                regime, station, target, n, _MIN_REGIME_SAMPLES,
            )
            # Surface the Stage 3 -> pooled fallback as a Prometheus counter.
            # See issue #5.
            EMOS_STAGE_FALLBACK_TOTAL.labels(
                station=station,
                target=target,
                **{"from": "stage3", "to": "pooled"},
            ).inc()
            params = pooled
            params.regime = regime
            params.fallback_from = "stage3->pooled"
            result[regime] = params
            continue

        fd_regime: dict[str, np.ndarray] | None = None
        if feature_data is not None:
            fd_regime = {k: v[mask] for k, v in feature_data.items()}

        try:
            params = fit_microclimate(
                ensemble_mean=ensemble_mean[mask],
                ensemble_std=ensemble_std[mask],
                doy=doy[mask],
                observations=observations[mask],
                station=station,
                feature_data=fd_regime,
                target=target,
                fitted_date=fitted_date,
                config=config,
            )
            params.regime = regime
        except ValueError as exc:
            logger.warning(
                "fit_per_regime failed for regime '{}': {}; using pooled.", regime, exc
            )
            # Per-regime fit raised -> fall back to the pooled estimator.
            EMOS_STAGE_FALLBACK_TOTAL.labels(
                station=station,
                target=target,
                **{"from": "stage3", "to": "pooled"},
            ).inc()
            params = pooled
            params.regime = regime
            params.fallback_from = "stage3->pooled"

        result[regime] = params

    # Always include a "pooled" fallback entry.
    result["_pooled"] = pooled

    return result


def predict_per_regime(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    metar_state: dict,
    params_by_regime: dict[str, EMOSParamsV2],
    station: str,
    feature_data: dict[str, np.ndarray] | None = None,
) -> tuple[float, float, str]:
    """Dispatch to the appropriate per-regime model at predict time.

    Args:
        ensemble_mean: Grand-ensemble mean.
        ensemble_std: Grand-ensemble std.
        doy: Day-of-year.
        metar_state: Current atmospheric state dict (for regime detection).
        params_by_regime: Output of :func:`fit_per_regime`.
        station: ICAO identifier.
        feature_data: Optional microclimate covariates (1,) arrays.

    Returns:
        Tuple (mu_cal, sigma_cal, regime_used).
    """
    from kalshibot4.shared.calibration.v2.microclimate import predict_microclimate

    regime = detect_regime(station, metar_state)
    params = params_by_regime.get(regime or "_pooled", params_by_regime["_pooled"])

    mu_cal, sigma_cal = predict_microclimate(
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
        doy=doy,
        params=params,
        feature_data=feature_data,
    )
    return mu_cal, sigma_cal, regime or "_pooled"


def predict_per_regime_as_forecast(
    ensemble_mean: float,
    ensemble_std: float,
    doy: int,
    metar_state: dict,
    params_by_regime: dict[str, EMOSParamsV2],
    station: str,
    feature_data: dict[str, np.ndarray] | None = None,
):
    """CalibratedForecast-returning sibling of :func:`predict_per_regime`.

    Thin wrapper that delegates to :func:`predict_per_regime` for the tuple
    computation and wraps the calibrated ``(mu, sigma)`` pair via the
    dispatcher's shared ``_make_forecast`` helper. The regime label returned
    by the tuple form is discarded to keep the signature in line with the
    dispatcher's :class:`CalibratedForecast`-only output; callers that need
    the regime label should continue to use :func:`predict_per_regime`.

    See the package-level docstring in :mod:`kalshibot4.shared.calibration.v2`
    for the overall predict-API convention.
    """
    # Local import avoids a circular import with predict.py.
    from kalshibot4.shared.calibration.v2.predict import _make_forecast

    mu_cal, sigma_cal, _regime = predict_per_regime(
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
        doy=doy,
        metar_state=metar_state,
        params_by_regime=params_by_regime,
        station=station,
        feature_data=feature_data,
    )
    # Resolve the actually-used params so CalibratedForecast.station and
    # params_used match what predict_v2 would produce for this regime dispatch.
    from kalshibot4.shared.calibration.v2.regimes import detect_regime

    regime = detect_regime(station, metar_state)
    params_used = params_by_regime.get(
        regime or "_pooled", params_by_regime["_pooled"]
    )
    return _make_forecast(
        mu_cal, sigma_cal, ensemble_mean, ensemble_std, params_used
    )
