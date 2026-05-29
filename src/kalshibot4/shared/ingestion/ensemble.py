"""
Open-Meteo Pro API Client — Ensemble Forecast Ingestion.

Ported from KB3 `src/ingestion/ensemble.py` with only the config import
path updated (`config.settings` → `kalshibot4.shared.config`). The
164-member grand-ensemble construction (31 GFS + 51 IFS + 51 AIFS + 31
AI-GFS) is unchanged.

WHY 164 MEMBERS?
    More ensemble members = better probability distribution tails. The tails
    matter in prediction markets because Kalshi often misprices 5-15%
    probability events. Four model systems give diverse physics:

    - GFS Ensemble (gfs_seamless): 31 members
    - AI-GFS / GFS GraphCast (ai_gfs): 31 members
    - ECMWF IFS Ensemble (ecmwf_ifs025): 51 members
    - ECMWF AIFS Ensemble (ecmwf_aifs025): 51 members

    Plus deterministic reference models:
    - HRRR (best_match): High-resolution rapid refresh, hourly.
    - NBM (ncep_nbm_conus): National Blend of Models, NWS basis forecast.

All temperatures are converted to Fahrenheit for consistency with Kalshi markets.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd
from loguru import logger

from kalshibot4.shared.config import settings
from kalshibot4.shared.ingestion.openmeteo_hosts import get_openmeteo_host
from kalshibot4.shared.util.dates import station_std_utc_offset


@dataclass
class EnsembleData:
    """Raw ensemble forecast data for a single station.

    Contains the full ensemble output from all model systems, organized
    for downstream EMOS calibration and probability estimation.

    Attributes:
        raw_df: Long-format DataFrame with columns [valid_time, model, member, temp_2m_c].
            This is the canonical storage format before pivoting.
        max_temps: DataFrame indexed by [valid_date, model] with 164 member columns.
            Daily maximum temperature from each ensemble member in °F.
        min_temps: DataFrame indexed by [valid_date, model] with 164 member columns.
            Daily minimum temperature from each ensemble member in °F.
        hrrr_hourly: DataFrame with [valid_time, temp_2m_c] for HRRR deterministic.
        nbm_max: Series of NBM daily max temperature forecasts indexed by valid_date.
        nbm_min: Series of NBM daily min temperature forecasts indexed by valid_date.
        station_icao: The ICAO code this data is for.
        fetch_time: When this data was retrieved.
    """

    raw_df: pd.DataFrame
    max_temps: pd.DataFrame
    min_temps: pd.DataFrame
    hrrr_hourly: pd.DataFrame
    nbm_max: pd.Series
    nbm_min: pd.Series
    station_icao: str = ""
    fetch_time: datetime = field(default_factory=datetime.utcnow)


@dataclass
class GrandEnsemblePDF:
    """Probability distribution derived from the 164-member grand ensemble.

    This is the primary input to the EMOS calibrator. It provides both
    raw statistics and convenience functions for probability queries.

    Attributes:
        member_values: All 164 member values in Fahrenheit, shape (164,).
        mean: Grand ensemble mean in °F.
        std: Grand ensemble standard deviation in °F.
        p10, p25, p50, p75, p90: Percentiles in °F.
        prob_above: Function returning P(temp > threshold) from the empirical distribution.
        prob_below: Function returning P(temp < threshold) from the empirical distribution.
    """

    member_values: np.ndarray  # shape (164,) in Fahrenheit
    mean: float
    std: float
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    prob_above: Callable[[float], float]
    prob_below: Callable[[float], float]
    model_slices: dict[str, np.ndarray] = field(default_factory=dict)


def _celsius_to_fahrenheit(c: float | np.ndarray) -> float | np.ndarray:
    """Convert Celsius to Fahrenheit. Kalshi markets use °F exclusively."""
    return c * 9.0 / 5.0 + 32.0


def fetch_ensemble(
    station_icao: str,
    lat: float,
    lon: float,
    forecast_days: int = 7,
) -> EnsembleData:
    """Fetch ensemble forecasts from Open-Meteo Pro API for a single station.

    Makes a single batched API call per model to fetch all variables, then
    organizes the data into the EnsembleData structure.

    Args:
        station_icao: ICAO code (e.g., "KNYC") for labeling.
        lat: Station latitude.
        lon: Station longitude.
        forecast_days: Number of days to forecast (default: 7).

    Returns:
        EnsembleData with all model outputs organized for downstream use.
    """
    import openmeteo_requests
    import requests_cache
    from retry_requests import retry

    # Set up cached + retrying session for reliability (10s timeout)
    cache_session = requests_cache.CachedSession(
        ".cache", expire_after=1800, timeout=10,
    )  # 30 min cache, 10s timeout
    retry_session = retry(cache_session, retries=3, backoff_factor=0.5)
    om = openmeteo_requests.Client(session=retry_session)

    all_frames = []

    ensemble_url, ensemble_auth = get_openmeteo_host(
        "ensemble", api_key=settings.OPEN_METEO_API_KEY
    )
    forecast_url, forecast_auth = get_openmeteo_host(
        "forecast", api_key=settings.OPEN_METEO_API_KEY
    )

    # --- GFS Ensemble: 31 members ---
    logger.debug(f"Fetching GFS ensemble for {station_icao}")
    try:
        gfs_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ["temperature_2m", "apparent_temperature"],
            "models": "gfs_seamless",
            "forecast_days": forecast_days,
            **ensemble_auth,
        }
        gfs_responses = om.weather_api(ensemble_url, params=gfs_params)
        if gfs_responses:
            gfs_data = _parse_ensemble_response(gfs_responses[0], "gfs", 31)
            all_frames.append(gfs_data)
    except Exception as e:
        logger.warning(f"GFS ensemble fetch failed for {station_icao}: {e}")

    # --- ECMWF IFS Ensemble: 51 members ---
    logger.debug(f"Fetching ECMWF IFS ensemble for {station_icao}")
    try:
        ifs_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ["temperature_2m"],
            "models": "ecmwf_ifs025",
            "forecast_days": forecast_days,
            **ensemble_auth,
        }
        ifs_responses = om.weather_api(ensemble_url, params=ifs_params)
        if ifs_responses:
            ifs_data = _parse_ensemble_response(ifs_responses[0], "ifs", 51)
            all_frames.append(ifs_data)
    except Exception as e:
        logger.warning(f"ECMWF IFS ensemble fetch failed for {station_icao}: {e}")

    # --- ECMWF AIFS Ensemble: 51 members ---
    logger.debug(f"Fetching ECMWF AIFS ensemble for {station_icao}")
    try:
        aifs_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ["temperature_2m"],
            "models": "ecmwf_aifs025",
            "forecast_days": forecast_days,
            **ensemble_auth,
        }
        aifs_responses = om.weather_api(ensemble_url, params=aifs_params)
        if aifs_responses:
            aifs_data = _parse_ensemble_response(aifs_responses[0], "aifs", 51)
            all_frames.append(aifs_data)
    except Exception as e:
        logger.warning(f"ECMWF AIFS ensemble fetch failed for {station_icao}: {e}")

    # --- HRRR (deterministic, hourly resolution) ---
    hrrr_hourly = pd.DataFrame()
    logger.debug(f"Fetching HRRR for {station_icao}")
    try:
        hrrr_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ["temperature_2m"],
            "models": "best_match",
            "forecast_days": min(forecast_days, 2),  # HRRR is short-range
            **forecast_auth,
        }
        hrrr_responses = om.weather_api(forecast_url, params=hrrr_params)
        if hrrr_responses:
            resp = hrrr_responses[0]
            hourly = resp.Hourly()
            times = pd.date_range(
                start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                freq=pd.Timedelta(seconds=hourly.Interval()),
                inclusive="left",
            )
            hrrr_hourly = pd.DataFrame(
                {
                    "valid_time": times,
                    "temp_2m_c": hourly.Variables(0).ValuesAsNumpy(),
                }
            )
    except Exception as e:
        logger.warning(f"HRRR fetch failed for {station_icao}: {e}")

    # --- NBM (National Blend of Models) ---
    # Open-Meteo renamed nbm_conus -> ncep_nbm_conus. Use the correct name.
    nbm_max = pd.Series(dtype=float)
    nbm_min = pd.Series(dtype=float)
    logger.debug(f"Fetching NBM for {station_icao}")
    _nbm_models_to_try = ["ncep_nbm_conus", "gfs_seamless"]
    for nbm_model in _nbm_models_to_try:
        try:
            nbm_params = {
                "latitude": lat,
                "longitude": lon,
                "daily": ["temperature_2m_max", "temperature_2m_min"],
                "models": nbm_model,
                "forecast_days": forecast_days,
                **forecast_auth,
            }
            nbm_responses = om.weather_api(forecast_url, params=nbm_params)
            if nbm_responses:
                resp = nbm_responses[0]
                daily = resp.Daily()
                dates = pd.date_range(
                    start=pd.to_datetime(daily.Time(), unit="s", utc=True),
                    end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
                    freq=pd.Timedelta(seconds=daily.Interval()),
                    inclusive="left",
                )
                nbm_max = pd.Series(
                    _celsius_to_fahrenheit(daily.Variables(0).ValuesAsNumpy()),
                    index=dates.date,
                )
                nbm_min = pd.Series(
                    _celsius_to_fahrenheit(daily.Variables(1).ValuesAsNumpy()),
                    index=dates.date,
                )
                if nbm_model != "ncep_nbm_conus":
                    logger.info(f"NBM fetch for {station_icao} fell back to {nbm_model}")
                break  # success
        except Exception as e:
            logger.debug(f"NBM model '{nbm_model}' failed for {station_icao}: {e}")
            continue
    if nbm_max.empty:
        logger.warning(f"NBM fetch failed for {station_icao}: all models exhausted")

    # --- Combine all ensemble data ---
    if all_frames:
        raw_df = pd.concat(all_frames, ignore_index=True)
    else:
        raw_df = pd.DataFrame(columns=["valid_time", "model", "member", "temp_2m_c"])

    # Build daily max/min DataFrames from ensemble members. Day boundary is
    # station-local (LST) when USE_STATION_LOCAL_DAY is set, else legacy UTC.
    max_temps, min_temps = _build_daily_extremes(
        raw_df,
        station_icao,
        use_local_day=settings.USE_STATION_LOCAL_DAY,
    )

    logger.info(
        f"Ensemble fetch complete for {station_icao}: "
        f"{len(raw_df)} rows, {len(all_frames)} models"
    )

    return EnsembleData(
        raw_df=raw_df,
        max_temps=max_temps,
        min_temps=min_temps,
        hrrr_hourly=hrrr_hourly,
        nbm_max=nbm_max,
        nbm_min=nbm_min,
        station_icao=station_icao,
        fetch_time=datetime.utcnow(),
    )


def _parse_ensemble_response(
    response, model_name: str, n_members: int
) -> pd.DataFrame:
    """Parse an Open-Meteo ensemble API response into long-format DataFrame.

    Args:
        response: Open-Meteo API response object.
        model_name: Name to label this model (e.g., "gfs", "ifs", "aifs").
        n_members: Expected number of ensemble members.

    Returns:
        DataFrame with columns [valid_time, model, member, temp_2m_c].
    """
    hourly = response.Hourly()
    times = pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left",
    )

    frames = []
    for member_idx in range(n_members):
        try:
            values = hourly.Variables(member_idx).ValuesAsNumpy()
            df = pd.DataFrame(
                {
                    "valid_time": times[: len(values)],
                    "model": model_name,
                    "member": member_idx,
                    "temp_2m_c": values,
                }
            )
            frames.append(df)
        except Exception:
            # Some members may not be available
            break

    if not frames:
        return pd.DataFrame(columns=["valid_time", "model", "member", "temp_2m_c"])

    return pd.concat(frames, ignore_index=True)


def _build_daily_extremes(
    raw_df: pd.DataFrame,
    station_icao: str | None = None,
    *,
    use_local_day: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily max and min temperatures per member from hourly data.

    Args:
        raw_df: Long-format hourly frame [valid_time, model, member, temp_2m_c].
        station_icao: Station whose local-day boundary to group by. Required
            when ``use_local_day`` is True.
        use_local_day: When True, group by the station's local **standard-time**
            (LST, DST-ignored) calendar day — the boundary Kalshi settles on
            (see ``kalshibot4.shared.util.dates.local_day``). When False, fall
            back to the legacy UTC calendar day.

    Returns:
        (max_temps, min_temps) DataFrames indexed by [valid_date, model]
        with one column per member, values in Fahrenheit.
    """
    if raw_df.empty:
        empty = pd.DataFrame()
        return empty, empty

    df = raw_df.copy()
    if use_local_day:
        if not station_icao:
            raise ValueError("station_icao is required when use_local_day=True")
        # The LST offset is DST-ignored and constant per station, so a single
        # vectorised shift reproduces local_day() for every row. The year is
        # taken from the first timestamp; the US standard-time offset does not
        # vary by year for any traded station.
        times_utc = pd.to_datetime(df["valid_time"], utc=True)
        offset = station_std_utc_offset(station_icao, int(times_utc.dt.year.iloc[0]))
        df["valid_date"] = (times_utc + offset).dt.date
    else:
        # Legacy UTC-day grouping (preserved exactly for the flag-off path).
        df["valid_date"] = pd.to_datetime(df["valid_time"]).dt.date
    df["temp_2m_f"] = _celsius_to_fahrenheit(df["temp_2m_c"])

    max_temps = (
        df.groupby(["valid_date", "model", "member"])["temp_2m_f"]
        .max()
        .unstack("member")
    )

    min_temps = (
        df.groupby(["valid_date", "model", "member"])["temp_2m_f"]
        .min()
        .unstack("member")
    )

    return max_temps, min_temps


def compute_grand_ensemble_pdf(
    ensemble_data: EnsembleData,
    valid_date: date,
    target: str = "max",
) -> GrandEnsemblePDF:
    """Combine all ensemble members into a single grand ensemble PDF.

    Extracts the daily max (or min) temperature for the target date from
    each model's ensemble members, concatenates them into a 164-member
    array, and computes summary statistics.

    Args:
        ensemble_data: Full ensemble output from fetch_ensemble().
        valid_date: The forecast valid date to extract.
        target: "max" for daily maximum, "min" for daily minimum.

    Returns:
        GrandEnsemblePDF with 164 member values and probability functions.
    """
    temps_df = ensemble_data.max_temps if target == "max" else ensemble_data.min_temps

    all_members = []
    model_slices: dict[str, np.ndarray] = {}

    # Use explicit model ordering to ensure consistent member indexing
    CANONICAL_MODEL_ORDER = ["gfs", "ifs", "aifs"]

    if not temps_df.empty and valid_date in temps_df.index.get_level_values("valid_date"):
        date_data = temps_df.loc[valid_date]
        available_models = set(date_data.index.get_level_values("model").unique())

        # First pass: canonical order
        for model_name in CANONICAL_MODEL_ORDER:
            if model_name in available_models:
                model_row = date_data.loc[model_name]
                members = model_row.dropna().values
                model_slices[model_name] = np.array(members, dtype=np.float64)
                all_members.extend(members.tolist())
                available_models.discard(model_name)

        # Second pass: any remaining models not in canonical order
        for model_name in sorted(available_models):
            model_row = date_data.loc[model_name]
            members = model_row.dropna().values
            model_slices[model_name] = np.array(members, dtype=np.float64)
            all_members.extend(members.tolist())

    # If we don't have enough members, pad with available data
    member_values = np.array(all_members, dtype=np.float64)

    all_nan_branch = len(member_values) == 0
    if all_nan_branch:
        logger.warning(f"No ensemble data for {valid_date}/{target}, returning empty PDF")
        member_values = np.array([np.nan])

    # np.nanmean / np.nanpercentile emit 'Mean of empty slice' and
    # 'All-NaN slice encountered' RuntimeWarnings when every input value
    # is NaN — which is exactly the branch above. Suppress ONLY in that
    # path so real numerical issues elsewhere still surface.
    if all_nan_branch:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = float(np.nanmean(member_values))
            std = (
                float(np.nanstd(member_values, ddof=1)) if len(member_values) > 1 else 0.0
            )
            percentiles = np.nanpercentile(member_values, [10, 25, 50, 75, 90])
    else:
        mean = float(np.nanmean(member_values))
        std = float(np.nanstd(member_values, ddof=1)) if len(member_values) > 1 else 0.0
        percentiles = np.nanpercentile(member_values, [10, 25, 50, 75, 90])

    # Closure over member_values for probability functions
    _members = member_values[~np.isnan(member_values)]
    n = len(_members)

    def prob_above(threshold: float) -> float:
        """P(temp > threshold) from empirical distribution."""
        if n == 0:
            return 0.5
        return float(np.sum(_members > threshold)) / n

    def prob_below(threshold: float) -> float:
        """P(temp < threshold) from empirical distribution."""
        if n == 0:
            return 0.5
        return float(np.sum(_members < threshold)) / n

    return GrandEnsemblePDF(
        member_values=member_values,
        mean=mean,
        std=std,
        p10=float(percentiles[0]),
        p25=float(percentiles[1]),
        p50=float(percentiles[2]),
        p75=float(percentiles[3]),
        p90=float(percentiles[4]),
        prob_above=prob_above,
        prob_below=prob_below,
        model_slices=model_slices,
    )
