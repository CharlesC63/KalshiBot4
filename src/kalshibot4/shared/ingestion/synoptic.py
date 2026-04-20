"""Synoptic Data API — METAR/ASOS observations (KB4-new, replaces KB3 AWC+Iowa).

WHY SYNOPTIC?
    KB3 fetched METARs from Aviation Weather Center (AWC) + Iowa Mesonet. In
    KB4 we consolidate on the Synoptic Data API (api.synopticdata.com) for a
    single authenticated source with consistent schema, better uptime on the
    ASOS network, and unit selection at the query level.

    Settlement on Kalshi temperature markets is still determined by the NWS
    CLI report compiled from ASOS METARs — the same underlying data. Synoptic
    is simply a cleaner delivery channel.

DST WINDOW EXPLOIT (preserved from KB3 — see `is_dst_active`):
    NWS CLI uses LOCAL STANDARD TIME for day boundaries regardless of DST.
    During DST, 12:30 AM local daylight time = 11:30 PM LST of the prior day
    and counts toward the prior day's max/min. Many traders miss this.

OMO 6HR MAX (preserved from KB3 — see `fetch_omo_6hr_max`):
    The "1SNTTTT" remark in 6-hourly METARs (00/06/12/18Z) reports the max
    temperature observed in the previous 6 hours — often revealing the day's
    likely high BEFORE hourly METARs capture it.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import httpx
import numpy as np
from loguru import logger

from kalshibot4.shared.config import settings
from kalshibot4.shared.ingestion.metar_utils import (
    _get_lst_date,
    _get_station_timezone,
    _parse_omo_from_raw,
    is_dst_active,
)
from kalshibot4.shared.models import MetarObs

# Re-exported for back-compat: callers historically imported these from
# `synoptic`. The canonical home is now `metar_utils` but the names remain
# importable here until PR B removes this module entirely.
__all__ = [
    "_get_lst_date",
    "_get_station_timezone",
    "_parse_omo_from_raw",
    "fetch_daily_max_min",
    "fetch_omo_6hr_max",
    "fetch_recent_metars",
    "is_dst_active",
]

SYNOPTIC_BASE_URL = "https://api.synopticdata.com/v2"


def fetch_recent_metars(
    station_icao: str,
    hours_back: int = 6,
) -> list[MetarObs]:
    """Fetch recent METAR observations for a station via Synoptic timeseries.

    Args:
        station_icao: ICAO station code (e.g., "KNYC").
        hours_back: Hours of history to fetch (default 6).

    Returns:
        List of MetarObs sorted newest-first.
    """
    if not settings.SYNOPTIC_TOKEN:
        logger.warning("SYNOPTIC_TOKEN not configured — returning no METARs")
        return []

    url = f"{SYNOPTIC_BASE_URL}/stations/timeseries"
    params = {
        "stid": station_icao,
        "token": settings.SYNOPTIC_TOKEN,
        "recent": str(hours_back * 60),
        "units": "english",
        "vars": ("air_temp,dew_point_temperature,wind_speed,wind_direction,visibility,raw_metar"),
        "obtimezone": "utc",
    }

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()
    except httpx.HTTPError as e:
        logger.warning(f"Synoptic API error for {station_icao}: {e}")
        return []

    observations = _translate_timeseries_response(payload, station_icao)
    observations.sort(key=lambda x: x.obs_time_utc, reverse=True)
    logger.debug(f"Fetched {len(observations)} METARs for {station_icao}")
    return observations


def _translate_timeseries_response(
    payload: dict,
    station_icao: str,
) -> list[MetarObs]:
    """Pure translation: Synoptic timeseries JSON → list[MetarObs].

    Synoptic returns per-variable arrays under `OBSERVATIONS`, keyed by
    `{var}_set_1` (the primary sensor set). All arrays are aligned with
    `date_time`. Units are English when the query used `units=english`:
    temperatures in °F, wind speed in kt, visibility in statute miles.
    """
    stations = payload.get("STATION") or []
    if not stations:
        return []

    obs_block = stations[0].get("OBSERVATIONS") or {}
    times = obs_block.get("date_time") or []
    if not times:
        return []

    temps = obs_block.get("air_temp_set_1") or [None] * len(times)
    dewps = obs_block.get("dew_point_temperature_set_1") or [None] * len(times)
    wspds = obs_block.get("wind_speed_set_1") or [None] * len(times)
    wdirs = obs_block.get("wind_direction_set_1") or [None] * len(times)
    vis = obs_block.get("visibility_set_1") or [None] * len(times)
    raws = obs_block.get("raw_metar_set_1") or [""] * len(times)

    out: list[MetarObs] = []
    for i, raw_time in enumerate(times):
        temp_f = temps[i] if i < len(temps) else None
        if temp_f is None:
            continue
        try:
            obs_time = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
            if obs_time.tzinfo is None:
                obs_time = obs_time.replace(tzinfo=UTC)

            dewp_raw = dewps[i] if i < len(dewps) else None
            raw_metar = raws[i] if i < len(raws) else ""
            out.append(
                MetarObs(
                    station=station_icao,
                    obs_time_utc=obs_time,
                    temp_f=float(temp_f),
                    dewpoint_f=float(dewp_raw) if dewp_raw is not None else np.nan,
                    raw_metar=raw_metar or "",
                    is_speci="SPECI" in (raw_metar or ""),
                    wind_speed_kt=_float_or_none(wspds[i]) if i < len(wspds) else None,
                    wind_dir_deg=_int_or_none(wdirs[i]) if i < len(wdirs) else None,
                    visibility_sm=_float_or_none(vis[i]) if i < len(vis) else None,
                )
            )
        except (KeyError, ValueError, TypeError) as e:
            logger.debug(f"Skipping malformed Synoptic entry for {station_icao}: {e}")
            continue

    return out


def _float_or_none(x: object) -> float | None:
    if x is None:
        return None
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _int_or_none(x: object) -> int | None:
    if x is None:
        return None
    try:
        return round(float(x))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def fetch_omo_6hr_max(
    station_icao: str,
    utc_time: datetime,
) -> float | None:
    """Fetch the 6-hour observed max from METAR `1SNTTTT` remarks.

    The 1-group appears in 6-hourly METARs (00/06/12/18Z) and encodes the
    max temp of the previous 6 hours. Format: `1SNNNN` where S is sign
    (0=positive, 1=negative) and NNNN is tenths of °C.

    Returns None if no recent observation carries the remark.
    """
    observations = fetch_recent_metars(station_icao, hours_back=8)
    for obs in observations:
        temp_f = _parse_omo_from_raw(obs.raw_metar)
        if temp_f is not None:
            logger.debug(f"Found OMO 6hr max for {station_icao}: {temp_f:.1f}°F")
            return temp_f
    return None


def fetch_daily_max_min(
    station_icao: str,
    target_date: date,
) -> tuple[float, float]:
    """Fetch daily max/min from METARs using LST day boundaries (matches NWS CLI).

    Args:
        station_icao: ICAO station code.
        target_date: LST date to compute max/min for.

    Returns:
        (max_temp_f, min_temp_f) in Fahrenheit.

    Raises:
        ValueError: If no observations are available for the LST day.
    """
    observations = fetch_recent_metars(station_icao, hours_back=36)
    if not observations:
        raise ValueError(f"No METAR observations available for {station_icao}")

    valid = [
        obs for obs in observations if _get_lst_date(obs.obs_time_utc, station_icao) == target_date
    ]
    if not valid:
        raise ValueError(f"No METAR observations for {station_icao} on {target_date} (LST)")

    temps = [obs.temp_f for obs in valid]
    return max(temps), min(temps)
