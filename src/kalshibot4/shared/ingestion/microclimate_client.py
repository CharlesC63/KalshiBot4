"""Production microclimate client for Stage 2 EMOS.

Fetches daily-aggregated Open-Meteo covariates needed by the per-station
feature modules (KMDW, KMIA, KNYC, KLAX, KDEN), and shapes them into the
``feature_data: dict[str, np.ndarray]`` contract expected by
``predict_v2`` / ``predict_microclimate``.

This module is the **production** counterpart to
``scripts/backtest/backfill_microclimate.py``: same Open-Meteo variable
catalogue, same daily aggregation policy, same per-station hour slices —
but driven by a Redis-cached single-day live fetcher instead of a parquet
backfill driver.

Cache layout
------------
Redis key: ``microclimate:{station}:{YYYY-MM-DD}`` (TTL 6h).
Value: JSON dict mapping internal variable name → float (NaN allowed).
The ``YYYY-MM-DD`` is the local-tz station calendar date.

The cache is conservative — a fresh call is made when:
* the key is missing,
* the cached payload is older than 6 h, OR
* any required variable is NaN/missing.

Network
-------
All HTTPS calls go through ``shared.ingestion.openmeteo_hosts`` so Pro vs.
free tier routing is consistent with the rest of the bot.

Failure mode
------------
If the fetch fails or the cache is unusable, ``get_feature_data`` returns
``None`` and the caller falls back to seasonal-only Stage 1 prediction.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import requests
from loguru import logger

from kalshibot4.shared.calibration.v2.features import (
    OVERLAP_CITIES,
    get_open_meteo_variables,
)
from kalshibot4.shared.ingestion.openmeteo_hosts import get_openmeteo_host

CACHE_KEY_FMT = "microclimate:{station}:{date}"
CACHE_TTL_SECONDS = 6 * 60 * 60  # 6 hours

# Reused from scripts/backtest/backfill_microclimate.py — kept inline so the
# production path doesn't depend on a backtest script.
_AGG_MEAN: tuple[str, ...] = (
    "temperature_2m", "temperature_850hpa", "temperature_700hpa",
    "temperature_925hpa", "dew_point_2m", "soil_temperature_0cm",
    "wind_speed_10m", "wind_speed_850hpa", "wind_speed_700hpa",
    "wind_speed_925hpa", "relative_humidity_2m", "relative_humidity_850hpa",
    "cloud_cover", "cloud_cover_low", "shortwave_radiation",
)
_AGG_CIRC_MEAN: tuple[str, ...] = (
    "wind_direction_10m", "wind_direction_850hpa",
    "wind_direction_700hpa", "wind_direction_925hpa",
)
_AGG_SUM: tuple[str, ...] = ("precipitation",)
_AGG_MAX: tuple[str, ...] = ("cape", "boundary_layer_height")

# Open-Meteo wire casing for pressure-level variables (camelCase ``hPa``).
_OPEN_METEO_ALIASES: dict[str, str] = {
    "temperature_700hpa": "temperature_700hPa",
    "temperature_850hpa": "temperature_850hPa",
    "temperature_925hpa": "temperature_925hPa",
    "wind_speed_700hpa": "wind_speed_700hPa",
    "wind_speed_850hpa": "wind_speed_850hPa",
    "wind_speed_925hpa": "wind_speed_925hPa",
    "wind_direction_700hpa": "wind_direction_700hPa",
    "wind_direction_850hpa": "wind_direction_850hPa",
    "wind_direction_925hpa": "wind_direction_925hPa",
    "relative_humidity_850hpa": "relative_humidity_850hPa",
}

# Station coordinates — lat, lon. Sourced from STATION_COORDS in
# scripts/backtest/backfill_ensembles.py to avoid drift.
STATION_COORDS: dict[str, tuple[float, float]] = {
    "KMDW": (41.7868, -87.7522),   # Chicago Midway
    "KDEN": (39.8617, -104.6731),  # Denver International
    "KLAX": (33.9425, -118.4081),  # Los Angeles International
    "KMIA": (25.7959, -80.2870),   # Miami International
    "KNYC": (40.7794, -73.9692),   # NYC (Central Park)
}

# UTC hour slices per station (matches FIX-STAGE2-MICRO-V2 backfill).
_HOUR_SLICES: dict[str, list[int]] = {
    "KMDW": [9, 19],
    "KDEN": [9, 21],
    "KLAX": [9, 21],
    "KMIA": [9, 19],
    "KNYC": [9, 19],
}

DEFAULT_MODEL = "gfs_seamless"
TIMEOUT_S = 30


def _aggregation(variable: str) -> str:
    if variable in _AGG_MEAN:
        return "mean"
    if variable in _AGG_CIRC_MEAN:
        return "circular_mean"
    if variable in _AGG_SUM:
        return "sum"
    if variable in _AGG_MAX:
        return "max"
    return "mean"


def _to_open_meteo_name(var: str) -> str:
    return _OPEN_METEO_ALIASES.get(var, var)


def _circular_mean_deg(values: list[float]) -> float:
    """Circular mean of wind directions in degrees, NaN-safe."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    rad = np.deg2rad(arr)
    s = np.sin(rad).mean()
    c = np.cos(rad).mean()
    angle = float(np.rad2deg(np.arctan2(s, c)))
    return angle % 360.0


def _aggregate_daily(
    variable: str,
    hourly_values: list[float],
) -> float:
    """Apply the per-variable daily aggregation. Returns NaN on empty input."""
    arr = np.asarray(hourly_values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    pol = _aggregation(variable)
    if pol == "mean":
        return float(finite.mean())
    if pol == "sum":
        return float(finite.sum())
    if pol == "max":
        return float(finite.max())
    if pol == "circular_mean":
        return _circular_mean_deg(hourly_values)
    return float(finite.mean())


@dataclass
class MicroclimateRecord:
    """One day of microclimate data for one station."""

    station: str
    date: str  # YYYY-MM-DD local
    fetched_at: float  # unix seconds
    daily: dict[str, float]
    hourly_utc_slice: dict[str, float]  # {var}_h{HH} → value

    def to_feature_data(self) -> dict[str, np.ndarray]:
        """Shape into ``predict_v2(feature_data=...)`` contract.

        Returns a dict mapping internal variable name (e.g. ``cloud_cover``)
        and ``{var}_hHH`` slices → length-1 NumPy float arrays.
        """
        out: dict[str, np.ndarray] = {}
        for k, v in self.daily.items():
            out[k] = np.asarray([float(v)], dtype=np.float64)
        for k, v in self.hourly_utc_slice.items():
            out[k] = np.asarray([float(v)], dtype=np.float64)
        return out


class OpenMeteoMicroclimateClient:
    """Live Open-Meteo client + Redis cache.

    Args:
        redis_client: kalshibot4 RedisClient (must support
            ``get_str`` / ``set_str``).
        model: Open-Meteo model identifier (default ``gfs_seamless``).
        api_key: Optional explicit Open-Meteo Pro key. Falls back to
            the ``OPEN_METEO_API_KEY`` env var.
        session: Optional ``requests.Session`` for connection reuse.
    """

    def __init__(
        self,
        redis_client: Any | None = None,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        session: requests.Session | None = None,
        cache_ttl_s: int = CACHE_TTL_SECONDS,
    ):
        self._rc = redis_client
        self._model = model
        self._api_key = (api_key or os.environ.get("OPEN_METEO_API_KEY", "") or "").strip()
        self._session = session or requests.Session()
        self._cache_ttl_s = cache_ttl_s

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_feature_data(
        self, station: str, valid_date: str
    ) -> dict[str, np.ndarray] | None:
        """Return the ``feature_data`` dict for ``predict_v2``, or None.

        Args:
            station: ICAO station code (KMDW / KDEN / KLAX / KMIA / KNYC).
            valid_date: Local-tz target calendar date in ``YYYY-MM-DD`` form.

        Returns ``None`` when:
            * the station has no feature module,
            * Open-Meteo failed and no usable cache exists,
            * required variables are NaN.
        """
        station = station.upper()
        if station.lower() not in OVERLAP_CITIES:
            return None
        record = self._load_cached(station, valid_date)
        if record is None or not self._record_complete(record):
            record = self._fetch(station, valid_date)
            if record is None:
                return None
            self._store_cached(record)
        return record.to_feature_data()

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------
    def _cache_key(self, station: str, valid_date: str) -> str:
        return CACHE_KEY_FMT.format(station=station, date=valid_date)

    def _load_cached(self, station: str, valid_date: str) -> MicroclimateRecord | None:
        if self._rc is None:
            return None
        key = self._cache_key(station, valid_date)
        try:
            raw = self._rc.get_str(key)
        except Exception as exc:
            logger.warning("microclimate cache read failed for {}: {}", key, exc)
            return None
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError) as exc:
            logger.warning("microclimate cache JSON decode failed: {}", exc)
            return None
        try:
            rec = MicroclimateRecord(
                station=payload["station"],
                date=payload["date"],
                fetched_at=float(payload["fetched_at"]),
                daily={k: float(v) for k, v in payload.get("daily", {}).items()},
                hourly_utc_slice={
                    k: float(v) for k, v in payload.get("hourly_utc_slice", {}).items()
                },
            )
        except (KeyError, ValueError) as exc:
            logger.warning("microclimate cache schema invalid: {}", exc)
            return None
        if time.time() - rec.fetched_at > self._cache_ttl_s:
            logger.debug("microclimate cache stale for {}", key)
            return None
        return rec

    def _store_cached(self, record: MicroclimateRecord) -> None:
        if self._rc is None:
            return
        key = self._cache_key(record.station, record.date)
        payload = {
            "station": record.station,
            "date": record.date,
            "fetched_at": record.fetched_at,
            "daily": record.daily,
            "hourly_utc_slice": record.hourly_utc_slice,
        }
        try:
            self._rc.set_str(key, json.dumps(payload), ex=self._cache_ttl_s)
        except Exception as exc:
            logger.warning("microclimate cache write failed for {}: {}", key, exc)

    def _record_complete(self, record: MicroclimateRecord) -> bool:
        required = get_open_meteo_variables(record.station)
        for var in required:
            v = record.daily.get(var)
            if v is None or not np.isfinite(v):
                return False
        return True

    # ------------------------------------------------------------------
    # Network fetch
    # ------------------------------------------------------------------
    def _fetch(self, station: str, valid_date: str) -> MicroclimateRecord | None:
        if station not in STATION_COORDS:
            logger.error("microclimate fetch: unknown station {}", station)
            return None
        variables = get_open_meteo_variables(station)
        if not variables:
            return None
        lat, lon = STATION_COORDS[station]

        # Need start_date <= valid_date <= end_date with one extra day on
        # either side so UTC hour slices that fall outside local midnight
        # are captured. Open-Meteo "forecast" endpoint accepts past_days.
        target_dt = datetime.strptime(valid_date, "%Y-%m-%d")
        start = (target_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        end = (target_dt + timedelta(days=1)).strftime("%Y-%m-%d")

        api_variables = [_to_open_meteo_name(v) for v in variables]
        params: dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(api_variables),
            "models": self._model,
            "start_date": start,
            "end_date": end,
            "timezone": "auto",
            "windspeed_unit": "ms",
            "precipitation_unit": "mm",
            "temperature_unit": "celsius",
        }
        base_url, extra = get_openmeteo_host("forecast", api_key=self._api_key)
        params.update(extra)

        try:
            resp = self._session.get(base_url, params=params, timeout=TIMEOUT_S)
        except requests.RequestException as exc:
            logger.warning("microclimate fetch network error: {}", exc)
            return None
        if resp.status_code != 200:
            logger.warning(
                "microclimate fetch non-200: {} body={}",
                resp.status_code, resp.text[:200],
            )
            return None
        try:
            payload = resp.json()
        except ValueError as exc:
            logger.warning("microclimate fetch JSON decode failed: {}", exc)
            return None

        return self._payload_to_record(station, valid_date, payload, variables)

    def _payload_to_record(
        self,
        station: str,
        valid_date: str,
        payload: dict[str, Any],
        variables: list[str],
    ) -> MicroclimateRecord | None:
        hourly = payload.get("hourly")
        if not isinstance(hourly, dict):
            logger.warning("microclimate payload missing hourly section")
            return None
        times = hourly.get("time") or []
        if not times:
            return None

        # Timestamps from Open-Meteo are local-tz ISO strings ('YYYY-MM-DDTHH:MM').
        try:
            local_times = [datetime.fromisoformat(t) for t in times]
        except ValueError as exc:
            logger.warning("microclimate timestamp parse failed: {}", exc)
            return None

        utc_offset_s = int(payload.get("utc_offset_seconds") or 0)
        target_local_date = valid_date  # YYYY-MM-DD local

        # Filter rows whose LOCAL calendar date == target_local_date for daily agg.
        keep_idx = [
            i for i, dt in enumerate(local_times)
            if dt.strftime("%Y-%m-%d") == target_local_date
        ]
        if not keep_idx:
            logger.warning(
                "microclimate fetch: no hours match local date {} for {}",
                target_local_date, station,
            )
            return None

        daily: dict[str, float] = {}
        for var in variables:
            api_name = _to_open_meteo_name(var)
            series = hourly.get(api_name)
            if series is None:
                series = hourly.get(var)
            if series is None:
                daily[var] = float("nan")
                continue
            day_vals = [float(series[i]) if series[i] is not None else float("nan")
                        for i in keep_idx if i < len(series)]
            daily[var] = _aggregate_daily(var, day_vals)

        # Hour slices — find rows whose UTC hour matches the requested slice
        # AND whose LOCAL day equals target_local_date.
        hour_slices: dict[str, float] = {}
        slice_hours = _HOUR_SLICES.get(station, [])
        for utc_hour in slice_hours:
            for i, dt in enumerate(local_times):
                # local → UTC: subtract utc_offset.
                utc_dt = dt - timedelta(seconds=utc_offset_s)
                if utc_dt.hour != int(utc_hour):
                    continue
                if dt.strftime("%Y-%m-%d") != target_local_date:
                    continue
                for var in variables:
                    api_name = _to_open_meteo_name(var)
                    series = hourly.get(api_name) or hourly.get(var)
                    if series is None or i >= len(series) or series[i] is None:
                        hour_slices[f"{var}_h{utc_hour:02d}"] = float("nan")
                    else:
                        hour_slices[f"{var}_h{utc_hour:02d}"] = float(series[i])
                break  # one UTC-hour match per day

        return MicroclimateRecord(
            station=station,
            date=target_local_date,
            fetched_at=time.time(),
            daily=daily,
            hourly_utc_slice=hour_slices,
        )


__all__ = [
    "OpenMeteoMicroclimateClient",
    "MicroclimateRecord",
    "STATION_COORDS",
]
