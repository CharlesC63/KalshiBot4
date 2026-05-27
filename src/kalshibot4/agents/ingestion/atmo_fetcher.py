"""Agent 1 - Atmospheric covariate fetcher (Track J).

Populates two Redis key families consumed by the Stage 2 microclimate
and Stage 3 regime dispatch in ``predict_v2``:

  * ``feature_data:{station}:{valid_date}:{target}`` - per-station
    Open-Meteo surface + pressure-level snapshot used by
    :func:`predict_microclimate`.  Values are the forecast for that
    ``valid_date`` reduced as daily max/min (or mean for variables
    that are not extremes - e.g. cloud cover, wind direction).

  * ``metar_state:{station}`` - atmospheric state for regime
    classification (:func:`regimes.detect_regime`).  A single snapshot at
    the first available "now" hour, expressed as a flat
    ``dict[str, float]``.  Despite the name, this is NOT a surface METAR;
    it carries the upper-air variables the regime classifier needs and
    therefore must come from NWP (Open-Meteo forecast API), not from the
    NWS aviationweather METAR stream.

Data source: Open-Meteo ``forecast`` API.  We request surface variables
under the ``hourly`` key and pressure-level variables expanded into
``<var>_<level>hPa`` hourly names per Open-Meteo's naming convention.

TTL: 45 minutes (``ATMO_TTL_SEC``).  Open-Meteo refreshes its seamless
output roughly every 30 min; 45 min gives a 50 percent safety buffer
while still auto-expiring stale keys if the fetcher dies.

Per-station failures are logged and metric-counted but never raised.
A stale or missing key is preferable to a crashed ingestion cycle -
``_build_feature_data`` / ``_build_metar_state`` handle the miss by
returning ``None`` and letting ``predict_v2`` fall back to seasonal.

This module is called once per ingestion cycle from
``agents.ingestion.main._one_cycle`` alongside the existing
``nbm_fetcher`` and ``per_model_fetcher``.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx
from loguru import logger

from kalshibot4.shared.config import settings
from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.ingestion.openmeteo_hosts import get_openmeteo_host
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_FETCH_TOTAL,
    record_error,
)
from kalshibot4.shared.redis.client import RedisClient

TARGETS: tuple[str, ...] = ("max", "min")
_SOURCE = "atmo"
ATMO_TTL_SEC = 45 * 60  # 45 minutes.
FEATURE_DATA_PREFIX = "feature_data:"
METAR_STATE_PREFIX = "metar_state:"


# Per-variable reducer strategy for the daily feature_data rollup.
_REDUCER: dict[str, str] = {
    # Temperatures: daily max for max-target, daily min for min-target.
    "temperature_2m": "target_extreme",
    "temperature_700hpa": "target_extreme",
    "temperature_850hpa": "target_extreme",
    "soil_temperature_0cm": "target_extreme",
    "dew_point_2m": "target_extreme",
    # Humidity / cloud / wind speed / radiation / CAPE: daily mean.
    "relative_humidity_2m": "mean",
    "relative_humidity_850hpa": "mean",
    "cloud_cover": "mean",
    "cloud_cover_low": "mean",
    "shortwave_radiation": "mean",
    "cape": "mean",
    "precipitation": "sum",
    "wind_speed_10m": "mean",
    "wind_speed_700hpa": "mean",
    "wind_speed_850hpa": "mean",
    "wind_speed_925hpa": "mean",
    # Wind direction: linear mean is meaningless for angular data.
    # Use "first" (00:00 UTC snapshot) to match the fitter's convention.
    "wind_direction_10m": "first",
    "wind_direction_700hpa": "first",
    "wind_direction_850hpa": "first",
    "wind_direction_925hpa": "first",
}


@dataclass(frozen=True)
class _Plan:
    surface_vars: tuple[str, ...]
    pressure_vars: tuple[tuple[str, int], ...]

    def all_feature_keys(self) -> tuple[str, ...]:
        return tuple(
            [*self.surface_vars]
            + [f"{var}_{lvl}hpa" for (var, lvl) in self.pressure_vars]
        )


# Plans match the FEATURES list in
# ``shared.calibration.v2.features.{kden,klax,kmdw,kmia,knyc}``.
_STATION_PLANS: dict[str, _Plan] = {
    "KDEN": _Plan(
        surface_vars=(),
        pressure_vars=(
            ("wind_direction", 700), ("wind_speed", 700),
            ("temperature", 700),
            ("temperature", 850), ("relative_humidity", 850),
        ),
    ),
    "KLAX": _Plan(
        surface_vars=(
            "cloud_cover_low", "wind_direction_10m", "relative_humidity_2m",
        ),
        pressure_vars=(
            ("wind_direction", 850), ("wind_speed", 850),
            ("relative_humidity", 850), ("temperature", 850),
        ),
    ),
    "KMDW": _Plan(
        surface_vars=("temperature_2m", "soil_temperature_0cm"),
        pressure_vars=(
            ("wind_direction", 925), ("wind_speed", 925),
        ),
    ),
    "KMIA": _Plan(
        surface_vars=(
            "wind_direction_10m", "wind_speed_10m",
            "cape", "precipitation", "temperature_2m", "dew_point_2m",
        ),
        pressure_vars=(),
    ),
    "KNYC": _Plan(
        surface_vars=("cloud_cover", "wind_speed_10m", "shortwave_radiation"),
        pressure_vars=(("wind_direction", 850),),
    ),
}


def feature_data_key(station: str, valid_date: str, target: str) -> str:
    return f"{FEATURE_DATA_PREFIX}{station}:{valid_date}:{target}"


def metar_state_key(station: str) -> str:
    return f"{METAR_STATE_PREFIX}{station}"


def _station_coords(station_icao: str) -> tuple[float, float] | None:
    stations = load_stations()
    entry = stations.get(station_icao)
    if not entry:
        return None
    return float(entry["lat"]), float(entry["lon"])


def _open_meteo_var_name(canonical: str) -> str:
    """Translate lowercase canonical name to Open-Meteo's casing.

    Open-Meteo accepts the lowercase form but the docs use the
    ``hPa`` suffix casing. Flip at the HTTP boundary only.
    """
    return canonical.replace("hpa", "hPa")


def _group_by_day(
    times: list[str], values: list[float | None]
) -> dict[str, list[tuple[str, float]]]:
    """Group (time, value) pairs by YYYY-MM-DD. Drops None values."""
    buckets: dict[str, list[tuple[str, float]]] = {}
    for t, v in zip(times, values, strict=False):
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        day = t[:10]
        buckets.setdefault(day, []).append((t, f))
    return buckets


def _reduce(values: list[float], strategy: str, target: str) -> float | None:
    if not values:
        return None
    if strategy == "mean":
        return sum(values) / len(values)
    if strategy == "sum":
        return sum(values)
    if strategy == "first":
        return values[0]
    if strategy == "target_extreme":
        return max(values) if target == "max" else min(values)
    return values[0]


def _reduce_var(
    canonical: str, day_rows: list[tuple[str, float]], target: str
) -> float | None:
    strategy = _REDUCER.get(canonical, "mean")
    values = [v for (_t, v) in day_rows]
    return _reduce(values, strategy, target)


async def _fetch_one_station(
    client: httpx.AsyncClient,
    station_icao: str,
    *,
    forecast_days: int = 2,
) -> dict | None:
    """Fetch one station's hourly surface + pressure-level forecast.

    Returns the raw Open-Meteo JSON payload, or ``None`` on any failure.
    """
    plan = _STATION_PLANS.get(station_icao)
    if plan is None:
        return None
    coords = _station_coords(station_icao)
    if coords is None:
        logger.warning(f"atmo: no coords for station {station_icao}; skipping")
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="empty").inc()
        return None
    lat, lon = coords

    hourly_vars = [
        *[_open_meteo_var_name(v) for v in plan.surface_vars],
        *[
            _open_meteo_var_name(f"{var}_{lvl}hpa")
            for (var, lvl) in plan.pressure_vars
        ],
    ]
    if not hourly_vars:
        return None

    base_url, auth_params = get_openmeteo_host(
        "forecast", api_key=settings.OPEN_METEO_API_KEY
    )
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(hourly_vars),
        "timezone": "UTC",
        "forecast_days": forecast_days,
        **auth_params,
    }

    try:
        resp = await client.get(base_url, params=params, timeout=20.0)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        logger.warning(f"atmo fetch failed for {station_icao}: {exc}")
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="error").inc()
        record_error(agent="ingestion", source=_SOURCE)
        return None


def _build_station_payloads(
    station_icao: str, payload: dict
) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, float]]:
    """Reduce hourly payload to (feature_data_by_target_day, metar_state).

    Returns:
        feature_data_by_target_day: ``{(valid_date, target): dict[var, float]}``
        metar_state: flat ``dict[var, float]`` for regime classification
            (first hourly row of the first forecast day, plus ``hour_utc``).
    """
    plan = _STATION_PLANS.get(station_icao)
    if plan is None:
        return {}, {}
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        return {}, {}

    series: dict[str, list[float | None]] = {}
    for canonical in plan.all_feature_keys():
        om_name = _open_meteo_var_name(canonical)
        values = hourly.get(om_name)
        if values is None:
            continue
        series[canonical] = values

    # feature_data: one row per (valid_date, target).
    feature_data: dict[tuple[str, str], dict[str, float]] = {}
    per_var_days: dict[str, dict[str, list[tuple[str, float]]]] = {
        var: _group_by_day(times, vals) for var, vals in series.items()
    }
    all_days: set[str] = set()
    for var_days in per_var_days.values():
        all_days.update(var_days.keys())
    for day in sorted(all_days):
        for target in TARGETS:
            row: dict[str, float] = {}
            for var, var_days in per_var_days.items():
                v = _reduce_var(var, var_days.get(day, []), target)
                if v is not None:
                    row[var] = float(v)
            if row:
                feature_data[(day, target)] = row

    # metar_state: snapshot at the first hourly step.
    metar_state: dict[str, float] = {}
    for var, vals in series.items():
        for _t, v in zip(times, vals, strict=False):
            if v is None:
                continue
            try:
                metar_state[var] = float(v)
            except (TypeError, ValueError):
                continue
            break
    if times:
        try:
            metar_state["hour_utc"] = float(
                datetime.fromisoformat(times[0]).hour
            )
        except Exception:
            pass

    return feature_data, metar_state


def _write_to_redis(
    rc: RedisClient,
    station: str,
    feature_data: dict[tuple[str, str], dict[str, float]],
    metar_state: dict[str, float],
) -> int:
    """Write feature_data and metar_state to Redis. Returns total keys written."""
    written = 0
    for (valid_date, target), row in feature_data.items():
        try:
            rc.conn.set(
                feature_data_key(station, valid_date, target),
                json.dumps(row, separators=(",", ":")),
                ex=ATMO_TTL_SEC,
            )
            written += 1
        except Exception as exc:
            logger.warning(
                f"atmo feature_data write failed for {station}/{target}/{valid_date}: {exc}"
            )
            record_error(agent="ingestion", source=_SOURCE)

    if metar_state:
        try:
            rc.conn.set(
                metar_state_key(station),
                json.dumps(metar_state, separators=(",", ":")),
                ex=ATMO_TTL_SEC,
            )
            written += 1
        except Exception as exc:
            logger.warning(f"atmo metar_state write failed for {station}: {exc}")
            record_error(agent="ingestion", source=_SOURCE)

    return written


async def fetch_all_stations(
    rc: RedisClient,
    stations: list[str] | None = None,
    *,
    max_concurrency: int = 5,
    forecast_days: int = 2,
) -> dict[str, int]:
    """Fetch atmospheric covariates for every registered station.

    Only stations with a registered plan (``_STATION_PLANS``) are fetched;
    all others are silently skipped.  Returns ``{station: n_keys_written}``.
    """
    if stations is None:
        stations = list(_STATION_PLANS.keys())
    else:
        stations = [s for s in stations if s in _STATION_PLANS]

    semaphore = asyncio.Semaphore(max_concurrency)

    async with httpx.AsyncClient() as client:

        async def _bounded(station: str) -> tuple[str, dict | None]:
            async with semaphore:
                payload = await _fetch_one_station(
                    client, station, forecast_days=forecast_days
                )
                return station, payload

        results = await asyncio.gather(
            *(_bounded(s) for s in stations), return_exceptions=True
        )

    totals: dict[str, int] = {}
    for res in results:
        if isinstance(res, BaseException):
            logger.warning(f"atmo fetch task raised: {res}")
            continue
        station, payload = res
        if not payload:
            totals[station] = 0
            continue
        feature_data, metar_state = _build_station_payloads(station, payload)
        totals[station] = _write_to_redis(rc, station, feature_data, metar_state)
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="ok").inc()

    _ = UTC  # keep import stable for future timestamped logs
    logger.info(
        f"atmo fetch cycle complete: {sum(totals.values())} keys across "
        f"{len(totals)} stations"
    )
    return totals


__all__ = [
    "ATMO_TTL_SEC",
    "FEATURE_DATA_PREFIX",
    "METAR_STATE_PREFIX",
    "feature_data_key",
    "fetch_all_stations",
    "metar_state_key",
]
