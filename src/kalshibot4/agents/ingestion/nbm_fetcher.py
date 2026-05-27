"""Agent 1 — NBM (National Blend of Models) forecast fetcher.

Populates Redis keys ``nbm:{station}:{valid_date}:{target}`` consumed by
the ``nbm_bias`` alpha signal via ``SignalInputs.nbm_forecast_mean`` /
``nbm_forecast_std`` (populated in the decision pipeline).

Data source: Open-Meteo forecast API with ``models=ncep_nbm_conus``. The
raw hourly temperature series is reduced into daily max / min per valid
UTC date — matching the convention used by the grand-ensemble pipeline
upstream (``shared.ingestion.ensemble``). NBM is deterministic so
``std`` is always ``0.0`` at this layer; leaving the field in place
keeps the Redis schema symmetric with the per-model gfs/ecmwf fetcher.

Graceful failure: per-station HTTP errors are logged + metric-counted
but never raised. A stale or missing key is preferable to a crashed
ingestion cycle.

Rationale for Open-Meteo over NWS ``api.weather.gov``:
  * single transport shared with the per-model fetcher,
  * no per-office rate-limits / WFO lookup,
  * already proven in ``shared.ingestion.ensemble.fetch_ensemble``.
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
_SOURCE = "nbm"
NBM_TTL_SEC = 7 * 3600  # 7 hours — a little longer than NBM's 6h refresh cadence.
REDIS_PREFIX = "nbm:"


@dataclass(frozen=True)
class NBMForecast:
    """Structured NBM forecast payload written to Redis."""

    station: str
    target: str  # "max" | "min"
    valid_date: str  # ISO date
    mean: float  # °F
    std: float  # NBM is deterministic → 0.0
    fetch_time: str  # ISO UTC

    def to_dict(self) -> dict:
        return {
            "station": self.station,
            "target": self.target,
            "valid_date": self.valid_date,
            "mean": self.mean,
            "std": self.std,
            "fetch_time": self.fetch_time,
        }


def redis_key(station: str, valid_date: str, target: str) -> str:
    """Return the Redis key for a given (station, valid_date, target) NBM row."""
    return f"{REDIS_PREFIX}{station}:{valid_date}:{target}"


def _station_coords(station_icao: str) -> tuple[float, float] | None:
    stations = load_stations()
    entry = stations.get(station_icao)
    if not entry:
        return None
    return float(entry["lat"]), float(entry["lon"])


def _celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def _hourly_to_daily(
    times: list[str], temps_c: list[float]
) -> dict[str, tuple[float, float]]:
    """Reduce hourly Celsius temperatures into ``{date: (max_f, min_f)}``.

    Times are Open-Meteo's local (timezone=UTC on our calls) ISO strings
    like ``"2026-04-21T00:00"``. We group by the ``YYYY-MM-DD`` prefix
    and return Fahrenheit extremes. NaNs (``None``) are skipped so a
    partial day still yields a usable aggregate.
    """
    buckets: dict[str, list[float]] = {}
    for t, c in zip(times, temps_c, strict=False):
        if c is None:
            continue
        day = t[:10]  # ISO prefix YYYY-MM-DD
        buckets.setdefault(day, []).append(float(c))
    out: dict[str, tuple[float, float]] = {}
    for day, vals in buckets.items():
        if not vals:
            continue
        out[day] = (
            _celsius_to_fahrenheit(max(vals)),
            _celsius_to_fahrenheit(min(vals)),
        )
    return out


async def _fetch_one_station(
    client: httpx.AsyncClient,
    station_icao: str,
    *,
    forecast_days: int = 7,
) -> list[NBMForecast]:
    """Fetch NBM forecast for one station. Returns one row per (date, target).

    Returns an empty list on any failure — the caller logs and moves on.
    """
    coords = _station_coords(station_icao)
    if coords is None:
        logger.warning(f"NBM: no coords for station {station_icao}; skipping")
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="empty").inc()
        return []
    lat, lon = coords

    base_url, auth_params = get_openmeteo_host(
        "forecast", api_key=settings.OPEN_METEO_API_KEY
    )
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m",
        "models": "ncep_nbm_conus",
        "forecast_days": forecast_days,
        "timezone": "UTC",
        **auth_params,
    }

    try:
        resp = await client.get(base_url, params=params, timeout=15.0)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning(f"NBM fetch failed for {station_icao}: {exc}")
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="error").inc()
        record_error(agent="ingestion", source=_SOURCE)
        return []

    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    if not times or not temps:
        logger.warning(f"NBM fetch returned no hourly data for {station_icao}")
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="empty").inc()
        return []

    daily = _hourly_to_daily(times, temps)
    now_iso = datetime.now(UTC).isoformat()

    out: list[NBMForecast] = []
    for day, (max_f, min_f) in sorted(daily.items()):
        out.append(
            NBMForecast(
                station=station_icao,
                target="max",
                valid_date=day,
                mean=max_f,
                std=0.0,
                fetch_time=now_iso,
            )
        )
        out.append(
            NBMForecast(
                station=station_icao,
                target="min",
                valid_date=day,
                mean=min_f,
                std=0.0,
                fetch_time=now_iso,
            )
        )

    INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="ok").inc()
    return out


def _write_to_redis(rc: RedisClient, rows: list[NBMForecast]) -> int:
    """Write NBM rows to Redis with TTL. Returns number of keys written."""
    if not rows:
        return 0
    written = 0
    for row in rows:
        try:
            rc.conn.set(
                redis_key(row.station, row.valid_date, row.target),
                json.dumps(row.to_dict(), separators=(",", ":")),
                ex=NBM_TTL_SEC,
            )
            written += 1
        except Exception as exc:
            logger.warning(
                f"NBM Redis write failed for {row.station}/{row.target}/{row.valid_date}: {exc}"
            )
            record_error(agent="ingestion", source=_SOURCE)
    return written


async def fetch_all_stations(
    rc: RedisClient,
    stations: list[str] | None = None,
    *,
    max_concurrency: int = 5,
    forecast_days: int = 7,
) -> dict[str, int]:
    """Fetch NBM for every configured station and persist to Redis.

    Concurrency is bounded by ``max_concurrency`` so we don't exceed
    Open-Meteo's per-IP rate limit. Per-station failures are tolerated.

    Returns a mapping ``{station: n_redis_keys_written}``.
    """
    if stations is None:
        stations = list(load_stations().keys())

    semaphore = asyncio.Semaphore(max_concurrency)

    async with httpx.AsyncClient() as client:

        async def _bounded(station: str) -> tuple[str, list[NBMForecast]]:
            async with semaphore:
                rows = await _fetch_one_station(
                    client, station, forecast_days=forecast_days
                )
                return station, rows

        results = await asyncio.gather(
            *(_bounded(s) for s in stations), return_exceptions=True
        )

    totals: dict[str, int] = {}
    for res in results:
        if isinstance(res, BaseException):
            logger.warning(f"NBM fetch task raised: {res}")
            continue
        station, rows = res
        totals[station] = _write_to_redis(rc, rows)

    logger.info(
        f"NBM fetch cycle complete: {sum(totals.values())} keys across "
        f"{len(totals)} stations"
    )
    return totals


__all__ = [
    "NBM_TTL_SEC",
    "REDIS_PREFIX",
    "TARGETS",
    "NBMForecast",
    "fetch_all_stations",
    "redis_key",
]
