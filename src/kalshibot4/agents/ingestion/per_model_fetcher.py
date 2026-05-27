"""Agent 1 — Per-model GFS and ECMWF forecast fetcher.

Populates two Redis key families consumed by the
``gfs_ecmwf_divergence`` signal via
``SignalInputs.gfs_forecast_mean`` / ``SignalInputs.ecmwf_forecast_mean``
(populated in the decision pipeline):

  * ``gfs:{station}:{valid_date}:{target}``   — 31-member GFS ensemble
  * ``ecmwf:{station}:{valid_date}:{target}`` — 51-member ECMWF IFS ensemble

The shared ensemble-api already ships a blended mean/std (gfs + ifs +
aifs). This fetcher stores the *per-model* split so divergence math is
no longer forced to guess at member index ranges on
``GrandEnsemblePDF.member_values``.

Data source: Open-Meteo ensemble-api with
``models=gfs_seamless`` and ``models=ecmwf_ifs025`` respectively —
matching the model identifiers used in ``shared.ingestion.ensemble``.
Each model returns one JSON payload with N hourly series (one per
member); we reduce to daily max/min per valid UTC date and compute
the empirical mean/std across members.

Graceful failure: per-(station, model) errors are logged and counted
but never raised.
"""

from __future__ import annotations

import asyncio
import json
import math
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
PER_MODEL_TTL_SEC = 7 * 3600  # matches NBM — per-model refresh at ~6h cycles.

# Open-Meteo model → (redis prefix, prom source label, expected member count).
MODEL_SPECS: dict[str, tuple[str, str, int]] = {
    "gfs_seamless": ("gfs:", "open_meteo_gfs", 31),
    "ecmwf_ifs025": ("ecmwf:", "open_meteo_ecmwf", 51),
}


@dataclass(frozen=True)
class PerModelForecast:
    """Per-model forecast mean/std written to Redis."""

    station: str
    model: str  # "gfs" | "ecmwf"
    target: str  # "max" | "min"
    valid_date: str  # ISO date
    mean: float  # °F
    std: float  # °F — across ensemble members
    n_members: int
    fetch_time: str  # ISO UTC

    def to_dict(self) -> dict:
        return {
            "station": self.station,
            "model": self.model,
            "target": self.target,
            "valid_date": self.valid_date,
            "mean": self.mean,
            "std": self.std,
            "n_members": self.n_members,
            "fetch_time": self.fetch_time,
        }


def redis_key(model_family: str, station: str, valid_date: str, target: str) -> str:
    """Return the Redis key for a given per-model forecast row.

    ``model_family`` is ``"gfs"`` or ``"ecmwf"``.
    """
    if model_family == "gfs":
        prefix = "gfs:"
    elif model_family == "ecmwf":
        prefix = "ecmwf:"
    else:
        raise ValueError(f"Unknown model family {model_family!r}")
    return f"{prefix}{station}:{valid_date}:{target}"


def _station_coords(station_icao: str) -> tuple[float, float] | None:
    stations = load_stations()
    entry = stations.get(station_icao)
    if not entry:
        return None
    return float(entry["lat"]), float(entry["lon"])


def _celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Population mean/std across a list of floats; 0.0 std if n<2."""
    n = len(values)
    if n == 0:
        return float("nan"), 0.0
    mu = sum(values) / n
    if n < 2:
        return mu, 0.0
    var = sum((v - mu) ** 2 for v in values) / n
    return mu, math.sqrt(var)


def _ensemble_payload_to_daily_members(
    payload: dict,
) -> dict[str, dict[str, list[float]]]:
    """Reduce an ensemble-api JSON payload → ``{date: {"max": [...], "min": [...]}}``.

    The ensemble-api returns hourly dicts whose keys look like
    ``temperature_2m_member01``, ``temperature_2m_member02``, ... plus a
    ``time`` array. We group values per member per calendar date, then
    record that member's daily max and min in Fahrenheit.
    """
    hourly = payload.get("hourly") or {}
    times: list[str] = hourly.get("time") or []
    if not times:
        return {}

    member_keys = [
        k
        for k in hourly
        if k == "temperature_2m" or k.startswith("temperature_2m_member")
    ]
    if not member_keys:
        return {}

    # Per-(date, member) bucket of hourly Celsius values.
    # We only materialize the per-date max/min (one float each) to avoid
    # quadratic memory.
    per_date: dict[str, dict[str, list[float]]] = {}

    for mk in member_keys:
        series = hourly.get(mk) or []
        # Group this member's hourly values by date.
        day_vals: dict[str, list[float]] = {}
        for t, c in zip(times, series, strict=False):
            if c is None:
                continue
            day = t[:10]
            day_vals.setdefault(day, []).append(float(c))
        for day, vals in day_vals.items():
            if not vals:
                continue
            bucket = per_date.setdefault(day, {"max": [], "min": []})
            bucket["max"].append(_celsius_to_fahrenheit(max(vals)))
            bucket["min"].append(_celsius_to_fahrenheit(min(vals)))

    return per_date


async def _fetch_one_station_one_model(
    client: httpx.AsyncClient,
    station_icao: str,
    model: str,
    *,
    forecast_days: int = 7,
) -> list[PerModelForecast]:
    """Fetch a single (station, model) combo and return per-day rows.

    Returns an empty list on any failure.
    """
    if model not in MODEL_SPECS:
        raise ValueError(f"Unknown model {model!r}; expected one of {list(MODEL_SPECS)}")
    redis_prefix, source_label, _n_expected = MODEL_SPECS[model]
    model_family = redis_prefix.rstrip(":")  # "gfs" or "ecmwf"

    coords = _station_coords(station_icao)
    if coords is None:
        logger.warning(
            f"per-model({model}): no coords for station {station_icao}; skipping"
        )
        INGESTION_FETCH_TOTAL.labels(source=source_label, outcome="empty").inc()
        return []
    lat, lon = coords

    base_url, auth_params = get_openmeteo_host(
        "ensemble", api_key=settings.OPEN_METEO_API_KEY
    )
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m",
        "models": model,
        "forecast_days": forecast_days,
        "timezone": "UTC",
        **auth_params,
    }

    try:
        resp = await client.get(base_url, params=params, timeout=20.0)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning(f"per-model({model}) fetch failed for {station_icao}: {exc}")
        INGESTION_FETCH_TOTAL.labels(source=source_label, outcome="error").inc()
        record_error(agent="ingestion", source=source_label)
        return []

    per_date = _ensemble_payload_to_daily_members(payload)
    if not per_date:
        logger.warning(
            f"per-model({model}) returned no hourly members for {station_icao}"
        )
        INGESTION_FETCH_TOTAL.labels(source=source_label, outcome="empty").inc()
        return []

    now_iso = datetime.now(UTC).isoformat()
    out: list[PerModelForecast] = []
    for day, targets in sorted(per_date.items()):
        for target, members in targets.items():
            if not members:
                continue
            mean, std = _mean_std(members)
            out.append(
                PerModelForecast(
                    station=station_icao,
                    model=model_family,
                    target=target,
                    valid_date=day,
                    mean=mean,
                    std=std,
                    n_members=len(members),
                    fetch_time=now_iso,
                )
            )

    INGESTION_FETCH_TOTAL.labels(source=source_label, outcome="ok").inc()
    return out


def _write_to_redis(rc: RedisClient, rows: list[PerModelForecast]) -> int:
    """Write per-model rows to Redis with TTL. Returns keys written."""
    if not rows:
        return 0
    written = 0
    for row in rows:
        try:
            rc.conn.set(
                redis_key(row.model, row.station, row.valid_date, row.target),
                json.dumps(row.to_dict(), separators=(",", ":")),
                ex=PER_MODEL_TTL_SEC,
            )
            written += 1
        except Exception as exc:
            logger.warning(
                f"per-model({row.model}) Redis write failed for "
                f"{row.station}/{row.target}/{row.valid_date}: {exc}"
            )
            record_error(agent="ingestion", source=f"open_meteo_{row.model}")
    return written


async def fetch_all_stations(
    rc: RedisClient,
    stations: list[str] | None = None,
    *,
    max_concurrency: int = 5,
    forecast_days: int = 7,
    models: tuple[str, ...] = ("gfs_seamless", "ecmwf_ifs025"),
) -> dict[str, int]:
    """Fetch per-model forecasts for every station x model and persist.

    Returns ``{"gfs": n_keys_written, "ecmwf": n_keys_written}``.
    """
    if stations is None:
        stations = list(load_stations().keys())

    semaphore = asyncio.Semaphore(max_concurrency)

    async with httpx.AsyncClient() as client:

        async def _bounded(
            station: str, model: str
        ) -> tuple[str, list[PerModelForecast]]:
            async with semaphore:
                rows = await _fetch_one_station_one_model(
                    client, station, model, forecast_days=forecast_days
                )
                return model, rows

        tasks = [_bounded(s, m) for s in stations for m in models]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    totals: dict[str, int] = {"gfs": 0, "ecmwf": 0}
    for res in results:
        if isinstance(res, BaseException):
            logger.warning(f"per-model fetch task raised: {res}")
            continue
        model, rows = res
        written = _write_to_redis(rc, rows)
        family = MODEL_SPECS[model][0].rstrip(":")
        totals[family] = totals.get(family, 0) + written

    logger.info(
        f"per-model fetch cycle complete: gfs={totals.get('gfs', 0)}, "
        f"ecmwf={totals.get('ecmwf', 0)} keys across {len(stations)} stations"
    )
    return totals


__all__ = [
    "MODEL_SPECS",
    "PER_MODEL_TTL_SEC",
    "TARGETS",
    "PerModelForecast",
    "fetch_all_stations",
    "redis_key",
]
