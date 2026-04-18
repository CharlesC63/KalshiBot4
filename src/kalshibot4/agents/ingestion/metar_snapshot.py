"""Agent 1 — Synoptic METAR snapshot.

Per-station: fetch recent METARs via Synoptic, write the list to Redis key
`metar:{station}` (TTL ~10 min). Failures are logged + counted but never
raised; a stale METAR key is preferable to a crashed loop.
"""

from __future__ import annotations

import asyncio

from loguru import logger

from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.ingestion.synoptic import fetch_recent_metars
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_FETCH_TOTAL,
    record_error,
)
from kalshibot4.shared.models import MetarObs
from kalshibot4.shared.redis.client import RedisClient


def _fetch_one_station_sync(station_icao: str, hours_back: int) -> list[MetarObs]:
    try:
        obs = fetch_recent_metars(station_icao, hours_back=hours_back)
    except Exception as exc:
        logger.error(f"Synoptic fetch failed for {station_icao}: {exc}")
        INGESTION_FETCH_TOTAL.labels(source="synoptic", outcome="error").inc()
        record_error(agent="ingestion", source="synoptic")
        return []

    if not obs:
        INGESTION_FETCH_TOTAL.labels(source="synoptic", outcome="empty").inc()
        return []

    INGESTION_FETCH_TOTAL.labels(source="synoptic", outcome="ok").inc()
    return obs


async def snapshot_all_stations(
    rc: RedisClient,
    stations: list[str] | None = None,
    *,
    hours_back: int = 6,
    max_concurrency: int = 5,
) -> dict[str, int]:
    """Fetch + write METAR snapshots for every station.

    Returns a mapping `{station: n_observations_written}`.
    """
    if stations is None:
        stations = list(load_stations().keys())

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded(station: str) -> tuple[str, list[MetarObs]]:
        async with semaphore:
            obs = await asyncio.to_thread(_fetch_one_station_sync, station, hours_back)
        return station, obs

    pairs = await asyncio.gather(*(_bounded(s) for s in stations))
    counts: dict[str, int] = {}
    for station, obs in pairs:
        counts[station] = len(obs)
        if obs:
            try:
                await asyncio.to_thread(rc.set_metar_history, station, obs)
            except Exception as exc:
                logger.error(f"Redis set_metar_history failed for {station}: {exc}")
                record_error(agent="ingestion", source="redis")
    logger.info(f"METAR snapshot cycle complete: {counts}")
    return counts


__all__ = ["snapshot_all_stations"]
