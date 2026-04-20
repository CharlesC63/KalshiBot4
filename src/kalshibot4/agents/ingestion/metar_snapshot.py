"""Agent 1 — NWS aviationweather METAR snapshot.

Per cycle: batch-fetch recent METARs for every station in a single NWS
aviationweather.gov request, then fan out per-station Redis writes to
`metar:{station}` (TTL ~10 min). Failures are logged + counted but never
raised; a stale METAR key is preferable to a crashed loop.

PR A (this change): swapped off Synoptic. The Prometheus `source` label
moved from ``"synoptic"`` → ``"nws"`` — a deliberate metric rename.
"""

from __future__ import annotations

import asyncio

from loguru import logger

from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.ingestion.nws_metar import fetch_recent_metars_batch
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_FETCH_TOTAL,
    record_error,
)
from kalshibot4.shared.models import MetarObs
from kalshibot4.shared.redis.client import RedisClient

_SOURCE = "nws"


def _fetch_all_stations_sync(stations: list[str], hours_back: int) -> dict[str, list[MetarObs]]:
    """Batch-fetch wrapper: one NWS call for every configured station."""
    try:
        batch = fetch_recent_metars_batch(stations, hours_back=hours_back)
    except Exception as exc:
        logger.error(f"NWS METAR batch fetch failed: {exc}")
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome="error").inc()
        record_error(agent="ingestion", source=_SOURCE)
        return {station: [] for station in stations}

    for station in stations:
        obs = batch.get(station, [])
        outcome = "ok" if obs else "empty"
        INGESTION_FETCH_TOTAL.labels(source=_SOURCE, outcome=outcome).inc()
    return batch


async def snapshot_all_stations(
    rc: RedisClient,
    stations: list[str] | None = None,
    *,
    hours_back: int = 6,
    max_concurrency: int = 5,
) -> dict[str, int]:
    """Fetch + write METAR snapshots for every station.

    A single NWS batch call replaces per-station HTTP fan-out; the
    `max_concurrency` semaphore now bounds Redis writes.

    Returns a mapping `{station: n_observations_written}`.
    """
    if stations is None:
        stations = list(load_stations().keys())

    batch = await asyncio.to_thread(_fetch_all_stations_sync, stations, hours_back)

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded_write(station: str, obs: list[MetarObs]) -> None:
        async with semaphore:
            try:
                await asyncio.to_thread(rc.set_metar_history, station, obs)
            except Exception as exc:
                logger.error(f"Redis set_metar_history failed for {station}: {exc}")
                record_error(agent="ingestion", source="redis")

    counts: dict[str, int] = {}
    write_tasks = []
    for station in stations:
        obs = batch.get(station, [])
        counts[station] = len(obs)
        if obs:
            write_tasks.append(_bounded_write(station, obs))

    if write_tasks:
        await asyncio.gather(*write_tasks)

    logger.info(f"METAR snapshot cycle complete: {counts}")
    return counts


__all__ = ["snapshot_all_stations"]
