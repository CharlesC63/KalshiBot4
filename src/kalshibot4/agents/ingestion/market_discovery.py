"""Agent 1 — Kalshi market discovery.

Query Kalshi REST for every `HIGHxxx` series ticker, collect active
daily-high markets, diff against the current Redis `active_tickers` SET,
and replace with the latest universe.

The REST call is sync; we offload to a thread pool. Agent 2 watches the
set and re-subscribes WS channels on next startup.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from loguru import logger

from kalshibot4.shared.kalshi.client import discover_active_markets
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_FETCH_TOTAL,
    record_error,
)
from kalshibot4.shared.redis.client import RedisClient


@dataclass(frozen=True)
class DiscoveryDiff:
    """Diff between prior and newly-discovered `active_tickers` sets."""

    added: set[str]
    removed: set[str]
    unchanged: set[str]
    total: int


async def discover_and_publish(
    rc: RedisClient,
    *,
    series_prefixes: list[str] | None = None,
) -> DiscoveryDiff:
    """Refresh the `active_tickers` Redis SET and return a set-diff summary."""
    try:
        markets = await asyncio.to_thread(
            discover_active_markets, series_prefixes, "open"
        )
    except Exception as exc:
        logger.error(f"Kalshi discover_active_markets failed: {exc}")
        INGESTION_FETCH_TOTAL.labels(source="kalshi", outcome="error").inc()
        record_error(agent="ingestion", source="kalshi")
        return DiscoveryDiff(added=set(), removed=set(), unchanged=set(), total=0)

    new_tickers = {m.ticker for m in markets}
    try:
        prior = await asyncio.to_thread(rc.get_active_tickers)
    except Exception as exc:
        logger.warning(f"Redis get_active_tickers failed: {exc}")
        record_error(agent="ingestion", source="redis")
        prior = set()

    added = new_tickers - prior
    removed = prior - new_tickers
    unchanged = new_tickers & prior

    try:
        await asyncio.to_thread(rc.replace_active_tickers, list(new_tickers))
    except Exception as exc:
        logger.error(f"Redis replace_active_tickers failed: {exc}")
        record_error(agent="ingestion", source="redis")

    INGESTION_FETCH_TOTAL.labels(source="kalshi", outcome="ok").inc()
    logger.info(
        f"Market discovery: +{len(added)} / -{len(removed)} / "
        f"={len(unchanged)} (total={len(new_tickers)})"
    )
    return DiscoveryDiff(
        added=added,
        removed=removed,
        unchanged=unchanged,
        total=len(new_tickers),
    )


__all__ = ["DiscoveryDiff", "discover_and_publish"]

