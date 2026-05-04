"""Kalshi market discovery loop — refreshes `active_tickers` from Kalshi REST
every `DISCOVERY_SYNC_INTERVAL_SEC` (default 300s = 5 min).

Ensures the bot autonomously picks up new daily markets (APR25, APR26, ...) as
Kalshi opens them, without any external ingestion services.

Invariant: this loop ONLY adds tickers to `active_tickers`. Removal is handled
by `position_sync` (on settlement / position closure). A full REST universe
replace would briefly evict held-position tickers — never safe.
"""

from __future__ import annotations

import asyncio

from loguru import logger

from kalshibot4.shared.config import settings
from kalshibot4.shared.kalshi import client as kalshi_client
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.redis.client import RedisClient

_MAX_LOG_TICKERS = 20


async def discover_once(rc: RedisClient) -> tuple[int, int]:
    """Fetch open Kalshi markets, add new tickers to `active_tickers`.

    Returns:
        (added_count, total_universe_count). Both 0 on failure.
    """
    try:
        markets = await asyncio.to_thread(kalshi_client.discover_active_markets)
    except Exception as exc:
        logger.exception("discovery_sync: discover_active_markets failed: {}", exc)
        metrics.record_error("trading", "discovery_sync_fetch")
        return (0, 0)

    new_tickers = {m.ticker for m in markets if getattr(m, "ticker", None)}
    total = len(new_tickers)

    try:
        prior = await asyncio.to_thread(rc.get_active_tickers)
    except Exception as exc:
        logger.exception("discovery_sync: Redis read failed: {}", exc)
        metrics.record_error("trading", "discovery_sync_redis_read")
        return (0, total)

    added = new_tickers - prior

    if added:
        add_list = sorted(added)
        shown = add_list[:_MAX_LOG_TICKERS]
        suffix = "" if len(add_list) <= _MAX_LOG_TICKERS else f" … +{len(add_list) - _MAX_LOG_TICKERS} more"
        logger.info("discovery: +{} new tickers: {}{}", len(add_list), shown, suffix)
        try:
            await asyncio.to_thread(rc.add_active_tickers, add_list)
            metrics.TRADING_DISCOVERY_ADDED_TOTAL.inc(len(add_list))
        except Exception as exc:
            logger.exception("discovery_sync: add_active_tickers failed: {}", exc)
            metrics.record_error("trading", "discovery_sync_redis_add")
    else:
        logger.debug(
            "discovery_sync: no new tickers (universe={}, known={})",
            total,
            len(prior),
        )

    metrics.TRADING_DISCOVERY_UNIVERSE_SIZE.set(total)
    metrics.heartbeat("trading.discovery_sync")
    return (len(added), total)


async def sync_loop(
    rc: RedisClient,
    interval_seconds: int | None = None,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Run discovery forever (or until `stop_event` fires)."""
    interval = interval_seconds or getattr(
        settings, "DISCOVERY_SYNC_INTERVAL_SEC", 300
    )
    logger.info("discovery_sync: loop started (interval={}s)", interval)
    while True:
        if stop_event is not None and stop_event.is_set():
            logger.info("discovery_sync: stop_event set, exiting loop")
            return
        await discover_once(rc)
        try:
            if stop_event is not None:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
                return
            await asyncio.sleep(interval)
        except TimeoutError:
            continue
