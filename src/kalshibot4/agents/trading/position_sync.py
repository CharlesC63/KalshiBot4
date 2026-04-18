"""Position reconciliation loop (60s cadence).

Every `POSITION_SYNC_INTERVAL_SEC` we:

  1. Fetch `get_positions()` from Kalshi REST.
  2. Compare tickers held there vs. `active_tickers` in Redis.
     * If Kalshi has a ticker we don't track — add it to `active_tickers`.
     * If we track a ticker Kalshi no longer holds — remove it and arm
       an exit cooldown so we don't instantly re-enter.
  3. Update the `kb4_trading_open_positions` gauge.

The Kalshi REST call is sync, so it's wrapped in `asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio

from loguru import logger

from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.shared.config import settings
from kalshibot4.shared.kalshi import client as kalshi_client
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.redis.client import RedisClient


async def reconcile_once(rc: RedisClient) -> None:
    """One pass of position reconciliation."""
    try:
        positions = await asyncio.to_thread(kalshi_client.get_positions)
    except Exception as exc:
        logger.exception("position_sync: get_positions failed: {}", exc)
        metrics.record_error("trading", "position_sync_fetch")
        return

    live_tickers = {p.ticker for p in positions if p.contracts > 0}
    try:
        tracked = await asyncio.to_thread(rc.get_active_tickers)
    except Exception as exc:
        logger.exception("position_sync: Redis read failed: {}", exc)
        metrics.record_error("trading", "position_sync_redis_read")
        return

    # New positions discovered at Kalshi we weren't tracking.
    new = live_tickers - tracked
    gone = tracked - live_tickers

    if new:
        logger.info("position_sync: discovered {} new open positions: {}", len(new), sorted(new))
        try:
            await asyncio.to_thread(rc.add_active_tickers, list(new))
        except Exception as exc:
            logger.exception("position_sync: add_active_tickers failed: {}", exc)
            metrics.record_error("trading", "position_sync_redis_add")

    if gone:
        logger.info("position_sync: {} positions closed at Kalshi: {}", len(gone), sorted(gone))
        for ticker in gone:
            try:
                await asyncio.to_thread(rsr.remove_active_ticker, rc, ticker)
                # 60s exit cooldown before we'd consider re-entering.
                await asyncio.to_thread(rsr.set_exit_cooldown, rc, ticker, 60)
            except Exception as exc:
                logger.exception("position_sync: cleanup for {} failed: {}", ticker, exc)
                metrics.record_error("trading", "position_sync_redis_del")

    metrics.TRADING_OPEN_POSITIONS.set(len(live_tickers))
    metrics.heartbeat("trading.position_sync")


async def sync_loop(
    rc: RedisClient,
    interval_seconds: int | None = None,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Run reconciliation forever (or until `stop_event` fires)."""
    interval = interval_seconds or settings.POSITION_SYNC_INTERVAL_SEC
    logger.info("position_sync: loop started (interval={}s)", interval)
    while True:
        if stop_event is not None and stop_event.is_set():
            logger.info("position_sync: stop_event set, exiting loop")
            return
        await reconcile_once(rc)
        try:
            if stop_event is not None:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
                return
            await asyncio.sleep(interval)
        except TimeoutError:
            continue
