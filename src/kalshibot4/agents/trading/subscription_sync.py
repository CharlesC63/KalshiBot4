"""Subscription reconciler — keeps the WS subscription universe aligned with
Redis `active_tickers`. Runs every `SUBSCRIPTION_SYNC_INTERVAL_SEC` (default 60s).

Fixes the handcuff bug where `active_tickers` grows (e.g. APR25 markets added)
but the WS client only subscribes at boot and never learns of additions.

Contract:
    desired = rc.get_active_tickers()        # Redis source of truth
    current = ws_client.subscribed_tickers() # what WS has right now
    to_add    = desired - current            # -> ws.subscribe(...)
    to_remove = current - desired            # -> ws.unsubscribe(...)

We tolerate transient divergence and never touch Redis keys — this loop only
pushes deltas into the WS client.
"""

from __future__ import annotations

import asyncio

from loguru import logger

from kalshibot4.shared.config import settings
from kalshibot4.shared.kalshi.ws import KalshiWSClient
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.redis.client import RedisClient

_MAX_LOG_TICKERS = 20


def _format_ticker_list(tickers: list[str]) -> str:
    """Truncated, stable representation for log lines."""
    if len(tickers) <= _MAX_LOG_TICKERS:
        return str(tickers)
    shown = tickers[:_MAX_LOG_TICKERS]
    return f"{shown} … +{len(tickers) - _MAX_LOG_TICKERS} more"


async def reconcile_once(rc: RedisClient, ws_client: KalshiWSClient) -> None:
    """One pass: diff Redis `active_tickers` vs WS subscriptions and sync."""
    # Defect F: do nothing while the WS is disconnected. Subscribing on a
    # closed socket would silently mutate `_subscriptions` and put us out
    # of sync with Kalshi; the listen loop's `_restore_subscriptions` will
    # rehydrate the desired set on the next successful connect.
    if not ws_client.connected:
        logger.warning(
            "subscription_sync: ws_client not connected, skipping reconcile pass"
        )
        metrics.heartbeat("trading.subscription_sync")
        return

    try:
        desired = await asyncio.to_thread(rc.get_active_tickers)
    except Exception as exc:
        logger.exception("subscription_sync: Redis read failed: {}", exc)
        metrics.record_error("trading", "subscription_sync_redis_read")
        return

    try:
        current = ws_client.subscribed_tickers()
    except Exception as exc:
        logger.exception("subscription_sync: ws.subscribed_tickers failed: {}", exc)
        metrics.record_error("trading", "subscription_sync_ws_read")
        return

    to_add = desired - current
    to_remove = current - desired

    if to_add:
        add_list = sorted(to_add)
        logger.info(
            "subscription_sync: +{} subs: {}",
            len(add_list),
            _format_ticker_list(add_list),
        )
        try:
            await ws_client.subscribe(add_list)
            metrics.TRADING_SUBSCRIPTION_SUBS_TOTAL.inc(len(add_list))
        except Exception as exc:
            logger.exception("subscription_sync: ws.subscribe failed: {}", exc)
            metrics.record_error("trading", "subscription_sync_subscribe")

    if to_remove:
        rem_list = sorted(to_remove)
        logger.info(
            "subscription_sync: -{} unsubs: {}",
            len(rem_list),
            _format_ticker_list(rem_list),
        )
        try:
            await ws_client.unsubscribe(rem_list)
            metrics.TRADING_SUBSCRIPTION_UNSUBS_TOTAL.inc(len(rem_list))
        except Exception as exc:
            logger.exception("subscription_sync: ws.unsubscribe failed: {}", exc)
            metrics.record_error("trading", "subscription_sync_unsubscribe")

    if not to_add and not to_remove:
        logger.debug("subscription_sync: in sync ({} tickers)", len(current))

    metrics.heartbeat("trading.subscription_sync")


async def sync_loop(
    rc: RedisClient,
    ws_client: KalshiWSClient,
    interval_seconds: int | None = None,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Run subscription reconciliation forever (or until `stop_event` fires)."""
    interval = interval_seconds or getattr(
        settings, "SUBSCRIPTION_SYNC_INTERVAL_SEC", 60
    )
    logger.info("subscription_sync: loop started (interval={}s)", interval)
    while True:
        if stop_event is not None and stop_event.is_set():
            logger.info("subscription_sync: stop_event set, exiting loop")
            return
        await reconcile_once(rc, ws_client)
        try:
            if stop_event is not None:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
                return
            await asyncio.sleep(interval)
        except TimeoutError:
            continue
