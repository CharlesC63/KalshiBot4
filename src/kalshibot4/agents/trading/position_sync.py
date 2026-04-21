"""Position reconciliation loop (60s cadence).

Every `POSITION_SYNC_INTERVAL_SEC` we:

  1. Fetch `get_positions()` from Kalshi REST.
  2. Update `held_positions` (Redis SET, owned by this loop) to match.
  3. If Kalshi has a ticker we don't track — add it to `active_tickers`.
  4. If a ticker we previously held is no longer at Kalshi — remove it
     from `active_tickers` and arm an exit cooldown so we don't instantly
     re-enter.
  5. Update the `kb4_trading_open_positions` gauge.

`active_tickers` is the WS subscription universe, owned jointly by
`market_discovery` (ingestion) and this loop. To avoid position_sync
evicting markets that were *discovered* but never *held*, we only remove
a ticker from `active_tickers` if it was previously in `held_positions`
(i.e., we actually held the position and it has now closed).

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


HELD_POSITIONS_KEY = "held_positions"


def _get_held_positions(rc: RedisClient) -> set[str]:
    """Return the set of tickers currently recorded as held."""
    raw = rc.conn.smembers(HELD_POSITIONS_KEY)
    return {t.decode() if isinstance(t, bytes) else t for t in raw}


def _replace_held_positions(rc: RedisClient, tickers: set[str]) -> None:
    """Overwrite `held_positions` with the exact set provided."""
    pipe = rc.conn.pipeline()
    pipe.delete(HELD_POSITIONS_KEY)
    if tickers:
        pipe.sadd(HELD_POSITIONS_KEY, *tickers)
    pipe.execute()


async def reconcile_once(rc: RedisClient) -> None:
    """One pass of position reconciliation.

    Semantics: `active_tickers` is a WS subscription universe populated by
    `market_discovery`; `held_positions` is the subset of those we have
    real exposure to. This loop only evicts tickers from `active_tickers`
    that *were* in `held_positions` last cycle — preventing us from purging
    freshly-discovered markets we never held.
    """
    try:
        positions = await asyncio.to_thread(kalshi_client.get_positions)
    except Exception as exc:
        logger.exception("position_sync: get_positions failed: {}", exc)
        metrics.record_error("trading", "position_sync_fetch")
        return

    live_tickers = {p.ticker for p in positions if p.contracts > 0}
    try:
        tracked = await asyncio.to_thread(rc.get_active_tickers)
        previously_held = await asyncio.to_thread(_get_held_positions, rc)
    except Exception as exc:
        logger.exception("position_sync: Redis read failed: {}", exc)
        metrics.record_error("trading", "position_sync_redis_read")
        return

    # Any Kalshi holding not in our WS subscription set is added so we can
    # see its book and manage the exit.
    new = live_tickers - tracked
    # Tickers we held last cycle that are no longer at Kalshi — these closed.
    closed = previously_held - live_tickers

    if new:
        logger.info("position_sync: discovered {} new open positions: {}", len(new), sorted(new))
        try:
            await asyncio.to_thread(rc.add_active_tickers, list(new))
        except Exception as exc:
            logger.exception("position_sync: add_active_tickers failed: {}", exc)
            metrics.record_error("trading", "position_sync_redis_add")

    if closed:
        logger.info("position_sync: {} positions closed at Kalshi: {}", len(closed), sorted(closed))
        for ticker in closed:
            try:
                await asyncio.to_thread(rsr.remove_active_ticker, rc, ticker)
                # 60s exit cooldown before we'd consider re-entering.
                await asyncio.to_thread(rsr.set_exit_cooldown, rc, ticker, 60)
            except Exception as exc:
                logger.exception("position_sync: cleanup for {} failed: {}", ticker, exc)
                metrics.record_error("trading", "position_sync_redis_del")

    # Record the authoritative set of currently-held tickers so next cycle
    # can distinguish "closed" (previously held) from "never held".
    try:
        await asyncio.to_thread(_replace_held_positions, rc, live_tickers)
    except Exception as exc:
        logger.exception("position_sync: replace_held_positions failed: {}", exc)
        metrics.record_error("trading", "position_sync_redis_held")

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
