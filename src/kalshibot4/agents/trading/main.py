"""Agent 2 (Trading) entrypoint.

Brings up the hot-path process on EC2 t3.medium:

  1. Reconstruct state from Redis (`startup.reconstruct_state`).
  2. Start the Prometheus `/metrics` server on :9102.
  3. Connect `KalshiWSClient` and subscribe to the reconstructed tickers.
  4. Concurrently run:
       * `ws_client.listen()` — orderbook / trade / fill callbacks.
       * `position_sync.sync_loop()` — 60 s reconciliation.
       * `snapshot_writer.hourly_snapshot_loop()` — hourly S3 snapshot.
  5. On SIGINT/SIGTERM: flip the shutdown event, stop the WS, let
     in-flight decision tasks settle, flush a final snapshot, exit.
"""

from __future__ import annotations

import asyncio
import signal
from contextlib import suppress

from loguru import logger

from kalshibot4.agents.trading import position_sync, snapshot_writer, startup
from kalshibot4.agents.trading.decision_pipeline import build_default_context
from kalshibot4.agents.trading.ws_handler import WSHandler
from kalshibot4.shared.config import settings
from kalshibot4.shared.kalshi.ws import KalshiWSClient
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

METRICS_PORT = 9102


async def main() -> None:
    """Run Agent 2 until SIGTERM/SIGINT."""
    logger.info("trading: starting (DRY_RUN={})", settings.DRY_RUN)

    rc = RedisClient.from_settings()
    s3 = S3Client.from_settings()
    # Issue #17: orderbook snapshot bucket may differ from the primary
    # durable-state bucket. Build a dedicated client only if they differ.
    orderbook_bucket = settings.ORDERBOOK_S3_BUCKET or settings.S3_BUCKET
    orderbook_s3 = (
        s3
        if orderbook_bucket == settings.S3_BUCKET
        else S3Client.from_settings(bucket=orderbook_bucket)
    )

    # 1. Reconstruct state --------------------------------------------------
    tickers, live_state = await startup.reconstruct_state(rc)
    logger.info(
        "trading: hydrated — {} tickers, balance={}c, daily_pnl={}c",
        len(tickers),
        live_state.current_balance_cents,
        live_state.daily_pnl_cents,
    )

    # 2. Prometheus ---------------------------------------------------------
    metrics.start_metrics_server(METRICS_PORT)
    metrics.TRADING_BANKROLL_CENTS.set(live_state.current_balance_cents)
    metrics.TRADING_DAILY_PNL_CENTS.set(live_state.daily_pnl_cents)
    metrics.heartbeat("trading")

    # 3. Decision context + WS client --------------------------------------
    context = build_default_context(rc)
    handler = WSHandler(context=context, redis_client=rc, s3_client=s3)

    ws_client = KalshiWSClient(
        on_orderbook=handler.on_orderbook,
        on_trade=handler.on_trade,
        on_fill=handler.on_fill,
    )

    stop_event = asyncio.Event()
    _install_signal_handlers(stop_event)

    async def run_ws() -> None:
        try:
            await ws_client.connect()
            if tickers:
                await ws_client.subscribe(sorted(tickers))
            await ws_client.listen()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("ws_client.listen crashed: {}", exc)
            metrics.record_error("trading", "ws_client")

    # 4. Concurrent loops ---------------------------------------------------
    ws_task = asyncio.create_task(run_ws(), name="ws")
    position_task = asyncio.create_task(
        position_sync.sync_loop(rc, stop_event=stop_event),
        name="position_sync",
    )
    snapshot_task = asyncio.create_task(
        snapshot_writer.hourly_snapshot_loop(rc, s3, stop_event=stop_event),
        name="snapshot",
    )
    orderbook_snapshot_task = asyncio.create_task(
        snapshot_writer.orderbook_snapshot_loop(handler, orderbook_s3, stop_event=stop_event),
        name="orderbook_snapshot",
    )

    logger.info("trading: event loop running")

    await stop_event.wait()
    logger.info("trading: stop_event fired, beginning graceful shutdown")

    # 5. Graceful shutdown --------------------------------------------------
    await ws_client.stop()
    await handler.shutdown()

    # Final snapshot before exit.
    try:
        await snapshot_writer.write_snapshot(rc, s3)
    except Exception as exc:
        logger.exception("trading: final snapshot failed: {}", exc)

    for task in (ws_task, position_task, snapshot_task, orderbook_snapshot_task):
        task.cancel()
    with suppress(asyncio.CancelledError, Exception):
        await asyncio.gather(
            ws_task,
            position_task,
            snapshot_task,
            orderbook_snapshot_task,
            return_exceptions=True,
        )

    logger.info("trading: shutdown complete")


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            # Windows / signal handlers unsupported — tests will call
            # `stop_event.set()` directly.
            logger.debug("Could not install handler for {}", sig)


def run() -> None:
    """Console-script entrypoint (see pyproject `[project.scripts]`)."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
