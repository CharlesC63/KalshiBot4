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
from datetime import UTC

from loguru import logger

from kalshibot4.agents.trading import (
    alpha_health,
    decision_pipeline,
    discovery_sync,
    position_sync,
    reconcile,
    snapshot_writer,
    startup,
    subscription_sync,
)
from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.agents.trading.decision_pipeline import build_default_context
from kalshibot4.agents.trading.exit_manager import ExitManager
from kalshibot4.agents.trading.ws_handler import WSHandler
from kalshibot4.shared.aws.cloudwatch import CloudWatchClient
from kalshibot4.shared.config import settings
from kalshibot4.shared.kalshi import client as kalshi_client
from kalshibot4.shared.kalshi.ws import KalshiWSClient
from kalshibot4.shared.metrics import ops_cloudwatch as ops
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

    # 2. Prometheus ---------------------------------------------------------
    # Boot the metrics endpoint BEFORE the alpha-health gate so the
    # `kb4_alpha_portfolio_healthy=0` signal is visible to scrapers even
    # while the bot is parked waiting for healthy weights.
    metrics.start_metrics_server(METRICS_PORT)

    stop_event = asyncio.Event()
    _install_signal_handlers(stop_event)

    # 1a. Alpha portfolio self-heal gate ------------------------------------
    # Refuse to enter the trading loop if the live alpha_weights:* portfolio
    # is degenerate (active<4 or sum_abs<0.5). Blocks (does NOT crash) so
    # systemd does not enter a restart loop. See alpha_health.py.
    await alpha_health.assert_alpha_healthy_or_block(rc, stop_event=stop_event)
    if stop_event.is_set():
        logger.warning(
            "trading: stop_event set during alpha-health gate; aborting startup"
        )
        return

    # 1. Reconstruct state --------------------------------------------------
    tickers, live_state = await startup.reconstruct_state(rc)
    logger.info(
        "trading: hydrated — {} tickers, balance={}c, daily_pnl={}c",
        len(tickers),
        live_state.current_balance_cents,
        live_state.daily_pnl_cents,
    )

    # 2b. Prometheus gauges (server already up from step 2) ----------------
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
    # Defect E: late-bind the WS client into the handler so its
    # `mark_lookup` can resolve mid-prices for the equity/Kelly path.
    handler.attach_ws_client(ws_client)

    # `stop_trading_event` is flipped by the alpha watchdog when the live
    # weights become degenerate mid-run; flipping `stop_event` triggers
    # graceful shutdown via the existing wait below.
    stop_trading_event = asyncio.Event()
    # FIX-R1 (kb4_round2): bind the event onto the decision context
    # so `_decide_and_execute_inner` short-circuits on watchdog trip.
    # Round-1 wired the producer (alpha_health.py sets this); round-2
    # wires the consumer (decision_pipeline reads it). Without this
    # attribute assignment the pause is purely cosmetic.
    context.stop_trading_event = stop_trading_event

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
    # Finding B (2026-04-21 audit): hourly reconcile of bankroll & positions
    # against Kalshi REST. Without this, `bankroll_cents` diverges silently
    # every time a market settles (no WS event on settlement).
    reconcile_task = asyncio.create_task(
        reconcile.run_reconcile_loop(
            rc,
            stop_event=stop_event,
            get_mark_fn=handler.mark_lookup,
        ),
        name="reconcile",
    )
    # Defect A: periodic Kalshi-REST cross-check of `pending_orders:*`.
    # Closes the WS-miss gap (a fill or cancel that never reaches us)
    # which would otherwise pin a ticker forever in the dedup gate.
    pending_orders_sync_task = asyncio.create_task(
        _pending_orders_sync_loop(rc, stop_event=stop_event),
        name="pending_orders_sync",
    )
    # FIX-R5 (kb4_round2): stale resting-order cancel-on-close sweep.
    stale_resting_orders_task = asyncio.create_task(
        _stale_resting_orders_loop(rc, stop_event=stop_event),
        name="stale_resting_orders",
    )
    # Track L — Exit Manager. 30s cadence, kill-switch gated (Redis key
    # `exit_manager_enabled`, default False). Default dry-run for the 7-day
    # rehearsal period; flip via env `EXIT_MANAGER_DRY_RUN=false`.
    exit_manager = ExitManager(context=context, redis_client=rc, s3_client=s3)
    exit_manager_task = asyncio.create_task(
        exit_manager.loop(stop_event=stop_event),
        name="exit_manager",
    )
    # Fix: WS subscription was set once at boot and never refreshed, handcuffing
    # the bot to boot-time tickers (APR24 only on 2026-04-24). This loop diffs
    # Redis `active_tickers` vs WS subs every 60s and pushes additions/removals.
    subscription_sync_task = asyncio.create_task(
        subscription_sync.sync_loop(rc, ws_client, stop_event=stop_event),
        name="subscription_sync",
    )
    # Autonomy: pull open markets from Kalshi REST every 5 min so new daily
    # series (APR25, APR26, ...) flow into `active_tickers` without an
    # external ingestion service.
    discovery_sync_task = asyncio.create_task(
        discovery_sync.sync_loop(rc, stop_event=stop_event),
        name="discovery_sync",
    )
    # KB4 P0 hardening (2026-05-02): in-loop alpha-portfolio watchdog. Flips
    # `stop_trading_event` ONLY — used to PAUSE the decision pipeline so the
    # bot stops opening NEW trades while the live weights are degenerate.
    # We deliberately do NOT bridge to `stop_event.set()`: the previous
    # `_bridge_watchdog_to_shutdown` exited the process cleanly (status 0),
    # and combined with `Restart=on-failure` left the bot parked indefinitely
    # (62-min outage on 2026-05-02). Now: process stays alive, watchdog
    # debounces, and recovery auto-clears `stop_trading_event`.
    async def _run_alpha_watchdog() -> None:
        await alpha_health.alpha_watchdog_loop(
            rc,
            stop_trading_event,
            stop_event=stop_event,
        )

    alpha_watchdog_task = asyncio.create_task(
        _run_alpha_watchdog(), name="alpha_watchdog"
    )

    # Observability-alarms (P0.7): mirror trading liveness / risk signals into
    # CloudWatch so the SNS-backed alarms (kb4-trading-heartbeat,
    # kb4-no-forecast-rate, kb4-daily-pnl-drawdown) can page. The Prometheus
    # stack alone pages nobody — this loop is what makes the stalled-trader
    # failure visible.
    ops_metrics_task = asyncio.create_task(
        _ops_metrics_loop(rc, stop_event=stop_event), name="ops_metrics"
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

    for task in (
        ws_task,
        position_task,
        snapshot_task,
        orderbook_snapshot_task,
        reconcile_task,
        pending_orders_sync_task,
        exit_manager_task,
        subscription_sync_task,
        discovery_sync_task,
        alpha_watchdog_task,
        stale_resting_orders_task,
        ops_metrics_task,
    ):
        task.cancel()
    with suppress(asyncio.CancelledError, Exception):
        await asyncio.gather(
            ws_task,
            position_task,
            snapshot_task,
            orderbook_snapshot_task,
            reconcile_task,
            pending_orders_sync_task,
            exit_manager_task,
            subscription_sync_task,
            discovery_sync_task,
            alpha_watchdog_task,
            stale_resting_orders_task,
            ops_metrics_task,
            return_exceptions=True,
        )

    logger.info("trading: shutdown complete")


async def _pending_orders_sync_loop(
    rc: RedisClient,
    stop_event: asyncio.Event,
    interval_seconds: int = 60,
) -> None:
    """Defect A: periodic rebuild of `pending_orders:*` from Kalshi REST.

    Every `interval_seconds`, pull the authoritative resting-order list
    from Kalshi and rewrite the per-ticker SET keys. This closes the
    WS-miss gap: a fill or cancel that never lands in our `on_fill`
    handler would otherwise pin the ticker in the dedup gate forever.
    """
    logger.info("pending_orders_sync: loop started (interval={}s)", interval_seconds)
    while True:
        if stop_event.is_set():
            logger.info("pending_orders_sync: stop_event set, exiting loop")
            return
        try:
            orders = await asyncio.to_thread(
                kalshi_client.get_orders, "resting", None
            )
            await asyncio.to_thread(
                rsr.rebuild_pending_orders_from_kalshi, rc, orders or []
            )
        except Exception as exc:
            logger.warning("pending_orders_sync: iteration failed: {}", exc)
            metrics.record_error("trading", "pending_orders_sync")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            return
        except TimeoutError:
            continue


async def _stale_resting_orders_loop(
    rc: RedisClient,
    stop_event: asyncio.Event,
    interval_seconds: int = 300,
    grace_seconds: int = 600,  # FIX-R3B-1: shorten grace; Kalshi auto-cancels on close, 10min plenty
) -> None:
    """FIX-R5 (kb4_round2): stale resting-order cancel-on-close sweep.

    Every `interval_seconds`, pull all resting orders from Kalshi REST
    and cancel any whose market is past close (status in
    {closed, settled, expired}) or whose `close_time + grace_seconds`
    is in the past. Closes the failure mode where a resting order
    survives a market close and pins the dedup gate forever.

    NOTE: this is a SAFETY NET, not the primary cleanup path. Kalshi
    auto-cancels resting orders shortly after a market closes; this
    loop covers the race where our `pending_orders` set still references
    the order after Kalshi has moved on.
    """
    from datetime import datetime
    logger.info(
        "stale_resting_orders: loop started (interval={}s, grace={}s)",
        interval_seconds,
        grace_seconds,
    )
    while True:
        if stop_event.is_set():
            logger.info("stale_resting_orders: stop_event set, exiting loop")
            return
        try:
            orders = await asyncio.to_thread(
                kalshi_client.get_orders, "resting", None
            )
            now = datetime.now(UTC)
            cancelled = 0
            for o in orders or []:
                ticker = getattr(o, "ticker", "")
                order_id = getattr(o, "order_id", "")
                if not ticker or not order_id:
                    continue
                try:
                    mkt_data = await asyncio.to_thread(
                        kalshi_client._request, "GET", f"/markets/{ticker}"
                    )
                except Exception as exc:
                    logger.debug(
                        "stale_resting_orders: market fetch failed for {}: {}",
                        ticker, exc,
                    )
                    continue
                mkt = mkt_data.get("market", {}) if isinstance(mkt_data, dict) else {}
                status = (mkt.get("status") or "").lower()
                close_str = mkt.get("close_time") or ""
                close_dt = None
                if close_str:
                    try:
                        close_dt = datetime.fromisoformat(close_str.replace("Z", "+00:00"))
                    except Exception:
                        close_dt = None
                terminal = status in {"closed", "settled", "expired", "cancelled"}
                past_grace = (
                    close_dt is not None
                    and (now - close_dt).total_seconds() > grace_seconds
                )
                if not (terminal or past_grace):
                    continue
                try:
                    ok = await asyncio.to_thread(kalshi_client.cancel_order, order_id)
                except Exception as exc:
                    logger.warning(
                        "stale_resting_orders: cancel raised for {} on {}: {}",
                        order_id, ticker, exc,
                    )
                    continue
                if ok:
                    cancelled += 1
                    logger.warning(
                        "stale_resting_orders: cancelled {} on {} "
                        "(status={}, close_time={}, age_past_close={}s)",
                        order_id, ticker, status, close_str,
                        int((now - close_dt).total_seconds()) if close_dt else -1,
                    )
                    try:
                        side_lbl = (getattr(o, "side", "") or "").lower() or "unknown"
                        # Mirror placement label scheme: e.g. buy_yes / buy_no.
                        action_lbl = (getattr(o, "action", "buy") or "buy").lower()
                        metrics.TRADING_ORDERS_TOTAL.labels(
                            side=f"{action_lbl}_{side_lbl}" if side_lbl in ("yes", "no") else side_lbl,
                            outcome="cancelled_stale_close",
                        ).inc()
                    except Exception:
                        pass
                    # Eagerly drop from Redis so the dedup gate clears
                    # before the next pending_orders_sync iteration.
                    try:
                        await asyncio.to_thread(
                            rsr.remove_pending_order, rc, ticker, order_id
                        )
                    except Exception as exc:
                        logger.debug(
                            "stale_resting_orders: redis cleanup failed for {} on {}: {}",
                            order_id, ticker, exc,
                        )
            if cancelled:
                logger.info(
                    "stale_resting_orders: swept cycle, cancelled={}", cancelled
                )
        except Exception as exc:
            logger.warning("stale_resting_orders: iteration failed: {}", exc)
            metrics.record_error("trading", "stale_resting_orders")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            return
        except TimeoutError:
            continue



async def _ops_metrics_loop(
    rc: RedisClient,
    stop_event: asyncio.Event,
    interval_seconds: int | None = None,
) -> None:
    """Observability-alarms (P0.7): periodic trading liveness/risk -> CloudWatch.

    Every ``CLOUDWATCH_OPS_FLUSH_SEC`` (default 60s) this loop:
      * bumps the Prometheus ``trading`` heartbeat (for Grafana), and
      * mirrors heartbeat + daily PnL + equity drawdown + gating-reject count
        into ``KB4/Trading`` so the SNS-backed alarms can fire.

    The hot path stays Prometheus-only; this is the single place the trading
    agent touches CloudWatch. If the process or this loop dies, the datapoints
    stop and the breaching alarms page — which is the entire point. Emission is
    best-effort (the CloudWatchClient swallows boto3 errors), so a CloudWatch or
    IAM problem can never crash trading.

    Gated by ``CLOUDWATCH_OPS_METRICS_ENABLED`` (default True); when off the loop
    exits immediately and behaviour reverts to Prometheus-only.
    """
    if not settings.CLOUDWATCH_OPS_METRICS_ENABLED:
        logger.info("ops_metrics: disabled (CLOUDWATCH_OPS_METRICS_ENABLED=false)")
        return
    interval = interval_seconds or max(5, int(settings.CLOUDWATCH_OPS_FLUSH_SEC))
    try:
        cw = CloudWatchClient.from_settings(namespace=ops.NS_TRADING)
    except Exception as exc:
        # Never let client init crash the agent — degrade to no ops metrics
        # (the breaching alarms then page on the missing heartbeat).
        logger.warning("ops_metrics: CloudWatch client init failed, disabling: {}", exc)
        return
    logger.info("ops_metrics: loop started (interval={}s, namespace={})", interval, ops.NS_TRADING)
    while not stop_event.is_set():
        try:
            metrics.heartbeat("trading")  # Prometheus liveness (P0.7: in the loop)
            daily_pnl, _equity, drawdown_pct = await asyncio.to_thread(
                rsr.read_drawdown_snapshot, rc
            )
            rejects = decision_pipeline.drain_gating_reject_count()
            ops.emit_trading_ops(
                cw,
                daily_pnl_cents=daily_pnl,
                equity_drawdown_pct=drawdown_pct,
                gating_reject_count=rejects,
            )
        except Exception as exc:
            logger.warning("ops_metrics: iteration failed: {}", exc)
            metrics.record_error("trading", "ops_metrics")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
            return
        except TimeoutError:
            continue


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
