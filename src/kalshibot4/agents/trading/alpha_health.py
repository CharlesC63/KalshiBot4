"""Alpha portfolio self-heal gate (KB4 ops hardening, Apr 2026).

The trading agent must refuse to enter (or continue) the trading loop
when the live ``alpha_weights:*`` portfolio in Redis is degenerate —
either too few signals are active, or the sum of |weight| is too low to
produce a meaningful score. Without this gate, a wiped Redis (or a
half-applied alpha-weights run) would let the bot trade with effectively
zero signal, which is what bit us on 2026-04-25.

Public API
----------
* :func:`evaluate_alpha_portfolio` — pure scan of Redis; returns
  ``AlphaHealth`` (active_count, sum_abs_weights, source_tag, healthy).
* :func:`assert_alpha_healthy_or_block` — startup gate. Blocks (sleep+log
  every 60s) until the portfolio becomes healthy. Does NOT raise, so
  systemd does not restart-loop the service.
* :func:`alpha_watchdog_loop` — long-running watchdog that re-evaluates
  every 5 minutes and flips ``stop_trading_event`` when degenerate.

Health rule (matches the ops brief):
    healthy iff active_count >= 4 AND sum_abs_weights >= 0.5
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from loguru import logger

from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.redis.client import RedisClient

MIN_ACTIVE_COUNT = 4
MIN_SUM_ABS_WEIGHTS = 0.5

# Watchdog cadence inside the trading loop.
WATCHDOG_INTERVAL_SECONDS = 300

# De-bounce: require N consecutive bad readings before tripping the
# stop_trading_event. With WATCHDOG_INTERVAL_SECONDS=300 (5 min between
# evaluations) you'd want a smaller cadence; the watchdog uses
# UNHEALTHY_TRIPS_REQUIRED separately so that even at 60s cadence we
# debounce ~3 minutes. Reset on any healthy read.
UNHEALTHY_TRIPS_REQUIRED = 3

# Cadence of the "still unhealthy" log emitted while blocking on startup.
BLOCK_LOG_INTERVAL_SECONDS = 60


@dataclass(frozen=True)
class AlphaHealth:
    """Result of one ``alpha_weights:*`` scan."""

    active_count: int
    sum_abs_weights: float
    source_tag: str
    healthy: bool

    def message(self) -> str:
        return (
            f"active={self.active_count} "
            f"sum_abs={self.sum_abs_weights:.4f} "
            f"source={self.source_tag or '-'}"
        )


def evaluate_alpha_portfolio(rc: RedisClient) -> AlphaHealth:
    """Scan ``alpha_weights:*`` and compute the health snapshot.

    A signal counts as *active* when its ``weight`` is non-zero. We do
    NOT trust the ``is_active`` boolean alone — a probation flag with a
    zero weight contributes nothing to a trade decision, so the portfolio
    is effectively dead even if the boolean says otherwise. Conversely a
    truthy weight is what the trading loop will actually use.

    The "source tag" reported is the most common ``source`` field across
    the active signals, which is the one ops cares about (it tells us
    which IC backtest / miner run produced the live weights).
    """
    records = rc.get_all_alpha_weights()
    active_count = 0
    sum_abs = 0.0
    source_counts: dict[str, int] = {}
    for _sid, rec in records.items():
        try:
            w = float(getattr(rec, "weight", 0.0) or 0.0)
        except (TypeError, ValueError):
            w = 0.0
        if w != 0.0:
            active_count += 1
            src = (getattr(rec, "source", "") or "").strip()
            if src:
                source_counts[src] = source_counts.get(src, 0) + 1
        sum_abs += abs(w)

    source_tag = ""
    if source_counts:
        source_tag = max(source_counts.items(), key=lambda kv: kv[1])[0]

    healthy = (
        active_count >= MIN_ACTIVE_COUNT and sum_abs >= MIN_SUM_ABS_WEIGHTS
    )

    # Always publish the gauges so dashboards/alerts see fresh values.
    metrics.ALPHA_ACTIVE_COUNT.set(active_count)
    metrics.ALPHA_SUM_ABS_WEIGHTS.set(sum_abs)
    metrics.ALPHA_PORTFOLIO_HEALTHY.set(1 if healthy else 0)

    return AlphaHealth(
        active_count=active_count,
        sum_abs_weights=sum_abs,
        source_tag=source_tag,
        healthy=healthy,
    )


async def assert_alpha_healthy_or_block(
    rc: RedisClient,
    *,
    block_log_interval_seconds: int = BLOCK_LOG_INTERVAL_SECONDS,
    stop_event: asyncio.Event | None = None,
) -> AlphaHealth:
    """Startup gate. Returns once the portfolio is healthy.

    If healthy on first read, logs an INFO line and returns. Otherwise
    logs a CRITICAL line, parks on a 60s loop re-checking Redis, and
    returns only when the portfolio recovers (or ``stop_event`` fires).

    We deliberately do NOT raise: systemd has ``Restart=on-failure``,
    and a hard exit here would create a tight restart loop. Blocking
    keeps the process alive (so SSM/Prometheus/operator interventions
    still work) while refusing to trade.
    """
    health = evaluate_alpha_portfolio(rc)
    if health.healthy:
        logger.info("alpha_portfolio_healthy {}", health.message())
        return health

    logger.critical("alpha_portfolio_unhealthy {}", health.message())
    while True:
        if stop_event is not None and stop_event.is_set():
            logger.warning(
                "alpha_portfolio_unhealthy: stop_event fired while blocking; "
                "exiting wait loop without trading"
            )
            return health
        try:
            if stop_event is not None:
                await asyncio.wait_for(
                    stop_event.wait(), timeout=block_log_interval_seconds
                )
                # stop_event fired during the wait
                continue
            await asyncio.sleep(block_log_interval_seconds)
        except TimeoutError:
            pass
        health = evaluate_alpha_portfolio(rc)
        if health.healthy:
            logger.info(
                "alpha_portfolio_recovered {}", health.message()
            )
            return health
        logger.critical("alpha_portfolio_unhealthy {}", health.message())


async def alpha_watchdog_loop(
    rc: RedisClient,
    stop_trading_event: asyncio.Event,
    *,
    stop_event: asyncio.Event,
    interval_seconds: int = WATCHDOG_INTERVAL_SECONDS,
) -> None:
    """Long-running watchdog: flips ``stop_trading_event`` if weights wipe.

    Runs on the same shutdown discipline as the other trading sub-loops.
    The trading agent's decision pipeline is expected to gate on
    ``stop_trading_event.is_set()`` (same as the existing kill-switch
    plumbing) — when this watchdog flips it, the bot stops opening new
    positions; when health returns, the watchdog clears it again.
    """
    logger.info(
        "alpha_watchdog: loop started (interval={}s, trips_required={})",
        interval_seconds,
        UNHEALTHY_TRIPS_REQUIRED,
    )
    last_state_healthy: bool | None = None
    consecutive_unhealthy = 0
    while True:
        if stop_event.is_set():
            logger.info("alpha_watchdog: stop_event set, exiting loop")
            return
        # KB4 P0 hardening (2026-05-02): wrap evaluate_alpha_portfolio in
        # try/except. Treat transient Redis / scan errors as "unknown" —
        # do NOT count them as unhealthy reads (would trip on a network
        # blip) AND do NOT clear the unhealthy counter (would mask a real
        # outage that's also dropping packets).
        try:
            health = evaluate_alpha_portfolio(rc)
        except Exception as exc:  # noqa: BLE001 — must not crash trading
            logger.warning(
                "alpha_watchdog: evaluate failed (treating as unknown, "
                "de-bounce counter unchanged): {}",
                exc,
            )
            metrics.record_error("trading", "alpha_watchdog")
        else:
            if health.healthy:
                if consecutive_unhealthy > 0:
                    logger.info(
                        "alpha_watchdog: healthy read — resetting "
                        "unhealthy counter (was {})",
                        consecutive_unhealthy,
                    )
                consecutive_unhealthy = 0
                if last_state_healthy is False:
                    logger.info(
                        "alpha_portfolio_recovered {}", health.message()
                    )
                    stop_trading_event.clear()
                last_state_healthy = True
            else:
                consecutive_unhealthy += 1
                logger.critical(
                    "alpha_portfolio_unhealthy {} (consecutive_unhealthy={}/{})",
                    health.message(),
                    consecutive_unhealthy,
                    UNHEALTHY_TRIPS_REQUIRED,
                )
                if (
                    consecutive_unhealthy >= UNHEALTHY_TRIPS_REQUIRED
                    and not stop_trading_event.is_set()
                ):
                    logger.critical(
                        "alpha watchdog tripped — pausing trading after "
                        "{} consecutive unhealthy reads",
                        consecutive_unhealthy,
                    )
                    stop_trading_event.set()
                last_state_healthy = False
        try:
            await asyncio.wait_for(
                stop_event.wait(), timeout=interval_seconds
            )
            return
        except TimeoutError:
            continue
