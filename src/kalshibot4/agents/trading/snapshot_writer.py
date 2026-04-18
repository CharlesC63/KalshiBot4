"""Hourly risk-state snapshots + per-fill trade append.

Two coroutines:

* `hourly_snapshot_loop(rc, s3)` — runs forever, every hour builds a
  `RiskStateSnapshot` from Redis and writes it to
  `risk_state/daily_{date}.json` in S3. Survives S3 failures (logs +
  retries next hour).
* `append_trade(record, rc, s3)` — called from the fill handler in
  `ws_handler.py`. Writes to BOTH Redis `trades_log` (ring-buffered,
  100 deep) and S3 `trade_history/{today}.jsonl`.

Every external call goes through `asyncio.to_thread` because
`RedisClient` and `S3Client` are sync.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime

from loguru import logger

from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.models import RiskStateSnapshot, TradeRecord
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

HOUR_SECONDS = 3600


async def append_trade(
    record: TradeRecord,
    rc: RedisClient,
    s3: S3Client,
    today: date | None = None,
) -> None:
    """Write a trade fill to Redis `trades_log` AND S3 `trade_history`.

    Both writes are best-effort — a failure on one side is logged but
    does not block the other. Agent 2 keeps running.
    """
    day = today or datetime.now(tz=UTC).date()
    day_str = day.isoformat()

    async def _redis_write() -> None:
        try:
            await asyncio.to_thread(rc.append_trade, record)
        except Exception as exc:
            logger.exception("append_trade: Redis write failed for {}: {}", record.trade_id, exc)
            metrics.record_error("trading", "snapshot_writer_redis")

    async def _s3_write() -> None:
        try:
            await asyncio.to_thread(s3.append_trade_record, record, day_str)
        except Exception as exc:
            logger.exception("append_trade: S3 write failed for {}: {}", record.trade_id, exc)
            metrics.record_error("trading", "snapshot_writer_s3")

    await asyncio.gather(_redis_write(), _s3_write())


async def write_snapshot(
    rc: RedisClient,
    s3: S3Client,
    now: datetime | None = None,
) -> RiskStateSnapshot:
    """Build one `RiskStateSnapshot` and write it to S3. Returns the snapshot."""
    stamp = now or datetime.now(tz=UTC)
    state = await asyncio.to_thread(rsr.rebuild_live_risk_state, rc)

    # Per-city bracket counts for today.
    brackets: dict[str, int] = {}
    for city in state.city_deployed_cents:
        cnt = await asyncio.to_thread(rc.get_city_bracket, city, stamp.date().isoformat())
        if cnt:
            brackets[f"{city}:{stamp.date().isoformat()}"] = cnt

    snapshot = RiskStateSnapshot(
        snapshot_utc=stamp.isoformat(),
        bankroll_cents=state.current_balance_cents,
        daily_pnl_cents=state.daily_pnl_cents,
        weekly_pnl_cents=state.weekly_pnl_cents,
        consecutive_losses=state.consecutive_losses,
        paused_until=state.paused_until,
        city_deployed_cents=dict(state.city_deployed_cents),
        city_date_brackets=brackets,
    )
    try:
        await asyncio.to_thread(s3.put_risk_state, snapshot, stamp.date().isoformat())
        logger.info(
            "snapshot: wrote risk_state/daily_{}.json (balance={}c, daily_pnl={}c)",
            stamp.date().isoformat(),
            snapshot.bankroll_cents,
            snapshot.daily_pnl_cents,
        )
    except Exception as exc:
        logger.exception("snapshot: S3 write failed: {}", exc)
        metrics.record_error("trading", "snapshot_writer_s3")
    return snapshot


async def hourly_snapshot_loop(
    rc: RedisClient,
    s3: S3Client,
    interval_seconds: int = HOUR_SECONDS,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Run forever (or until `stop_event` fires), snapshotting once per hour."""
    logger.info("snapshot_writer: hourly loop started (interval={}s)", interval_seconds)
    while True:
        if stop_event is not None and stop_event.is_set():
            logger.info("snapshot_writer: stop_event set, exiting loop")
            return
        try:
            await write_snapshot(rc, s3)
        except Exception as exc:
            logger.exception("snapshot_writer: loop iteration failed: {}", exc)
            metrics.record_error("trading", "snapshot_writer_loop")
        try:
            if stop_event is not None:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
                return
            await asyncio.sleep(interval_seconds)
        except TimeoutError:
            # Normal path — loop again.
            continue
