"""Hourly risk-state snapshots + per-fill trade append + 1Hz orderbook log.

Coroutines:

* `hourly_snapshot_loop(rc, s3)` — runs forever, every hour builds a
  `RiskStateSnapshot` from Redis and writes it to
  `risk_state/daily_{date}.json` in S3. Survives S3 failures (logs +
  retries next hour).
* `append_trade(record, rc, s3)` — called from the fill handler in
  `ws_handler.py`. Writes to BOTH Redis `trades_log` (ring-buffered,
  100 deep) and S3 `trade_history/{today}.jsonl`.
* `orderbook_snapshot_loop(handler, s3)` — Issue #17: samples
  `WSHandler._latest` every second and appends one parquet row per
  tracked temperature market to
  `orderbook_snapshots/{date}/{ticker}/{HH}.parquet` in the orderbook
  bucket. Hourly rollup keys (#26) cap each parquet at ~3600 rows so
  the read-modify-write append stays constant-time. Never raises;
  per-market S3 failures are isolated.

Every external call goes through `asyncio.to_thread` because
`RedisClient` and `S3Client` are sync.
"""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

from loguru import logger

from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.shared.kalshi.client import Orderbook
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.models import RiskStateSnapshot, TradeRecord
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

if TYPE_CHECKING:
    from kalshibot4.agents.trading.ws_handler import WSHandler

HOUR_SECONDS = 3600
ORDERBOOK_SNAPSHOT_INTERVAL_SECONDS = 1.0

# --- Tracked temperature markets (Issue #17) ------------------------------
# 15 station series (ICAO-derived) x 7 Kalshi strikes = 105 markets.
TRACKED_STATION_PREFIXES: frozenset[str] = frozenset(
    {
        # Each entry is the (HIGH|LOW) prefix after the optional KX token
        # used in Kalshi tickers — see `shared.settlement.parsing`.
        "HIGHNY",
        "LOWNY",
        "HIGHCHI",
        "LOWCHI",
        "HIGHHOU",
        "LOWHOU",
        "HIGHPHX",
        "LOWPHX",
        "HIGHDFW",
        "LOWDFW",
        "HIGHDEN",
        "LOWDEN",
        "HIGHATL",
        "LOWATL",
        "HIGHLAX",
        "LOWLAX",
        "HIGHSFO",
        "LOWSFO",
        "HIGHMIA",
        "LOWMIA",
        "HIGHBOS",
        "LOWBOS",
        "HIGHSEA",
        "LOWSEA",
        "HIGHDCA",
        "LOWDCA",
        "HIGHMSP",
        "LOWMSP",
        "HIGHLAS",
        "LOWLAS",
    }
)
TRACKED_STRIKES: frozenset[int] = frozenset({32, 70, 75, 80, 85, 90, 95})

# Matches KXHIGHNY-26APR18-T85 / HIGHNY-26APR18-T85 etc. We only care
# about T-type (threshold) markets — B-type brackets are ignored by the
# logger because strikes are fractional midpoints and out-of-scope for
# the 7-strike tracked set.
_TRACKED_TICKER_RE = re.compile(r"^(?:KX)?(HIGH|LOW)([A-Z]+)-\d{2}[A-Z]{3}\d{2}-T(\d+)$")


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


# --- Orderbook snapshot logger (Issue #17) -------------------------------


def _is_tracked_temperature_market(ticker: str) -> bool:
    """True iff `ticker` is one of the 15 stations x 7 strikes tracked set.

    Non-temperature markets (e.g. INX, sports) and non-tracked strikes are
    silently rejected. This function fires up to 15x/second in production,
    so it must stay cheap and allocation-free on the fast path.
    """
    if not ticker:
        return False
    m = _TRACKED_TICKER_RE.match(ticker.upper())
    if m is None:
        return False
    hl, city, strike_str = m.groups()
    prefix = f"{hl}{city}"
    if prefix not in TRACKED_STATION_PREFIXES:
        return False
    try:
        strike = int(strike_str)
    except ValueError:
        return False
    return strike in TRACKED_STRIKES


def _top_n(levels: list[list[int]], n: int = 10) -> tuple[list[int], list[int]]:
    """Split a `[[price, size], ...]` ladder into (prices, sizes), top-N only."""
    if not levels:
        return [], []
    prices: list[int] = []
    sizes: list[int] = []
    for level in levels[:n]:
        if len(level) < 2:
            continue
        prices.append(int(level[0]))
        sizes.append(int(level[1]))
    return prices, sizes


def _derive_no_sides(
    no_bids_raw: list[list[int]],
    yes_bids: list[list[int]],
) -> tuple[list[list[int]], list[list[int]]]:
    """Compute NO-side bids/asks from the raw NO bid ladder + YES bids.

    Kalshi only publishes NO bids; NO asks are the mirror of YES bids at
    ``100 - price``. Mirrors the logic the WS handler uses to synthesize
    the YES ask side.
    """
    no_bids = [[int(p), int(s)] for p, s in no_bids_raw if p is not None]
    no_asks = [[100 - int(p), int(s)] for p, s in yes_bids if p is not None]
    # NO asks should be ascending (cheapest first) — YES bids are already
    # sorted descending so 100-price is ascending.
    return no_bids, no_asks


def _to_row(now: datetime, ticker: str, ob: Orderbook) -> dict[str, Any]:
    """Map an `Orderbook` into the canonical parquet row schema."""
    yes_bid_p, yes_bid_s = _top_n(ob.yes_bids)
    yes_ask_p, yes_ask_s = _top_n(ob.yes_asks)
    no_bids, no_asks = _derive_no_sides(ob.no_bids_raw, ob.yes_bids)
    no_bid_p, no_bid_s = _top_n(no_bids)
    no_ask_p, no_ask_s = _top_n(no_asks)

    best_yes_bid = yes_bid_p[0] if yes_bid_p else -1
    best_yes_ask = yes_ask_p[0] if yes_ask_p else -1
    best_no_bid = no_bid_p[0] if no_bid_p else -1
    best_no_ask = no_ask_p[0] if no_ask_p else -1

    return {
        "timestamp_utc": now,
        "ticker": ticker,
        "yes_bids_prices": yes_bid_p,
        "yes_bids_sizes": yes_bid_s,
        "yes_asks_prices": yes_ask_p,
        "yes_asks_sizes": yes_ask_s,
        "no_bids_prices": no_bid_p,
        "no_bids_sizes": no_bid_s,
        "no_asks_prices": no_ask_p,
        "no_asks_sizes": no_ask_s,
        "best_yes_bid": int(best_yes_bid),
        "best_yes_ask": int(best_yes_ask),
        "best_no_bid": int(best_no_bid),
        "best_no_ask": int(best_no_ask),
    }


async def orderbook_snapshot_loop(
    handler: WSHandler,
    s3: S3Client,
    interval_seconds: float = ORDERBOOK_SNAPSHOT_INTERVAL_SECONDS,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Sample `handler._latest` every `interval_seconds` and append each
    tracked market's orderbook to S3.

    Fire-and-forget: a failure on one market does not affect the others,
    and the loop NEVER exits via an exception (only via `stop_event`).

    Design notes:
    * Sampling, not event-driven. Intra-second updates are intentionally
      dropped — the decision pipeline already sees every update via the
      debounced `on_orderbook` path; this logger only needs enough
      resolution for offline microstructure research.
    * Each market writes through `asyncio.to_thread` so the sync boto3
      call doesn't block the event loop.
    """
    logger.info(
        "snapshot_writer: orderbook_snapshot_loop started (interval={}s)",
        interval_seconds,
    )
    while True:
        if stop_event is not None and stop_event.is_set():
            logger.info("snapshot_writer: orderbook loop stop_event set, exiting")
            return
        try:
            now = datetime.now(tz=UTC)
            day_str = now.date().isoformat()
            # Shallow-copy the dict so we iterate a stable snapshot even
            # if WSHandler mutates `_latest` mid-tick. The Orderbook
            # values themselves are immutable-enough for a single read.
            books = dict(handler._latest)
            for ticker, ob in books.items():
                if not _is_tracked_temperature_market(ticker):
                    continue
                try:
                    row = _to_row(now, ticker, ob)
                    await asyncio.to_thread(s3.append_orderbook_snapshot, day_str, ticker, row)
                except Exception as exc:
                    logger.warning("orderbook_snapshot: S3 write failed for {}: {}", ticker, exc)
                    metrics.orderbook_snapshot_s3_errors.labels(reason="write").inc()
        except Exception as exc:
            logger.exception("orderbook_snapshot_loop tick failed: {}", exc)
            metrics.orderbook_snapshot_s3_errors.labels(reason="loop").inc()

        try:
            if stop_event is not None:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
                return
            await asyncio.sleep(interval_seconds)
        except TimeoutError:
            continue
