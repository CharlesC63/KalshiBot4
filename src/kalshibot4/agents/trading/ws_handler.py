"""Kalshi WS message dispatcher for Agent 2.

Wraps the handlers that `KalshiWSClient` calls back into. Responsibilities:

* `on_orderbook` — debounces per-ticker to a 500ms window. When the
  window expires, hands the latest orderbook to
  `decision_pipeline.decide_and_execute`.
* `on_trade` — records counters; not currently used to drive decisions.
* `on_fill` — a fill on one of OUR orders. Builds a `TradeRecord` and
  dispatches to `snapshot_writer.append_trade`, updates bankroll/pnl
  atomically in Redis, emits Prometheus.

The dispatcher is reentrant-safe: multiple orderbook updates for the
same ticker collapse into a single pending decision task (the last one
wins). Pending tasks are tracked so `shutdown()` can wait for them.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime

from loguru import logger

from kalshibot4.agents.trading import decision_pipeline, snapshot_writer
from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.agents.trading.decision_pipeline import DecisionContext
from kalshibot4.shared.kalshi.client import Orderbook
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.models import TradeRecord
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

DEBOUNCE_SECONDS = 0.5


def _partition_day_from_record(record: TradeRecord) -> date:
    """Return the S3 partition day derived from the fill's own timestamp.

    Falls back to current UTC date if `filled_at_utc` is missing or
    unparseable — in that case we prefer availability over strict
    correctness and log elsewhere.
    """
    stamp = record.filled_at_utc
    if stamp:
        try:
            parsed = datetime.fromisoformat(stamp)
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed.astimezone(UTC).date()
    return datetime.now(tz=UTC).date()


class WSHandler:
    """Stateful dispatcher wired into `KalshiWSClient` callbacks."""

    def __init__(
        self,
        context: DecisionContext,
        redis_client: RedisClient,
        s3_client: S3Client,
        debounce_seconds: float = DEBOUNCE_SECONDS,
    ) -> None:
        self._context = context
        self._redis = redis_client
        self._s3 = s3_client
        self._debounce = debounce_seconds
        # ticker -> the latest orderbook we've seen
        self._latest: dict[str, Orderbook] = {}
        # ticker -> asyncio.Task currently sleeping through the debounce window
        self._pending: dict[str, asyncio.Task[None]] = {}
        self._inflight: set[asyncio.Task[TradeRecord | None]] = set()
        self._closed = False

    @property
    def context(self) -> DecisionContext:
        return self._context

    async def on_orderbook(self, ticker: str, orderbook: Orderbook) -> None:
        """Debounce + dispatch: at most one decision per `debounce_seconds`."""
        if self._closed:
            return
        self._latest[ticker] = orderbook
        existing = self._pending.get(ticker)
        if existing is not None and not existing.done():
            # Debounce window already armed — the last orderbook wins.
            return
        task = asyncio.create_task(self._debounced_decide(ticker))
        self._pending[ticker] = task

    async def _debounced_decide(self, ticker: str) -> None:
        try:
            await asyncio.sleep(self._debounce)
            orderbook = self._latest.pop(ticker, None)
            if orderbook is None:
                return
            record = await decision_pipeline.decide_and_execute(ticker, orderbook, self._context)
            if record is not None:
                # On a successful maker order we do NOT write to trade_history
                # here — that lives in the on_fill callback. A placed maker
                # order might sit resting for minutes before it fills.
                logger.debug(
                    "debounced_decide: order placed trade_id={} for {}",
                    record.trade_id,
                    ticker,
                )
        except Exception as exc:
            logger.exception("debounced_decide failed for {}: {}", ticker, exc)
            metrics.record_error("trading", "ws_handler_debounce")
        finally:
            self._pending.pop(ticker, None)

    async def on_trade(self, data: dict) -> None:
        """Public trade feed — we track counters but don't act on them."""
        # Room for future alpha signals (tape analysis). For now just log.
        ticker = data.get("market_ticker", "")
        if ticker:
            logger.trace("trade feed: {} @ {}", ticker, data.get("yes_price_dollars"))

    async def on_fill(self, data: dict) -> None:
        """Private fill feed — one of OUR orders matched."""
        try:
            record = self._build_trade_record(data)
        except Exception as exc:
            logger.exception("on_fill: could not parse fill {}: {}", data, exc)
            metrics.record_error("trading", "ws_handler_fill_parse")
            return

        # Append to redis + s3 (best effort). The S3 partition key must
        # be derived from the fill's own timestamp — NOT wall-clock — so a
        # fill that arrives at 23:59:59Z and persists at 00:00:01Z still
        # files under the day it was filled.
        fill_day = _partition_day_from_record(record)
        await snapshot_writer.append_trade(record, self._redis, self._s3, today=fill_day)

        # Atomic bankroll/pnl update.
        delta = (
            -(record.price_cents * record.contracts)
            if record.action == "open"
            else (
                (record.price_cents * record.contracts)
                if record.realized_pnl_cents is None
                else record.realized_pnl_cents
            )
        )
        try:
            await asyncio.to_thread(rsr.update_bankroll, self._redis, delta)
            if record.action != "open" and record.realized_pnl_cents is not None:
                await asyncio.to_thread(
                    rsr.update_daily_pnl, self._redis, record.realized_pnl_cents
                )
                if record.realized_pnl_cents < 0:
                    await asyncio.to_thread(rsr.increment_consecutive_losses, self._redis)
                elif record.realized_pnl_cents > 0:
                    await asyncio.to_thread(rsr.reset_consecutive_losses, self._redis)
        except Exception as exc:
            logger.exception("on_fill: bankroll/pnl update failed: {}", exc)
            metrics.record_error("trading", "ws_handler_pnl")

        metrics.TRADING_ORDERS_TOTAL.labels(side=record.side, outcome="filled").inc()
        logger.info(
            "FILL: {} {} {}x @ {}c (trade_id={})",
            record.ticker,
            record.side,
            record.contracts,
            record.price_cents,
            record.trade_id,
        )

    def _build_trade_record(self, data: dict) -> TradeRecord:
        """Translate a Kalshi fill message into a `TradeRecord`."""
        ticker = data.get("market_ticker", data.get("ticker", ""))
        side_raw = data.get("side", "yes").lower()
        action_raw = data.get("action", "buy").lower()
        yes_side = side_raw == "yes"
        if action_raw == "sell":
            side: str = "sell_yes" if yes_side else "sell_no"
            action = "close"
        else:
            side = "buy_yes" if yes_side else "buy_no"
            action = "open"

        # v2 API ships prices as dollar strings.
        price_dollars = data.get("yes_price_dollars") or data.get("price_dollars") or "0"
        try:
            price_cents = round(float(price_dollars) * 100)
        except (TypeError, ValueError):
            price_cents = int(data.get("price_cents", 0))

        count_raw = data.get("count_fp") or data.get("count", 0)
        try:
            contracts = int(float(count_raw))
        except (TypeError, ValueError):
            contracts = 0

        from kalshibot4.shared.settlement.parsing import parse_kalshi_market_structure

        structure = parse_kalshi_market_structure(ticker)
        station = structure.station_icao or ""

        filled_at = data.get("created_time") or datetime.now(tz=UTC).isoformat()

        realized = data.get("realized_pnl_cents")
        return TradeRecord(
            trade_id=str(data.get("trade_id") or data.get("order_id") or ""),
            ticker=ticker,
            station=station,
            side=side,  # type: ignore[arg-type]
            action=action,  # type: ignore[arg-type]
            price_cents=price_cents,
            contracts=contracts,
            filled_at_utc=str(filled_at),
            conviction=int(data.get("conviction", 0)),
            edge_pct=float(data.get("edge_pct", 0.0)),
            realized_pnl_cents=int(realized) if realized is not None else None,
        )

    async def shutdown(self) -> None:
        """Let in-flight debounce tasks settle; reject new orderbook updates."""
        self._closed = True
        pending = list(self._pending.values())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
