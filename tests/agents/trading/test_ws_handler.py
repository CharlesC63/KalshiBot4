"""Tests for `agents.trading.ws_handler.WSHandler`.

Covers:
  * orderbook debouncing: multiple updates inside the window collapse
    into a single `decide_and_execute` call.
  * fill handler builds a `TradeRecord` and double-writes.
  * shutdown() drains in-flight tasks.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime

import boto3
import fakeredis
import pytest
from moto import mock_aws

from kalshibot4.agents.trading import ws_handler as wsh
from kalshibot4.agents.trading.decision_pipeline import DecisionContext
from kalshibot4.shared.alpha.registry import AlphaRegistry
from kalshibot4.shared.kalshi.client import Orderbook
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-ws-test"


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


@pytest.fixture
def handler(rc: RedisClient, s3: S3Client) -> wsh.WSHandler:
    ctx = DecisionContext(redis=rc, registry=AlphaRegistry())
    return wsh.WSHandler(context=ctx, redis_client=rc, s3_client=s3, debounce_seconds=0.05)


def _book(ticker: str = "KXHIGHNY-26APR18-T85", bid: int = 40, ask: int = 60) -> Orderbook:
    # yes_bids descending, yes_asks ascending (already converted).
    return Orderbook(
        ticker=ticker,
        timestamp=datetime.now(tz=UTC),
        yes_bids=[[bid, 100]],
        yes_asks=[[ask, 100]],
        no_bids_raw=[[100 - ask, 100]],
    )


async def test_on_orderbook_debounces_many_calls_into_one(
    handler: wsh.WSHandler,
    monkeypatch,
) -> None:
    calls: list[str] = []

    async def fake_decide(ticker, orderbook, context):
        calls.append(ticker)
        return None

    monkeypatch.setattr(
        "kalshibot4.agents.trading.ws_handler.decision_pipeline.decide_and_execute",
        fake_decide,
    )

    # 5 orderbook updates inside the debounce window -> 1 decision call.
    for bid in (40, 41, 42, 43, 44):
        await handler.on_orderbook("KXHIGHNY-26APR18-T85", _book(bid=bid))

    await asyncio.sleep(0.15)  # let debounce fire
    assert len(calls) == 1, f"expected 1 call after debounce, got {len(calls)}"


async def test_on_orderbook_multiple_tickers_fire_independently(
    handler: wsh.WSHandler,
    monkeypatch,
) -> None:
    calls: list[str] = []

    async def fake_decide(ticker, orderbook, context):
        calls.append(ticker)
        return None

    monkeypatch.setattr(
        "kalshibot4.agents.trading.ws_handler.decision_pipeline.decide_and_execute",
        fake_decide,
    )

    await handler.on_orderbook("TICKER_A", _book("TICKER_A"))
    await handler.on_orderbook("TICKER_B", _book("TICKER_B"))
    await asyncio.sleep(0.15)
    assert sorted(calls) == ["TICKER_A", "TICKER_B"]


async def test_on_fill_parses_and_double_writes(
    handler: wsh.WSHandler,
    rc: RedisClient,
    s3: S3Client,
) -> None:
    fill = {
        "trade_id": "trade-001",
        "market_ticker": "KXHIGHNY-26APR18-T85",
        "side": "yes",
        "action": "buy",
        "yes_price_dollars": "0.45",
        "count_fp": "5.00",
        "created_time": "2026-04-18T12:34:56+00:00",
    }
    await handler.on_fill(fill)

    # Redis sorted set has the record.
    redis_trades = rc.read_trades_log()
    assert len(redis_trades) == 1
    rec = redis_trades[0]
    assert rec.trade_id == "trade-001"
    assert rec.price_cents == 45
    assert rec.contracts == 5
    assert rec.side == "buy_yes"
    assert rec.action == "open"
    assert rec.station == "KNYC"

    # S3 jsonl has the record.
    s3_trades = s3.read_trade_history("2026-04-18")
    assert len(s3_trades) == 1
    assert s3_trades[0].trade_id == "trade-001"


async def test_on_fill_opens_position_debits_bankroll(
    handler: wsh.WSHandler,
    rc: RedisClient,
) -> None:
    # Seed initial bankroll: $100.00
    from kalshibot4.agents.trading import risk_state_redis as rsr

    rsr.set_bankroll(rc, 10_000)
    fill = {
        "trade_id": "t1",
        "market_ticker": "KXHIGHNY-26APR18-T85",
        "side": "yes",
        "action": "buy",
        "yes_price_dollars": "0.45",
        "count_fp": "5.00",
    }
    await handler.on_fill(fill)
    # 45c * 5 = 225c debit
    from kalshibot4.shared.redis import keys as K

    assert rc.get_int(K.BANKROLL_KEY) == 10_000 - 225


async def test_shutdown_drains_pending_tasks(
    handler: wsh.WSHandler,
    monkeypatch,
) -> None:
    finished: list[str] = []

    async def slow_decide(ticker, orderbook, context):
        await asyncio.sleep(0.01)
        finished.append(ticker)
        return None

    monkeypatch.setattr(
        "kalshibot4.agents.trading.ws_handler.decision_pipeline.decide_and_execute",
        slow_decide,
    )
    await handler.on_orderbook("T", _book("T"))
    await handler.shutdown()
    assert finished == ["T"]

    # After shutdown, new orderbook updates are dropped.
    finished.clear()
    await handler.on_orderbook("T2", _book("T2"))
    await asyncio.sleep(0.1)
    assert finished == []
