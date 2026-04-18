"""Tests for `agents.trading.snapshot_writer`.

Covers:
  * `append_trade` double-writes to Redis `trades_log` AND S3 `trade_history`.
  * `write_snapshot` roundtrips the hydrated LiveRiskState.
  * `hourly_snapshot_loop` exits cleanly on stop_event.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import boto3
import fakeredis
import pytest
from moto import mock_aws

from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.agents.trading import snapshot_writer
from kalshibot4.shared.models import TradeRecord
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-trading-test"


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _trade(trade_id: str = "t1", action: str = "open") -> TradeRecord:
    return TradeRecord(
        trade_id=trade_id,
        ticker="KXHIGHNY-26APR18-T85",
        station="KNYC",
        side="buy_yes",
        action=action,  # type: ignore[arg-type]
        price_cents=45,
        contracts=5,
        filled_at_utc="2026-04-18T12:00:00+00:00",
        conviction=72,
        edge_pct=0.05,
    )


async def test_append_trade_double_writes(rc: RedisClient, s3: S3Client) -> None:
    from datetime import date

    today = date(2026, 4, 18)
    await snapshot_writer.append_trade(_trade("t1"), rc, s3, today=today)
    await snapshot_writer.append_trade(_trade("t2", action="close"), rc, s3, today=today)

    redis_trades = rc.read_trades_log()
    s3_trades = s3.read_trade_history("2026-04-18")

    assert {r.trade_id for r in redis_trades} == {"t1", "t2"}
    assert [r.trade_id for r in s3_trades] == ["t1", "t2"]


async def test_append_trade_tolerates_s3_failure(
    rc: RedisClient,
    s3: S3Client,
    monkeypatch,
) -> None:
    # Monkeypatch S3 to raise; Redis path should still succeed.
    def _boom(*_args, **_kwargs):
        raise RuntimeError("S3 down")

    monkeypatch.setattr(s3, "append_trade_record", _boom)
    await snapshot_writer.append_trade(_trade("only-redis"), rc, s3)
    redis_trades = rc.read_trades_log()
    assert [r.trade_id for r in redis_trades] == ["only-redis"]


async def test_write_snapshot_roundtrips_risk_state(rc: RedisClient, s3: S3Client) -> None:
    rsr.set_bankroll(rc, 12_345)
    rsr.update_daily_pnl(rc, -500)
    rsr.bump_city_deployed(rc, "NY", 2_500)
    rsr.bump_bracket(rc, "NY", "2026-04-18")

    from datetime import UTC, datetime

    snap = await snapshot_writer.write_snapshot(rc, s3, now=datetime(2026, 4, 18, 12, tzinfo=UTC))

    assert snap.bankroll_cents == 12_345
    assert snap.daily_pnl_cents == -500
    assert snap.city_deployed_cents["NY"] == 2_500

    # Read-back from S3 to confirm the write landed.
    out = s3.get_risk_state("2026-04-18")
    assert out is not None
    assert out.bankroll_cents == 12_345


async def test_hourly_snapshot_loop_exits_on_stop_event(
    rc: RedisClient,
    s3: S3Client,
) -> None:
    stop_event = asyncio.Event()
    stop_event.set()

    # A zero-second interval with a pre-set stop_event returns after the
    # first iteration — exercise the control flow.
    await snapshot_writer.hourly_snapshot_loop(rc, s3, interval_seconds=1, stop_event=stop_event)
