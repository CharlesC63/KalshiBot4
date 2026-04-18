"""Tests for `agents.trading.startup.reconstruct_state`."""

from __future__ import annotations

import fakeredis
import pytest

from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.agents.trading import startup
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.client import RedisClient


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


async def test_reconstruct_state_empty_redis(rc: RedisClient) -> None:
    tickers, state = await startup.reconstruct_state(rc)
    assert tickers == set()
    assert state.current_balance_cents == 0
    assert state.paused_until == ""


async def test_reconstruct_state_hydrates_all_fields(rc: RedisClient) -> None:
    rc.add_active_tickers(["KXHIGHNY-26APR18-T85", "KXHIGHCHI-26APR18-T70"])
    rsr.set_bankroll(rc, 15_000)
    rc.set_int(K.DAILY_PNL_KEY, -250)
    rc.set_int(K.CONSECUTIVE_LOSSES_KEY, 1)
    rc.set_str(K.PAUSED_UNTIL_KEY, "2026-04-19T00:00:00+00:00")
    rsr.add_pending_order(rc, "p-1")
    rsr.add_pending_order(rc, "p-2")
    rsr.bump_city_deployed(rc, "NY", 2_000)

    tickers, state = await startup.reconstruct_state(rc)

    assert tickers == {"KXHIGHNY-26APR18-T85", "KXHIGHCHI-26APR18-T70"}
    assert state.current_balance_cents == 15_000
    assert state.daily_pnl_cents == -250
    assert state.consecutive_losses == 1
    assert state.paused_until == "2026-04-19T00:00:00+00:00"
    assert state.city_deployed_cents["NY"] == 2_000


async def test_reconstruct_state_logs_pending_orders(rc: RedisClient, caplog) -> None:
    rsr.add_pending_order(rc, "abandoned-123")
    rsr.add_pending_order(rc, "abandoned-456")
    # Does not crash on pending orders — they're surfaced via the return
    # value of rsr.get_pending_orders and logged in reconstruct_state.
    tickers, state = await startup.reconstruct_state(rc)
    assert tickers == set()
    assert state.current_balance_cents == 0
    # Pending orders remain in Redis for the operator to inspect.
    assert rsr.get_pending_orders(rc) == {"abandoned-123", "abandoned-456"}
