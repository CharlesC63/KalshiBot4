"""Tests for `agents.trading.risk_state_redis` atomic helpers."""

from __future__ import annotations

import fakeredis
import pytest

from kalshibot4.agents.trading import risk_state_redis as rsr
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.client import RedisClient


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


def test_update_bankroll_tracks_peak(rc: RedisClient) -> None:
    rsr.set_bankroll(rc, 10_000)
    assert rc.get_int(K.BANKROLL_KEY) == 10_000
    assert rc.get_int(K.PEAK_BALANCE_KEY) == 10_000

    rsr.update_bankroll(rc, 500)
    assert rc.get_int(K.BANKROLL_KEY) == 10_500
    assert rc.get_int(K.PEAK_BALANCE_KEY) == 10_500

    rsr.update_bankroll(rc, -2_000)
    assert rc.get_int(K.BANKROLL_KEY) == 8_500
    # Peak only moves up
    assert rc.get_int(K.PEAK_BALANCE_KEY) == 10_500


def test_update_daily_pnl(rc: RedisClient) -> None:
    assert rsr.update_daily_pnl(rc, 100) == 100
    assert rsr.update_daily_pnl(rc, -30) == 70
    assert rc.get_int(K.DAILY_PNL_KEY) == 70


def test_bump_bracket_counts_per_city_date(rc: RedisClient) -> None:
    assert rsr.bump_bracket(rc, "NY", "2026-04-18") == 1
    assert rsr.bump_bracket(rc, "NY", "2026-04-18") == 2
    assert rsr.bump_bracket(rc, "NY", "2026-04-19") == 1
    assert rsr.bump_bracket(rc, "MIA", "2026-04-18") == 1


def test_bump_daily_deployed_sets_ttl(rc: RedisClient) -> None:
    assert rsr.bump_daily_deployed(rc, 1_000) == 1_000
    assert rsr.bump_daily_deployed(rc, 500) == 1_500
    ttl = rc.conn.ttl(K.DAILY_DEPLOYED_KEY)
    assert 0 < ttl <= 86_400


def test_register_active_ticker_and_remove(rc: RedisClient) -> None:
    rsr.register_active_ticker(rc, "KXHIGHNY-26APR18-T85")
    assert "KXHIGHNY-26APR18-T85" in rc.get_active_tickers()
    rsr.remove_active_ticker(rc, "KXHIGHNY-26APR18-T85")
    assert rc.get_active_tickers() == set()


def test_set_cooldown_roundtrip(rc: RedisClient) -> None:
    rsr.set_cooldown(rc, "T", 60)
    assert rc.is_order_cooldown("T")
    rsr.set_exit_cooldown(rc, "T", 60)
    assert rc.is_exit_cooldown("T")


def test_consecutive_losses_increment_reset(rc: RedisClient) -> None:
    assert rsr.increment_consecutive_losses(rc) == 1
    assert rsr.increment_consecutive_losses(rc) == 2
    rsr.reset_consecutive_losses(rc)
    assert rc.get_int(K.CONSECUTIVE_LOSSES_KEY) == 0


def test_pending_orders_roundtrip(rc: RedisClient) -> None:
    rsr.add_pending_order(rc, "order1")
    rsr.add_pending_order(rc, "order2")
    assert rsr.get_pending_orders(rc) == {"order1", "order2"}
    rsr.remove_pending_order(rc, "order1")
    assert rsr.get_pending_orders(rc) == {"order2"}


def test_rebuild_live_risk_state_roundtrip(rc: RedisClient) -> None:
    # Seed every field.
    rsr.set_bankroll(rc, 20_000)
    rc.set_int(K.DAILY_PNL_KEY, -500)
    rc.set_int(K.WEEKLY_PNL_KEY, 200)
    rc.set_int(K.CONSECUTIVE_LOSSES_KEY, 2)
    rc.set_str(K.PAUSED_UNTIL_KEY, "2026-04-19T00:00:00+00:00")
    rsr.bump_daily_deployed(rc, 5_000)
    rsr.bump_city_deployed(rc, "NY", 3_000)
    rsr.bump_city_deployed(rc, "MIA", 1_500)

    state = rsr.rebuild_live_risk_state(rc)

    assert state.current_balance_cents == 20_000
    assert state.peak_balance_cents == 20_000  # set_bankroll bumped peak
    assert state.daily_pnl_cents == -500
    assert state.weekly_pnl_cents == 200
    assert state.consecutive_losses == 2
    assert state.paused_until == "2026-04-19T00:00:00+00:00"
    assert state.daily_deployed_cents == 5_000
    assert state.city_deployed_cents["NY"] == 3_000
    assert state.city_deployed_cents["MIA"] == 1_500


def test_rebuild_empty_redis_defaults(rc: RedisClient) -> None:
    state = rsr.rebuild_live_risk_state(rc)
    assert state.current_balance_cents == 0
    assert state.peak_balance_cents == 0
    assert state.daily_pnl_cents == 0
    assert state.paused_until == ""
    assert state.city_deployed_cents == {}


def test_set_pause_writes_iso_string(rc: RedisClient) -> None:
    rsr.set_pause(rc, "2026-04-19T00:00:00+00:00")
    assert rc.get_str(K.PAUSED_UNTIL_KEY) == "2026-04-19T00:00:00+00:00"
