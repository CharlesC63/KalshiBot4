"""Tests for `kalshibot4.agents.trading.position_sync`.

Key invariant covered: `reconcile_once` must NOT evict tickers from
`active_tickers` that were discovered by `market_discovery` but never
held. It should only remove tickers that were in `held_positions` last
cycle and are no longer at Kalshi.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from unittest.mock import patch

import fakeredis
import pytest

from kalshibot4.agents.trading import position_sync
from kalshibot4.shared.redis.client import RedisClient


@dataclass
class _FakePosition:
    ticker: str
    contracts: int


@pytest.fixture
def rc() -> RedisClient:
    fake = fakeredis.FakeRedis()
    return RedisClient(conn=fake)


@pytest.fixture(autouse=True)
def _fresh_event_loop():
    """Order-independence guard for these *sync* tests.

    They drive coroutines via ``asyncio.get_event_loop().run_until_complete``.
    Under pytest-asyncio's auto mode, any async test that ran earlier in the
    suite tears down its own loop and leaves ``asyncio.set_event_loop(None)``
    behind, so a bare ``get_event_loop()`` here raises "There is no current
    event loop" — these tests pass in isolation but fail after an async test
    (e.g. when the full suite runs). Install a fresh function-scoped loop and
    restore policy state on teardown so the run order no longer matters.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        yield
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def test_reconcile_does_not_evict_discovered_but_unheld_tickers(rc):
    """market_discovery populates 3 tickers; we hold 0 at Kalshi.

    Expectation: all 3 remain in `active_tickers` (this is the bug fix).
    """
    rc.conn.sadd("active_tickers", "KXA", "KXB", "KXC")

    with patch.object(
        position_sync.kalshi_client,
        "get_positions",
        return_value=[],
    ):
        _run(position_sync.reconcile_once(rc))

    remaining = {t.decode() for t in rc.conn.smembers("active_tickers")}
    assert remaining == {"KXA", "KXB", "KXC"}, (
        "position_sync must not evict discovered-but-unheld tickers"
    )
    assert rc.conn.smembers("held_positions") == set()


def test_reconcile_adds_new_kalshi_positions_to_active_tickers(rc):
    """If we hold positions at Kalshi we weren't tracking, add them."""
    rc.conn.sadd("active_tickers", "KXA")

    with patch.object(
        position_sync.kalshi_client,
        "get_positions",
        return_value=[_FakePosition("KXA", 2), _FakePosition("KXZ", 1)],
    ):
        _run(position_sync.reconcile_once(rc))

    assert {t.decode() for t in rc.conn.smembers("active_tickers")} == {"KXA", "KXZ"}
    assert {t.decode() for t in rc.conn.smembers("held_positions")} == {"KXA", "KXZ"}


def test_reconcile_evicts_only_previously_held_tickers_that_closed(rc):
    """After we held KXA+KXB last cycle, KXB closes \u2192 evict KXB only.

    Discovered-but-unheld ticker KXC stays; unheld KXA still active.
    """
    # Prior-cycle state: we held KXA + KXB, and watched KXC via discovery.
    rc.conn.sadd("active_tickers", "KXA", "KXB", "KXC")
    rc.conn.sadd("held_positions", "KXA", "KXB")

    # This cycle: only KXA still held, KXB closed, KXC never ours.
    with patch.object(
        position_sync.kalshi_client,
        "get_positions",
        return_value=[_FakePosition("KXA", 1)],
    ):
        _run(position_sync.reconcile_once(rc))

    remaining = {t.decode() for t in rc.conn.smembers("active_tickers")}
    # KXB should be evicted (held last cycle, closed now).
    # KXC must remain (never held \u2014 market_discovery owns it).
    # KXA stays (still held).
    assert remaining == {"KXA", "KXC"}
    assert {t.decode() for t in rc.conn.smembers("held_positions")} == {"KXA"}


def test_reconcile_sets_exit_cooldown_on_closed_positions(rc):
    """When a previously-held position closes, an exit_cooldown key is set."""
    rc.conn.sadd("active_tickers", "KXA")
    rc.conn.sadd("held_positions", "KXA")

    with patch.object(
        position_sync.kalshi_client,
        "get_positions",
        return_value=[],
    ):
        _run(position_sync.reconcile_once(rc))

    # exit_cooldown key written with TTL
    cooldown_keys = [k.decode() for k in rc.conn.scan_iter("exit_cooldown:*")]
    assert any("KXA" in k for k in cooldown_keys)
