"""Unit tests for `agents.ingestion.market_discovery`.

We stub `discover_active_markets` and verify the set diff + Redis replace
semantics under three scenarios: first run (empty prior), overlap, and
total churn.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

import fakeredis
import pytest

from kalshibot4.agents.ingestion import market_discovery
from kalshibot4.shared.kalshi.client import KalshiMarket
from kalshibot4.shared.redis.client import RedisClient


def _market(ticker: str) -> KalshiMarket:
    return KalshiMarket(
        ticker=ticker,
        title=f"Title for {ticker}",
        status="open",
        close_time=datetime(2026, 4, 18, 23, 0, 0),
    )


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


@pytest.mark.asyncio
async def test_discover_first_run_populates_set(rc: RedisClient) -> None:
    markets = [_market("KXHIGHNY-T85"), _market("KXHIGHNY-T86")]
    with patch.object(market_discovery, "discover_active_markets", return_value=markets):
        diff = await market_discovery.discover_and_publish(rc)

    assert diff.total == 2
    assert diff.added == {"KXHIGHNY-T85", "KXHIGHNY-T86"}
    assert diff.removed == set()
    assert diff.unchanged == set()
    assert rc.get_active_tickers() == {"KXHIGHNY-T85", "KXHIGHNY-T86"}


@pytest.mark.asyncio
async def test_discover_overlap(rc: RedisClient) -> None:
    rc.add_active_tickers(["KXHIGHNY-T85", "KXHIGHBOS-T70"])

    markets = [_market("KXHIGHNY-T85"), _market("KXHIGHNY-T90")]
    with patch.object(market_discovery, "discover_active_markets", return_value=markets):
        diff = await market_discovery.discover_and_publish(rc)

    assert diff.added == {"KXHIGHNY-T90"}
    assert diff.removed == {"KXHIGHBOS-T70"}
    assert diff.unchanged == {"KXHIGHNY-T85"}
    # Redis now reflects the new universe exactly.
    assert rc.get_active_tickers() == {"KXHIGHNY-T85", "KXHIGHNY-T90"}


@pytest.mark.asyncio
async def test_discover_total_churn(rc: RedisClient) -> None:
    rc.add_active_tickers(["OLD-A", "OLD-B", "OLD-C"])

    markets = [_market("NEW-1")]
    with patch.object(market_discovery, "discover_active_markets", return_value=markets):
        diff = await market_discovery.discover_and_publish(rc)

    assert diff.added == {"NEW-1"}
    assert diff.removed == {"OLD-A", "OLD-B", "OLD-C"}
    assert diff.unchanged == set()
    assert rc.get_active_tickers() == {"NEW-1"}


@pytest.mark.asyncio
async def test_discover_kalshi_failure_leaves_redis_alone(rc: RedisClient) -> None:
    rc.add_active_tickers(["STALE-1"])

    def _boom(*args: object, **kwargs: object) -> list[KalshiMarket]:
        raise RuntimeError("Kalshi 500")

    with patch.object(market_discovery, "discover_active_markets", side_effect=_boom):
        diff = await market_discovery.discover_and_publish(rc)

    assert diff.total == 0
    assert rc.get_active_tickers() == {"STALE-1"}  # unchanged
