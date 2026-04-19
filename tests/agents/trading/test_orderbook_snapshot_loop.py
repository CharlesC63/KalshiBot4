"""Tests for Issue #17 orderbook snapshot logger.

Covers:
  * `_is_tracked_temperature_market` ticker filter
  * `orderbook_snapshot_loop` samples `_latest` and writes one row per
    tracked market per tick
  * Non-tracked markets silently skipped
  * One market failing does not block the others
  * Exception inside the tick body does not stop the loop
  * Prometheus counter increments on failure
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import boto3
import pytest
from moto import mock_aws

from kalshibot4.agents.trading import snapshot_writer
from kalshibot4.shared.kalshi.client import Orderbook
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-orderbook-loop-test"


# ---------------- helpers ----------------


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _orderbook(ticker: str = "KXHIGHNY-26APR18-T85") -> Orderbook:
    return Orderbook(
        ticker=ticker,
        timestamp=datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC),
        yes_bids=[[45, 100], [44, 200]],
        yes_asks=[[47, 80], [48, 150]],
        no_bids_raw=[[53, 60], [52, 90]],
    )


def _fake_handler(books: dict[str, Orderbook]) -> SimpleNamespace:
    """A duck-typed WSHandler stand-in exposing `_latest`."""
    return SimpleNamespace(_latest=books)


# ---------------- ticker filter ----------------


def test_is_tracked_temperature_market_accepts_canonical_tickers() -> None:
    assert snapshot_writer._is_tracked_temperature_market("KXHIGHNY-26APR18-T85")
    assert snapshot_writer._is_tracked_temperature_market("KXLOWLAX-26APR18-T32")
    assert snapshot_writer._is_tracked_temperature_market("HIGHDEN-26APR18-T75")


def test_is_tracked_temperature_market_rejects_non_temperature() -> None:
    assert not snapshot_writer._is_tracked_temperature_market("INXD-26APR18-T5000")
    assert not snapshot_writer._is_tracked_temperature_market("NBAWIN-26APR18-GSW")
    assert not snapshot_writer._is_tracked_temperature_market("")
    assert not snapshot_writer._is_tracked_temperature_market("random-ticker")


def test_is_tracked_temperature_market_rejects_untracked_station() -> None:
    # No station mapping for STL in our tracked set.
    assert not snapshot_writer._is_tracked_temperature_market("KXHIGHSTL-26APR18-T85")


def test_is_tracked_temperature_market_rejects_untracked_strike() -> None:
    # 82 is not in {32, 70, 75, 80, 85, 90, 95}.
    assert not snapshot_writer._is_tracked_temperature_market("KXHIGHNY-26APR18-T82")


def test_is_tracked_temperature_market_rejects_bracket_markets() -> None:
    # B-type (bracket) markets have fractional midpoints and are out of scope.
    assert not snapshot_writer._is_tracked_temperature_market("KXHIGHNY-26APR18-B85")


# ---------------- loop behaviour ----------------


async def test_loop_samples_and_writes_tracked_markets(s3: S3Client) -> None:
    handler = _fake_handler(
        {
            "KXHIGHNY-26APR18-T85": _orderbook("KXHIGHNY-26APR18-T85"),
            "KXHIGHLAX-26APR18-T90": _orderbook("KXHIGHLAX-26APR18-T90"),
        }
    )
    stop = asyncio.Event()

    # Run one tick then stop.
    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop.set()

    stopper = asyncio.create_task(_stop_soon())
    try:
        await snapshot_writer.orderbook_snapshot_loop(
            handler, s3, interval_seconds=0.01, stop_event=stop
        )
    finally:
        await stopper

    listing = s3.conn.list_objects_v2(Bucket=BUCKET, Prefix="orderbook_snapshots/")
    keys = sorted(obj["Key"] for obj in listing.get("Contents", []))
    # New (#26) hourly-rollup layout: orderbook_snapshots/{day}/{ticker}/{HH}.parquet.
    assert any("/KXHIGHNY-26APR18-T85/" in k and k.endswith(".parquet") for k in keys)
    assert any("/KXHIGHLAX-26APR18-T90/" in k and k.endswith(".parquet") for k in keys)


async def test_loop_skips_non_tracked_markets(s3: S3Client) -> None:
    handler = _fake_handler(
        {
            "KXHIGHNY-26APR18-T85": _orderbook(),
            "NBAWIN-26APR18-GSW": _orderbook("NBAWIN-26APR18-GSW"),
            "KXHIGHNY-26APR18-T82": _orderbook("KXHIGHNY-26APR18-T82"),  # untracked strike
        }
    )
    stop = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop.set()

    stopper = asyncio.create_task(_stop_soon())
    try:
        await snapshot_writer.orderbook_snapshot_loop(
            handler, s3, interval_seconds=0.01, stop_event=stop
        )
    finally:
        await stopper

    listing = s3.conn.list_objects_v2(Bucket=BUCKET, Prefix="orderbook_snapshots/")
    keys = [obj["Key"] for obj in listing.get("Contents", [])]
    # Only the T85 market should have a parquet object (new #26 layout:
    # orderbook_snapshots/{day}/{ticker}/{HH}.parquet).
    assert any("/KXHIGHNY-26APR18-T85/" in k and k.endswith(".parquet") for k in keys)
    assert not any("NBAWIN" in k for k in keys)
    assert not any("T82" in k for k in keys)


async def test_loop_isolates_per_market_s3_failures() -> None:
    handler = _fake_handler(
        {
            "KXHIGHNY-26APR18-T85": _orderbook("KXHIGHNY-26APR18-T85"),
            "KXHIGHLAX-26APR18-T90": _orderbook("KXHIGHLAX-26APR18-T90"),
        }
    )

    mock_s3 = MagicMock()
    calls: list[tuple[str, str]] = []

    def _append(day: str, ticker: str, row: dict) -> None:
        calls.append((day, ticker))
        if ticker == "KXHIGHNY-26APR18-T85":
            raise RuntimeError("simulated S3 failure")

    mock_s3.append_orderbook_snapshot.side_effect = _append

    # Reset the counter label we care about.
    before = _counter_value("write")

    stop = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop.set()

    stopper = asyncio.create_task(_stop_soon())
    try:
        await snapshot_writer.orderbook_snapshot_loop(
            handler, mock_s3, interval_seconds=0.01, stop_event=stop
        )
    finally:
        await stopper

    tickers_called = {t for _, t in calls}
    # Both markets get called even though the first raises.
    assert "KXHIGHNY-26APR18-T85" in tickers_called
    assert "KXHIGHLAX-26APR18-T90" in tickers_called
    # And the failure counter incremented at least once.
    assert _counter_value("write") > before


async def test_loop_survives_tick_body_exception() -> None:
    # A handler whose `_latest` access blows up triggers the outer
    # catch-all; the loop must still respect the stop_event and exit
    # cleanly rather than propagating the exception.
    class _ExplodingHandler:
        @property
        def _latest(self) -> dict:
            raise RuntimeError("boom")

    before = _counter_value("loop")

    stop = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop.set()

    stopper = asyncio.create_task(_stop_soon())
    try:
        # If the loop re-raises, the test fails here.
        await snapshot_writer.orderbook_snapshot_loop(
            _ExplodingHandler(),  # type: ignore[arg-type]
            MagicMock(),
            interval_seconds=0.01,
            stop_event=stop,
        )
    finally:
        await stopper

    assert _counter_value("loop") > before


async def test_loop_exits_cleanly_on_stop_event(s3: S3Client) -> None:
    stop = asyncio.Event()
    stop.set()
    # Pre-set stop_event: the loop evaluates stop before the first tick
    # and returns immediately, regardless of interval.
    await snapshot_writer.orderbook_snapshot_loop(
        _fake_handler({}), s3, interval_seconds=5.0, stop_event=stop
    )


# ---------------- helpers ----------------


def _counter_value(reason: str) -> float:
    """Read the current value of the write/loop error counter label."""
    return metrics.orderbook_snapshot_s3_errors.labels(reason=reason)._value.get()
