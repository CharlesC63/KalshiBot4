"""Tests for `S3Client.append_orderbook_snapshot` + `paths.orderbook_snapshot`.

All writes go through moto — no network, no real AWS credentials.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from datetime import UTC, datetime

import boto3
import pyarrow.parquet as pq
import pytest
from moto import mock_aws

from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-orderbook-test"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _row(ts: datetime, ticker: str = "KXHIGHNY-26APR18-T85") -> dict:
    return {
        "timestamp_utc": ts,
        "ticker": ticker,
        "yes_bids_prices": [45, 44, 43],
        "yes_bids_sizes": [100, 200, 50],
        "yes_asks_prices": [47, 48, 49],
        "yes_asks_sizes": [80, 150, 30],
        "no_bids_prices": [53, 52, 51],
        "no_bids_sizes": [60, 90, 40],
        "no_asks_prices": [55, 56, 57],
        "no_asks_sizes": [100, 200, 50],
        "best_yes_bid": 45,
        "best_yes_ask": 47,
        "best_no_bid": 53,
        "best_no_ask": 55,
    }


def test_orderbook_snapshot_path_key() -> None:
    assert (
        P.orderbook_snapshot("2026-04-18", "KXHIGHNY-26APR18-T85")
        == "orderbook_snapshots/2026-04-18/KXHIGHNY-26APR18-T85.parquet"
    )
    assert P.ORDERBOOK_SNAPSHOTS_PREFIX == "orderbook_snapshots/"


def test_append_orderbook_snapshot_first_write_creates_object(s3: S3Client) -> None:
    ts = datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC)
    s3.append_orderbook_snapshot("2026-04-18", "KXHIGHNY-26APR18-T85", _row(ts))

    key = "orderbook_snapshots/2026-04-18/KXHIGHNY-26APR18-T85.parquet"
    resp = s3.conn.get_object(Bucket=BUCKET, Key=key)
    body = resp["Body"].read()
    table = pq.read_table(io.BytesIO(body))
    assert table.num_rows == 1
    assert table.column("ticker").to_pylist() == ["KXHIGHNY-26APR18-T85"]
    assert table.column("best_yes_bid").to_pylist() == [45]


def test_append_orderbook_snapshot_second_write_appends_row(s3: S3Client) -> None:
    ts1 = datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC)
    ts2 = datetime(2026, 4, 18, 12, 0, 1, tzinfo=UTC)
    ticker = "KXHIGHNY-26APR18-T85"
    s3.append_orderbook_snapshot("2026-04-18", ticker, _row(ts1))
    s3.append_orderbook_snapshot("2026-04-18", ticker, _row(ts2))

    key = P.orderbook_snapshot("2026-04-18", ticker)
    body = s3.conn.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    table = pq.read_table(io.BytesIO(body))
    assert table.num_rows == 2
    assert table.column("ticker").to_pylist() == [ticker, ticker]


def test_append_orderbook_snapshot_schema_matches_spec(s3: S3Client) -> None:
    ts = datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC)
    s3.append_orderbook_snapshot("2026-04-18", "KXHIGHNY-26APR18-T85", _row(ts))

    key = P.orderbook_snapshot("2026-04-18", "KXHIGHNY-26APR18-T85")
    body = s3.conn.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    table = pq.read_table(io.BytesIO(body))

    expected_cols = {
        "timestamp_utc",
        "ticker",
        "yes_bids_prices",
        "yes_bids_sizes",
        "yes_asks_prices",
        "yes_asks_sizes",
        "no_bids_prices",
        "no_bids_sizes",
        "no_asks_prices",
        "no_asks_sizes",
        "best_yes_bid",
        "best_yes_ask",
        "best_no_bid",
        "best_no_ask",
    }
    assert set(table.column_names) == expected_cols

    # timestamp column must be tz-aware UTC.
    ts_field = table.schema.field("timestamp_utc")
    assert ts_field.type.unit == "ns"
    assert ts_field.type.tz == "UTC"


def test_append_orderbook_snapshot_different_markets_use_different_keys(
    s3: S3Client,
) -> None:
    ts = datetime(2026, 4, 18, 12, 0, 0, tzinfo=UTC)
    s3.append_orderbook_snapshot(
        "2026-04-18", "KXHIGHNY-26APR18-T85", _row(ts, "KXHIGHNY-26APR18-T85")
    )
    s3.append_orderbook_snapshot(
        "2026-04-18", "KXHIGHLAX-26APR18-T90", _row(ts, "KXHIGHLAX-26APR18-T90")
    )

    listing = s3.conn.list_objects_v2(Bucket=BUCKET, Prefix="orderbook_snapshots/")
    keys = sorted(obj["Key"] for obj in listing.get("Contents", []))
    assert keys == [
        "orderbook_snapshots/2026-04-18/KXHIGHLAX-26APR18-T90.parquet",
        "orderbook_snapshots/2026-04-18/KXHIGHNY-26APR18-T85.parquet",
    ]
