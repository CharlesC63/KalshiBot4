"""Smoke tests for the CloudWatch wrapper using moto."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import boto3
import pytest
from moto import mock_aws

from kalshibot4.shared.aws.cloudwatch import KB4_METRIC_NAMESPACE, CloudWatchClient


@pytest.fixture
def cw_client() -> Iterator[CloudWatchClient]:
    with mock_aws():
        conn = boto3.client("cloudwatch", region_name="us-east-1")
        yield CloudWatchClient(conn=conn, namespace=KB4_METRIC_NAMESPACE)


def test_put_metric_emits_datapoint(cw_client: CloudWatchClient) -> None:
    ok = cw_client.put_metric(
        "TestMetric",
        value=1.0,
        dimensions={"Station": "KNYC"},
    )
    assert ok is True


def test_get_metric_average_returns_none_for_empty_window(
    cw_client: CloudWatchClient,
) -> None:
    avg = cw_client.get_metric_average(
        "MissingMetric",
        dimensions={"Station": "KNYC"},
        window_hours=24,
    )
    assert avg is None


def test_put_then_get_metric_average(cw_client: CloudWatchClient) -> None:
    end = datetime.now(UTC).replace(microsecond=0)
    # Seed three datapoints at t-1h, t-2h, t-3h.
    for i, value in enumerate([1.0, 2.0, 3.0], start=1):
        cw_client.put_metric(
            "RoundTripMetric",
            value=value,
            dimensions={"Station": "KSEA"},
            timestamp=end - timedelta(hours=i),
        )
    avg = cw_client.get_metric_average(
        "RoundTripMetric",
        dimensions={"Station": "KSEA"},
        window_hours=24,
        end_time=end,
    )
    # Each datapoint lands in its own 1h bucket, so average-of-averages == 2.0.
    assert avg is not None
    assert abs(avg - 2.0) < 1e-6


def test_put_metric_swallows_botocore_error() -> None:
    """P0.7: put_metric must swallow the full boto error family (not just
    ClientError) so a no-credentials / dead-CloudWatch env degrades to a missing
    datapoint (breaching alarm) instead of crashing the ops-metrics flush."""
    from unittest.mock import MagicMock

    from botocore.exceptions import NoCredentialsError

    conn = MagicMock()
    conn.put_metric_data.side_effect = NoCredentialsError()  # a BotoCoreError, not ClientError
    client = CloudWatchClient(conn=conn, namespace=KB4_METRIC_NAMESPACE)
    assert client.put_metric("M", 1.0) is False  # swallowed, no raise
