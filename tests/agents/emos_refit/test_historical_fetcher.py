"""Tests for `agents.emos_refit.historical_fetcher.fetch_training_arrays`."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import boto3
import numpy as np
import pytest
from moto import mock_aws

from kalshibot4.agents.emos_refit.historical_fetcher import fetch_training_arrays
from kalshibot4.shared.models import TrainingSample
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-emos-refit-test"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        conn = boto3.client("s3", region_name="us-east-1")
        conn.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=conn, bucket=BUCKET)


def _seed(
    s3: S3Client,
    date: str,
    *,
    station: str = "KNYC",
    target: str = "max",
    mean: float = 70.0,
    std: float = 2.0,
    obs: float | None = 72.0,
) -> None:
    s3.put_training_sample(
        TrainingSample(
            station=station,
            target=target,
            valid_date=date,
            ensemble_mean=mean,
            ensemble_std=std,
            observation=obs,
        )
    )


def test_returns_empty_arrays_when_nothing_seeded(s3: S3Client) -> None:
    means, stds, obs = fetch_training_arrays(s3, "KNYC", "max")
    assert means.shape == (0,)
    assert stds.shape == (0,)
    assert obs.shape == (0,)
    assert means.dtype == np.float64


def test_returns_full_window_aligned_shapes(s3: S3Client) -> None:
    # Fixed "now" so the window is deterministic.
    now = datetime(2026, 4, 30, 12, 0, 0, tzinfo=UTC)
    # Seed 10 consecutive days just inside the 30-day window.
    for i in range(10):
        day = (now.date() - timedelta(days=i)).isoformat()
        _seed(s3, day, mean=70.0 + i, std=2.0, obs=71.0 + i)

    means, stds, obs = fetch_training_arrays(s3, "KNYC", "max", window_days=30, now=now)
    assert means.shape == (10,)
    assert stds.shape == (10,)
    assert obs.shape == (10,)


def test_filters_samples_outside_window(s3: S3Client) -> None:
    now = datetime(2026, 4, 30, 12, 0, 0, tzinfo=UTC)
    # Inside the 30-day window
    _seed(s3, "2026-04-20", mean=70.0, obs=72.0)
    _seed(s3, "2026-04-15", mean=71.0, obs=73.0)
    # Outside (older than 30 days: since = 2026-04-01)
    _seed(s3, "2026-03-15", mean=50.0, obs=52.0)

    means, _, obs = fetch_training_arrays(s3, "KNYC", "max", window_days=30, now=now)
    assert means.shape == (2,)
    assert 50.0 not in means.tolist()
    assert 52.0 not in obs.tolist()


def test_filters_samples_missing_observation(s3: S3Client) -> None:
    now = datetime(2026, 4, 30, 12, 0, 0, tzinfo=UTC)
    _seed(s3, "2026-04-20", mean=70.0, obs=72.0)
    _seed(s3, "2026-04-21", mean=71.0, obs=None)  # dropped
    _seed(s3, "2026-04-22", mean=72.0, obs=74.0)

    means, _, obs = fetch_training_arrays(s3, "KNYC", "max", window_days=30, now=now)
    assert means.shape == (2,)
    assert obs.shape == (2,)
    assert 71.0 not in means.tolist()


def test_station_and_target_scoping(s3: S3Client) -> None:
    now = datetime(2026, 4, 30, 12, 0, 0, tzinfo=UTC)
    _seed(s3, "2026-04-20", station="KNYC", target="max", mean=70.0, obs=72.0)
    _seed(s3, "2026-04-20", station="KNYC", target="min", mean=55.0, obs=53.0)
    _seed(s3, "2026-04-20", station="KMIA", target="max", mean=85.0, obs=87.0)

    means, _, _ = fetch_training_arrays(s3, "KNYC", "max", window_days=30, now=now)
    assert means.tolist() == [70.0]
