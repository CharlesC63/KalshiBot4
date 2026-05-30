"""Unit tests for `agents.ingestion.training_archive`.

`TrainingSample` and `S3Client.put_training_sample` are owned by Agent 3's
parallel worktree. If those symbols aren't importable yet we skip the
tests that depend on them — CI will unskip automatically once Agent 3
merges first.
"""

from __future__ import annotations

from collections.abc import Iterator

import boto3
import pytest
from moto import mock_aws

from kalshibot4.agents.ingestion import training_archive
from kalshibot4.agents.ingestion.ensemble_fetcher import EnsembleKey
from kalshibot4.shared import models as _models
from kalshibot4.shared.models import EnsemblePercentiles
from kalshibot4.shared.s3.client import S3Client

# The per-source training-archive path these tests assert on (v4.1 per-source
# TrainingSample columns) was reverted out of src under the v1-only decision. Parked
# (not deleted) pending Phase-2 rebuild. strict=False so it auto-flags once restored.
pytestmark = pytest.mark.xfail(
    reason="v2 calibration path disabled (v1-only) pending Phase-2 rebuild — see #133",
    strict=False,
)

BUCKET = "kb4-test"


def _has_training_contract() -> bool:
    """True iff Agent 3's TrainingSample contract has landed."""
    if not hasattr(_models, "TrainingSample"):
        return False
    # Also require S3Client to expose the put method.
    return hasattr(S3Client, "put_training_sample")


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _percentile(station: str, target: str, valid_date: str) -> EnsemblePercentiles:
    return EnsemblePercentiles(
        station=station,
        target=target,
        valid_date=valid_date,
        p10=70.0,
        p25=71.0,
        p50=72.0,
        p75=73.0,
        p90=74.0,
        mean=72.5,
        std=2.1,
        n_members=164,
    )


@pytest.mark.asyncio
async def test_archive_cycle_writes_sample_with_none_observation(s3: S3Client) -> None:
    if not _has_training_contract():
        pytest.skip("TrainingSample/S3Client.put_training_sample owned by Agent 3")
    key = EnsembleKey("KNYC", "max", "2026-04-18")
    written = await training_archive.archive_cycle(
        s3, {key: _percentile("KNYC", "max", "2026-04-18")}
    )
    assert written == 1

    get_fn = getattr(s3, "get_training_sample", None)
    if get_fn is not None:
        sample = get_fn("KNYC", "max", "2026-04-18")
        assert sample is not None
        assert sample.observation is None
        assert sample.ensemble_mean == pytest.approx(72.5)
        assert sample.ensemble_std == pytest.approx(2.1)


@pytest.mark.asyncio
async def test_archive_cycle_empty(s3: S3Client) -> None:
    """Empty input is valid — returns 0 writes without needing the contract."""
    written = await training_archive.archive_cycle(s3, {})
    assert written == 0


@pytest.mark.asyncio
async def test_archive_cycle_graceful_when_contract_missing(s3: S3Client) -> None:
    """Pre-contract environments degrade to a no-op, not a crash."""
    if _has_training_contract():
        pytest.skip("Contract has landed — this behavior is covered elsewhere")
    key = EnsembleKey("KNYC", "max", "2026-04-18")
    written = await training_archive.archive_cycle(
        s3, {key: _percentile("KNYC", "max", "2026-04-18")}
    )
    assert written == 0
