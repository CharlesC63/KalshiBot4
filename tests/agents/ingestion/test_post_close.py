"""Unit tests for `agents.ingestion.post_close`.

Like `test_training_archive`, this module depends on Agent 3's contract
(`TrainingSample` + `S3Client.{get,put}_training_sample`). If those
aren't importable yet we skip the tests that need them — CI will
unskip once Agent 3 merges.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from unittest.mock import patch

import boto3
import pytest
from moto import mock_aws

from kalshibot4.agents.ingestion import post_close
from kalshibot4.shared import models as _models
from kalshibot4.shared.ingestion.nws import CLIReport
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-test"


def _has_training_contract() -> bool:
    if not hasattr(_models, "TrainingSample"):
        return False
    return hasattr(S3Client, "put_training_sample") and hasattr(
        S3Client, "get_training_sample"
    )


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _cli(max_f: float = 72.0, min_f: float = 55.0) -> CLIReport:
    return CLIReport(
        station="KNYC",
        report_date=date(2026, 4, 17),
        max_temp_f=max_f,
        min_temp_f=min_f,
        raw_text="...",
        parsed_successfully=True,
    )


@pytest.mark.asyncio
async def test_run_post_close_patches_existing_sample(s3: S3Client) -> None:
    """Pre-seed S3 with observation=None sample; post-close fills it in."""
    if not _has_training_contract():
        pytest.skip("TrainingSample/S3Client.*_training_sample owned by Agent 3")
    TrainingSample = _models.TrainingSample  # type: ignore[attr-defined]
    prior = TrainingSample(
        station="KNYC",
        target="max",
        valid_date="2026-04-17",
        ensemble_mean=70.0,
        ensemble_std=2.0,
        observation=None,
    )
    s3.put_training_sample(prior)  # type: ignore[attr-defined]

    with patch.object(post_close, "fetch_nws_cli_report", return_value=_cli()):
        results = await post_close.run_post_close(
            s3,
            asof_date=date(2026, 4, 18),
            stations=["KNYC"],
        )

    assert results[("KNYC", "max", "2026-04-17")] == pytest.approx(72.0)
    assert results[("KNYC", "min", "2026-04-17")] == pytest.approx(55.0)

    patched = s3.get_training_sample("KNYC", "max", "2026-04-17")  # type: ignore[attr-defined]
    assert patched is not None
    assert patched.observation == pytest.approx(72.0)
    assert patched.ensemble_mean == pytest.approx(70.0)
    assert patched.ensemble_std == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_run_post_close_creates_sample_when_missing(s3: S3Client) -> None:
    """No prior sample → write an obs-only sample instead of skipping."""
    if not _has_training_contract():
        pytest.skip("TrainingSample/S3Client.*_training_sample owned by Agent 3")

    with patch.object(post_close, "fetch_nws_cli_report", return_value=_cli()):
        await post_close.run_post_close(
            s3,
            asof_date=date(2026, 4, 18),
            stations=["KNYC"],
        )

    created = s3.get_training_sample("KNYC", "max", "2026-04-17")  # type: ignore[attr-defined]
    assert created is not None
    assert created.observation == pytest.approx(72.0)


@pytest.mark.asyncio
async def test_run_post_close_handles_missing_cli(s3: S3Client) -> None:
    """NWS CLI empty for that day → no patch, no exception (contract-agnostic)."""
    with patch.object(post_close, "fetch_nws_cli_report", return_value=None):
        results = await post_close.run_post_close(
            s3,
            asof_date=date(2026, 4, 18),
            stations=["KNYC"],
        )
    assert results[("KNYC", "max", "2026-04-17")] is None
    assert results[("KNYC", "min", "2026-04-17")] is None


@pytest.mark.asyncio
async def test_run_post_close_resolves_local_day_per_station(s3: S3Client) -> None:
    """Flag-on: a western station patches an earlier (last fully-settled LST)
    day than the legacy UTC logic, while an eastern station is unchanged.

    At the ~06:00 UTC run instant on 2026-04-18, KLAX (UTC-8 std) is still on its
    04-17 local day, so the last *completed* local day is 04-16; KNYC (UTC-5 std)
    has already closed out 04-17. Asserting on result keys only, so this does not
    depend on Agent 3's TrainingSample contract."""
    with patch.object(post_close, "fetch_nws_cli_report", return_value=_cli()):
        legacy = await post_close.run_post_close(
            s3,
            asof_date=date(2026, 4, 18),
            stations=["KLAX", "KNYC"],
            use_local_day=False,
        )
        local = await post_close.run_post_close(
            s3,
            asof_date=date(2026, 4, 18),
            stations=["KLAX", "KNYC"],
            use_local_day=True,
        )

    # Legacy UTC: both stations resolve to asof_date - 1 = 2026-04-17.
    assert ("KLAX", "max", "2026-04-17") in legacy
    assert ("KNYC", "max", "2026-04-17") in legacy

    # Local (LST): KLAX shifts back a day; KNYC is unchanged.
    assert ("KLAX", "max", "2026-04-16") in local
    assert ("KLAX", "max", "2026-04-17") not in local
    assert ("KNYC", "max", "2026-04-17") in local
