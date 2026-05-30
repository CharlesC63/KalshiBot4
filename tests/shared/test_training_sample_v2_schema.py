"""Schema-evolution tests for ``TrainingSample`` v4.1 per-source fields.

Verifies that:
- A v1-shape payload (no per-source columns) deserialises with all new
  fields = None.
- A v4.1-shape payload round-trips through the S3 client serialisation
  helpers exactly.
- ``list_training_samples`` tolerates a mix of v1 and v4.1 payloads in
  the same prefix without raising.

The new fields are *additive optional* with default ``None``; the global
``SCHEMA_VERSION`` is intentionally NOT bumped so existing
``_check_schema`` reads of unrelated dataclasses keep working.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import boto3
import pytest
from moto import mock_aws

from kalshibot4.shared.models import (
    SCHEMA_VERSION,
    TrainingSample,
    to_jsonable,
)
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

# The v4.1 per-source TrainingSample fields these tests assert on were reverted out of
# src under the v1-only decision. Parked (not deleted) pending Phase-2 rebuild.
# strict=False so it auto-flags (xpass) once the per-source schema is restored.
pytestmark = pytest.mark.xfail(
    reason="v2 calibration path disabled (v1-only) pending Phase-2 rebuild — see #133",
    strict=False,
)

BUCKET = "kb4-test-schema"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _put_raw(s3: S3Client, key: str, payload: dict[str, object]) -> None:
    s3.conn.put_object(
        Bucket=s3.bucket,
        Key=key,
        Body=json.dumps(payload).encode(),
        ContentType="application/json",
    )


def test_v1_payload_deserialises_with_none_per_source_fields(s3: S3Client) -> None:
    """A pre-v4.1 payload (only combined mean/std) must still load cleanly."""
    v1 = {
        "station": "KNYC",
        "target": "max",
        "valid_date": "2026-05-03",
        "ensemble_mean": 57.03,
        "ensemble_std": 1.13,
        "observation": 68.0,
        "schema_version": SCHEMA_VERSION,
    }
    _put_raw(s3, P.training_sample("KNYC", "max", "2026-05-03"), v1)

    sample = s3.get_training_sample("KNYC", "max", "2026-05-03")
    assert sample is not None
    assert sample.ensemble_mean == pytest.approx(57.03)
    assert sample.observation == pytest.approx(68.0)
    assert sample.gfs_mean is None
    assert sample.gfs_std is None
    assert sample.ecmwf_mean is None
    assert sample.ecmwf_std is None
    assert sample.nbm_mean is None


def test_v4_1_payload_round_trips(s3: S3Client) -> None:
    """A sample with per-source fields serialises and reloads exactly."""
    sample = TrainingSample(
        station="KNYC",
        target="max",
        valid_date="2026-05-04",
        ensemble_mean=58.1,
        ensemble_std=1.4,
        observation=70.0,
        gfs_mean=57.9,
        gfs_std=1.3,
        ecmwf_mean=58.2,
        ecmwf_std=1.5,
        nbm_mean=58.5,
    )
    s3.put_training_sample(sample)

    loaded = s3.get_training_sample("KNYC", "max", "2026-05-04")
    assert loaded is not None
    assert loaded.gfs_mean == pytest.approx(57.9)
    assert loaded.gfs_std == pytest.approx(1.3)
    assert loaded.ecmwf_mean == pytest.approx(58.2)
    assert loaded.ecmwf_std == pytest.approx(1.5)
    assert loaded.nbm_mean == pytest.approx(58.5)
    # Combined fields preserved verbatim.
    assert loaded.ensemble_mean == pytest.approx(58.1)
    assert loaded.observation == pytest.approx(70.0)


def test_to_jsonable_includes_per_source_fields() -> None:
    """``to_jsonable`` must surface the new optional fields when set."""
    sample = TrainingSample(
        station="KNYC",
        target="max",
        valid_date="2026-05-04",
        ensemble_mean=58.1,
        ensemble_std=1.4,
        observation=70.0,
        gfs_mean=57.9,
        nbm_mean=58.5,
    )
    blob = to_jsonable(sample)
    assert blob["gfs_mean"] == pytest.approx(57.9)
    assert blob["gfs_std"] is None
    assert blob["ecmwf_mean"] is None
    assert blob["ecmwf_std"] is None
    assert blob["nbm_mean"] == pytest.approx(58.5)
    # JSON-serialisable end-to-end (no datetimes / numpy etc.).
    json.dumps(blob)


def test_list_training_samples_mixes_v1_and_v4_1(s3: S3Client) -> None:
    """A prefix containing both old (v1) and new (v4.1) payloads loads cleanly."""
    v1 = {
        "station": "KNYC",
        "target": "max",
        "valid_date": "2026-05-03",
        "ensemble_mean": 57.0,
        "ensemble_std": 1.1,
        "observation": 68.0,
        "schema_version": SCHEMA_VERSION,
    }
    _put_raw(s3, P.training_sample("KNYC", "max", "2026-05-03"), v1)

    s3.put_training_sample(
        TrainingSample(
            station="KNYC",
            target="max",
            valid_date="2026-05-04",
            ensemble_mean=58.1,
            ensemble_std=1.4,
            observation=70.0,
            gfs_mean=57.9,
            ecmwf_mean=58.2,
            nbm_mean=58.5,
        )
    )

    samples = s3.list_training_samples(
        "KNYC", "max", since_date="2026-05-01", until_date="2026-05-31"
    )
    assert len(samples) == 2
    by_date = {s.valid_date: s for s in samples}

    legacy = by_date["2026-05-03"]
    assert legacy.gfs_mean is None
    assert legacy.nbm_mean is None
    assert legacy.observation == pytest.approx(68.0)

    upgraded = by_date["2026-05-04"]
    assert upgraded.gfs_mean == pytest.approx(57.9)
    assert upgraded.nbm_mean == pytest.approx(58.5)


def test_unknown_extra_fields_in_payload_are_ignored(s3: S3Client) -> None:
    """A future writer that adds *more* fields must not break the current reader."""
    payload = {
        "station": "KNYC",
        "target": "max",
        "valid_date": "2026-05-05",
        "ensemble_mean": 60.0,
        "ensemble_std": 2.0,
        "observation": 75.0,
        "schema_version": SCHEMA_VERSION,
        "gfs_mean": 60.1,
        # A speculative future field; current reader ignores it via the
        # `__dataclass_fields__` filter rather than crashing.
        "future_canary_mean": 12.34,
    }
    _put_raw(s3, P.training_sample("KNYC", "max", "2026-05-05"), payload)

    loaded = s3.get_training_sample("KNYC", "max", "2026-05-05")
    assert loaded is not None
    assert loaded.gfs_mean == pytest.approx(60.1)
    assert not hasattr(loaded, "future_canary_mean")
