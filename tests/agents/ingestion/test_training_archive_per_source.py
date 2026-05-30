"""Per-source archival tests for ``training_archive.archive_cycle``.

A v4.1 ``EnsemblePercentiles`` carries optional per-source means/stds and
NBM deterministic value. The writer must propagate these into the
``TrainingSample`` it puts to S3.

Also exercises ``ensemble_fetcher._pdf_to_percentiles`` end-to-end with a
synthetic ``GrandEnsemblePDF`` + ``EnsembleData`` so the per-source slice
projection logic is covered independently of the cloud round-trip.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import boto3
import numpy as np
import pandas as pd
import pytest
from moto import mock_aws

from kalshibot4.agents.ingestion import training_archive
from kalshibot4.agents.ingestion.ensemble_fetcher import (
    EnsembleKey,
    _pdf_to_percentiles,
)
from kalshibot4.shared.ingestion.ensemble import EnsembleData, GrandEnsemblePDF
from kalshibot4.shared.models import EnsemblePercentiles
from kalshibot4.shared.s3.client import S3Client

# The v4.1 per-source EnsemblePercentiles/TrainingSample propagation these tests assert
# on was reverted out of src under the v1-only decision. Parked (not deleted) pending
# Phase-2 rebuild. strict=False so it auto-flags (xpass) once the path is restored.
pytestmark = pytest.mark.xfail(
    reason="v2 calibration path disabled (v1-only) pending Phase-2 rebuild — see #133",
    strict=False,
)

BUCKET = "kb4-test-per-source"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _percentiles_with_per_source(valid_date: str = "2026-05-04") -> EnsemblePercentiles:
    return EnsemblePercentiles(
        station="KNYC",
        target="max",
        valid_date=valid_date,
        p10=70.0,
        p25=71.0,
        p50=72.0,
        p75=73.0,
        p90=74.0,
        mean=72.5,
        std=2.1,
        n_members=164,
        gfs_mean=72.0,
        ecmwf_mean=73.0,
        gfs_std=1.8,
        ecmwf_std=2.4,
        nbm_mean=72.7,
    )


@pytest.mark.asyncio
async def test_archive_cycle_persists_per_source_fields(s3: S3Client) -> None:
    """Writer surfaces gfs/ecmwf/nbm fields onto the persisted TrainingSample."""
    key = EnsembleKey("KNYC", "max", "2026-05-04")
    written = await training_archive.archive_cycle(
        s3, {key: _percentiles_with_per_source("2026-05-04")},
    )
    assert written == 1

    sample = s3.get_training_sample("KNYC", "max", "2026-05-04")
    assert sample is not None
    assert sample.ensemble_mean == pytest.approx(72.5)
    assert sample.gfs_mean == pytest.approx(72.0)
    assert sample.gfs_std == pytest.approx(1.8)
    assert sample.ecmwf_mean == pytest.approx(73.0)
    assert sample.ecmwf_std == pytest.approx(2.4)
    assert sample.nbm_mean == pytest.approx(72.7)


@pytest.mark.asyncio
async def test_archive_cycle_preserves_v1_legacy_percentiles(s3: S3Client) -> None:
    """When percentiles carry no per-source fields, the sample's per-source
    fields stay None — no spurious zeros, no crashes."""
    key = EnsembleKey("KNYC", "max", "2026-05-05")
    legacy = EnsemblePercentiles(
        station="KNYC",
        target="max",
        valid_date="2026-05-05",
        p10=70.0, p25=71.0, p50=72.0, p75=73.0, p90=74.0,
        mean=72.5, std=2.1, n_members=164,
    )
    written = await training_archive.archive_cycle(s3, {key: legacy})
    assert written == 1

    sample = s3.get_training_sample("KNYC", "max", "2026-05-05")
    assert sample is not None
    assert sample.gfs_mean is None
    assert sample.gfs_std is None
    assert sample.ecmwf_mean is None
    assert sample.ecmwf_std is None
    assert sample.nbm_mean is None


def test_pdf_to_percentiles_projects_per_source_slices() -> None:
    """``_pdf_to_percentiles`` extracts means/stds from model_slices and
    NBM from ensemble_data.nbm_max for the right valid_date."""
    valid_date = date(2026, 5, 4)

    members = np.linspace(70.0, 75.0, 164)
    pdf = GrandEnsemblePDF(
        member_values=members,
        mean=float(np.mean(members)),
        std=float(np.std(members)),
        p10=70.5, p25=71.0, p50=72.5, p75=73.5, p90=74.5,
        prob_above=lambda x: 0.0,
        prob_below=lambda x: 0.0,
        model_slices={
            "gfs": np.array([71.0, 71.5, 72.0]),
            "ifs": np.array([72.5, 73.0, 73.5]),
            "aifs": np.array([72.0, 72.5]),
        },
    )

    nbm_max = pd.Series([71.8, 73.1], index=[date(2026, 5, 3), date(2026, 5, 4)])
    nbm_min = pd.Series([55.0, 56.5], index=[date(2026, 5, 3), date(2026, 5, 4)])
    ensemble_data = EnsembleData(
        raw_df=pd.DataFrame(),
        max_temps=pd.DataFrame(),
        min_temps=pd.DataFrame(),
        hrrr_hourly=pd.DataFrame(),
        nbm_max=nbm_max,
        nbm_min=nbm_min,
        station_icao="KNYC",
    )

    out = _pdf_to_percentiles("KNYC", "max", valid_date, pdf, ensemble_data)
    assert out.gfs_mean == pytest.approx(71.5)
    assert out.gfs_std == pytest.approx(np.std([71.0, 71.5, 72.0]))
    assert out.ecmwf_mean == pytest.approx(73.0)
    assert out.ecmwf_std == pytest.approx(np.std([72.5, 73.0, 73.5]))
    assert out.nbm_mean == pytest.approx(73.1)

    # ``min`` target reads nbm_min instead.
    out_min = _pdf_to_percentiles("KNYC", "min", valid_date, pdf, ensemble_data)
    assert out_min.nbm_mean == pytest.approx(56.5)


def test_pdf_to_percentiles_tolerates_missing_nbm() -> None:
    """When NBM is empty for the requested date, nbm_mean is None — not 0,
    not NaN, and not raising."""
    valid_date = date(2026, 5, 4)
    pdf = GrandEnsemblePDF(
        member_values=np.linspace(70.0, 75.0, 32),
        mean=72.5, std=1.0,
        p10=71.0, p25=71.5, p50=72.5, p75=73.5, p90=74.0,
        prob_above=lambda x: 0.0,
        prob_below=lambda x: 0.0,
        model_slices={"gfs": np.array([71.0, 72.0])},
    )
    ensemble_data = EnsembleData(
        raw_df=pd.DataFrame(),
        max_temps=pd.DataFrame(),
        min_temps=pd.DataFrame(),
        hrrr_hourly=pd.DataFrame(),
        nbm_max=pd.Series(dtype=float),
        nbm_min=pd.Series(dtype=float),
        station_icao="KNYC",
    )
    out = _pdf_to_percentiles("KNYC", "max", valid_date, pdf, ensemble_data)
    assert out.nbm_mean is None
    assert out.gfs_mean == pytest.approx(71.5)
    assert out.ecmwf_mean is None  # not in model_slices


def test_pdf_to_percentiles_without_ensemble_data() -> None:
    """Backwards-compat path: callers passing only the PDF still work."""
    valid_date = date(2026, 5, 4)
    pdf = GrandEnsemblePDF(
        member_values=np.linspace(70.0, 75.0, 32),
        mean=72.5, std=1.0,
        p10=71.0, p25=71.5, p50=72.5, p75=73.5, p90=74.0,
        prob_above=lambda x: 0.0,
        prob_below=lambda x: 0.0,
        model_slices={"gfs": np.array([71.0, 72.0])},
    )
    out = _pdf_to_percentiles("KNYC", "max", valid_date, pdf)
    assert out.nbm_mean is None
    assert out.gfs_mean == pytest.approx(71.5)
