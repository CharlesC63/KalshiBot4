"""Tests for ``scripts.backtest.backfill_goes_marine``.

All tests are offline — no S3 traffic. Two strategies:

* Pure-function tests exercise the burn-off detector and the ROI
  reducer directly (no filesystem).
* Integration-ish tests drive the CLI / top-level backfill function in
  ``--offline`` mode against the committed tiny NetCDF fixture.
"""

from __future__ import annotations

import pathlib
import sys
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_goes_marine import (  # noqa: E402
    KLAX_LAT,
    KLAX_LON,
    OUTPUT_COLUMNS,
    ROI_HALF_WIDTH_DEG,
    SUPPORTED_PRODUCTS,
    backfill_goes_marine,
    build_arg_parser,
    checkpoint_exists,
    checkpoint_path,
    compute_day_feature,
    detect_burn_off,
    partition_path,
    roi_cloud_fraction,
    write_checkpoint,
    write_partitioned,
)

FIXTURE_DIR = _REPO / "tests" / "backtest" / "fixtures" / "goes"
TINY_NC = FIXTURE_DIR / "tiny_acmc.nc"


# --------------------------------------------------------------------------
# Pure-function unit tests
# --------------------------------------------------------------------------


class TestBurnOffReducerBasic:
    def test_fully_cloudy_is_censored(self) -> None:
        hours = [9, 10, 11, 12, 13, 14, 15]
        fractions = [0.95, 0.92, 0.9, 0.88, 0.85, 0.82, 0.8]
        burn_hour, censored = detect_burn_off(hours, fractions)
        assert censored is True
        assert burn_hour == 16  # max sampled hour + 1

    def test_fully_clear_returns_first_hour(self) -> None:
        hours = [9, 10, 11, 12, 13, 14, 15]
        fractions = [0.1, 0.08, 0.05, 0.05, 0.05, 0.05, 0.05]
        burn_hour, censored = detect_burn_off(hours, fractions)
        assert censored is False
        assert burn_hour == 9

    def test_mid_morning_clearing(self) -> None:
        # Cloudy at 09,10,11; clears at 12 and stays clear.
        hours = [9, 10, 11, 12, 13, 14, 15]
        fractions = [0.8, 0.7, 0.6, 0.2, 0.15, 0.1, 0.05]
        burn_hour, censored = detect_burn_off(hours, fractions)
        assert censored is False
        assert burn_hour == 12

    def test_brief_clearing_then_reclouds_is_not_burn_off(self) -> None:
        # A single clear sample at 11 bracketed by clouds must NOT trigger,
        # because we require >= 2 consecutive clear samples.
        hours = [9, 10, 11, 12, 13, 14, 15]
        fractions = [0.8, 0.7, 0.1, 0.7, 0.8, 0.7, 0.6]
        burn_hour, censored = detect_burn_off(hours, fractions)
        assert censored is True
        assert burn_hour == 16

    def test_nan_breaks_streak(self) -> None:
        hours = [9, 10, 11, 12, 13, 14, 15]
        fractions = [0.1, float("nan"), 0.1, 0.1, 0.5, 0.5, 0.5]
        burn_hour, censored = detect_burn_off(hours, fractions)
        assert censored is False
        # First valid 2-in-a-row streak starts at hour 11.
        assert burn_hour == 11

    def test_empty_returns_censored_nan(self) -> None:
        burn_hour, censored = detect_burn_off([], [])
        assert censored is True
        assert np.isnan(burn_hour)

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            detect_burn_off([9, 10], [0.1])


class TestRoiSubset:
    def test_expected_cell_count(self) -> None:
        ds = xr.open_dataset(TINY_NC, engine="netcdf4")
        # Fixture is 5x5 centered on KLAX with ~0.1 deg spacing.
        lats = ds["lat"].values
        lons = ds["lon"].values
        # Verify ROI slice: ± 0.25° bbox should cover the whole 5x5 grid,
        # since grid spans ~0.2° in each axis.
        mask_lat = (lats >= KLAX_LAT - ROI_HALF_WIDTH_DEG) & (
            lats <= KLAX_LAT + ROI_HALF_WIDTH_DEG
        )
        mask_lon = (lons >= KLAX_LON - ROI_HALF_WIDTH_DEG) & (
            lons <= KLAX_LON + ROI_HALF_WIDTH_DEG
        )
        assert mask_lat.sum() == 5
        assert mask_lon.sum() == 5

    def test_roi_cloud_fraction_matches_grid_mean(self) -> None:
        ds = xr.open_dataset(TINY_NC, engine="netcdf4")
        frac = roi_cloud_fraction(ds, "ACMC")
        # Fixture has 3 cloudy cells of 25 → 0.12.
        assert frac == pytest.approx(3 / 25, abs=1e-6)

    def test_roi_cmipc_thresholds_reflectance(self) -> None:
        # Build a tiny synthetic CMIPC-like dataset on the fly.
        lats = np.linspace(KLAX_LAT - 0.1, KLAX_LAT + 0.1, 3, dtype="float32")
        lons = np.linspace(KLAX_LON - 0.1, KLAX_LON + 0.1, 3, dtype="float32")
        refl = np.full((3, 3), 0.1, dtype="float32")
        refl[0, 0] = 0.9  # one cloudy cell
        ds = xr.Dataset(
            data_vars={"CMI": (("lat", "lon"), refl)},
            coords={"lat": lats, "lon": lons},
        )
        frac = roi_cloud_fraction(ds, "CMIPC", cmipc_threshold=0.35)
        assert frac == pytest.approx(1 / 9, abs=1e-6)

    def test_roi_nan_when_no_overlap(self) -> None:
        # Build a dataset nowhere near KLAX.
        lats = np.array([0.0, 0.1], dtype="float32")
        lons = np.array([0.0, 0.1], dtype="float32")
        bcm = np.zeros((2, 2), dtype="uint8")
        ds = xr.Dataset(
            data_vars={"BCM": (("lat", "lon"), bcm)},
            coords={"lat": lats, "lon": lons},
        )
        frac = roi_cloud_fraction(ds, "ACMC")
        assert np.isnan(frac)


class TestCliArgParsing:
    def test_defaults(self) -> None:
        parser = build_arg_parser()
        ns = parser.parse_args([])
        assert ns.product == "ACMC"
        assert ns.product in SUPPORTED_PRODUCTS
        assert ns.offline is False
        assert ns.fixture is None
        assert ns.max_workers >= 1
        # KLAX-only: no --stations flag.
        assert not hasattr(ns, "stations")

    def test_offline_flag(self) -> None:
        parser = build_arg_parser()
        ns = parser.parse_args(
            [
                "--offline",
                "--fixture",
                str(TINY_NC),
                "--start",
                "2023-06-15",
                "--end",
                "2023-06-15",
                "--product",
                "ACMC",
                "--output",
                "/tmp/whatever",
            ]
        )
        assert ns.offline is True
        assert ns.fixture == str(TINY_NC)
        assert ns.start == "2023-06-15"
        assert ns.end == "2023-06-15"

    def test_invalid_product_rejected(self) -> None:
        parser = build_arg_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--product", "BOGUS"])


# --------------------------------------------------------------------------
# Offline end-to-end smoke
# --------------------------------------------------------------------------


def test_backfill_goes_offline_smoke(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "goes_klax.parquet"
    df = backfill_goes_marine(
        start="2023-06-15",
        end="2023-06-16",
        product="ACMC",
        output=out,
        offline=True,
        fixture=TINY_NC,
    )

    # Schema / dtype contract.
    assert list(df.columns) == list(OUTPUT_COLUMNS)
    assert len(df) == 2
    assert (df["station"] == "KLAX").all()
    assert (df["source"] == "GOES16-ABI-L2").all()
    assert (df["product"] == "ACMC").all()
    # Fixture cloud fraction is 0.12 < 0.3 so all hours "clear" → burn_off 9.
    assert (df["burn_off_hour_utc"] == 9).all()
    assert (df["censored"] == False).all()  # noqa: E712
    assert (df["n_samples"] == 7).all()

    # Partition layout on disk.
    part = partition_path(out, date(2023, 6, 15))
    assert part.exists()
    disk = pd.read_parquet(part)
    assert set(disk.columns) == set(OUTPUT_COLUMNS)
    # Dtypes survive the round-trip.
    assert str(disk["burn_off_hour_utc"].dtype) == "float32"
    assert str(disk["mean_cloud_frac_0915utc"].dtype) == "float32"
    assert str(disk["n_samples"].dtype) == "int16"

    # Checkpoints were written.
    assert checkpoint_exists(out, date(2023, 6, 15))
    assert checkpoint_exists(out, date(2023, 6, 16))


def test_checkpoint_skip(tmp_path: pathlib.Path) -> None:
    out = tmp_path / "goes_klax.parquet"
    out.mkdir(parents=True, exist_ok=True)

    # Pre-seed a checkpoint for 2023-06-15.
    write_checkpoint(out, date(2023, 6, 15))
    cp = checkpoint_path(out, date(2023, 6, 15))
    assert cp.exists()
    first_mtime = cp.stat().st_mtime

    df = backfill_goes_marine(
        start="2023-06-15",
        end="2023-06-15",
        product="ACMC",
        output=out,
        offline=True,
        fixture=TINY_NC,
    )
    # Day was skipped, so the returned frame is empty.
    assert df.empty

    # Partition file was never created (day never ran).
    part = partition_path(out, date(2023, 6, 15))
    assert not part.exists()

    # Checkpoint still there and unchanged.
    assert cp.exists()
    assert cp.stat().st_mtime == first_mtime


def test_write_partitioned_deduplicates(tmp_path: pathlib.Path) -> None:
    row = {
        "date": date(2023, 6, 15),
        "station": "KLAX",
        "burn_off_hour_utc": np.float32(10.0),
        "mean_cloud_frac_0915utc": np.float32(0.2),
        "censored": False,
        "n_samples": np.int16(7),
        "source": "GOES16-ABI-L2",
        "product": "ACMC",
    }
    n = write_partitioned([row], tmp_path)
    assert n == 1

    # Re-write with a new burn_off → should overwrite (dedup on date+station).
    row2 = dict(row)
    row2["burn_off_hour_utc"] = np.float32(12.0)
    n = write_partitioned([row2], tmp_path)
    assert n == 1
    df = pd.read_parquet(partition_path(tmp_path, date(2023, 6, 15)))
    assert len(df) == 1
    assert df["burn_off_hour_utc"].iloc[0] == pytest.approx(12.0)


def test_compute_day_feature_offline_all_cloudy() -> None:
    # Simulate a "never clears" day via an offline_sample_fn that always
    # returns a high cloud fraction.
    def always_cloudy(dt_utc: datetime, product: str) -> float:
        return 0.9

    row = compute_day_feature(
        utc_date=date(2023, 6, 15),
        product="ACMC",
        client=None,
        offline_sample_fn=always_cloudy,
    )
    assert row["censored"] is True
    # max(9..15)+1 == 16
    assert row["burn_off_hour_utc"] == pytest.approx(16.0)
    assert int(row["n_samples"]) == 7


def test_compute_day_feature_sparse_samples_is_censored() -> None:
    # Return NaN for 5 of 7 hours → n_samples < 3 → censored row.
    def sparse(dt_utc: datetime, product: str) -> float:
        # Only hours 9 and 10 have data.
        if dt_utc.hour in (9, 10):
            return 0.1
        return float("nan")

    row = compute_day_feature(
        utc_date=date(2023, 6, 15),
        product="ACMC",
        client=None,
        offline_sample_fn=sparse,
    )
    assert row["censored"] is True
    assert np.isnan(row["burn_off_hour_utc"])
    assert int(row["n_samples"]) == 2


def test_klax_only_contract() -> None:
    # Spot-check the documented constraint: station is always "KLAX".
    def all_clear(dt_utc: datetime, product: str) -> float:
        return 0.1

    row = compute_day_feature(
        utc_date=date(2023, 7, 4),
        product="ACMC",
        client=None,
        offline_sample_fn=all_clear,
    )
    assert row["station"] == "KLAX"
    assert row["product"] == "ACMC"
    assert row["source"] == "GOES16-ABI-L2"


def test_backfill_rejects_unsupported_product(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError):
        backfill_goes_marine(
            start="2023-06-15",
            end="2023-06-15",
            product="BOGUS",
            output=tmp_path / "out",
            offline=True,
            fixture=TINY_NC,
        )


def test_backfill_missing_fixture_returns_empty(tmp_path: pathlib.Path) -> None:
    df = backfill_goes_marine(
        start="2023-06-15",
        end="2023-06-15",
        product="ACMC",
        output=tmp_path / "out",
        offline=True,
        fixture=tmp_path / "does_not_exist.nc",
    )
    assert df.empty


def test_reverse_date_range_is_empty(tmp_path: pathlib.Path) -> None:
    df = backfill_goes_marine(
        start="2023-12-31",
        end="2023-01-01",
        product="ACMC",
        output=tmp_path / "out",
        offline=True,
        fixture=TINY_NC,
    )
    assert df.empty


# A tiny sanity check that our CIVIL-date helper lands on the right day:
def test_klax_civil_date_is_same_as_utc_for_morning_window() -> None:
    # 09–15 UTC on 2023-06-15 = 01–07 AM PST on the same calendar date.
    dt_utc = datetime(2023, 6, 15, 12, tzinfo=UTC)
    # (private helper is reachable by import — re-derive here for clarity.)
    from scripts.backtest.backfill_goes_marine import _klax_civil_date_for_utc_window

    assert _klax_civil_date_for_utc_window(dt_utc.date()) == date(2023, 6, 15)
