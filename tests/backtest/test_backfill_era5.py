"""Tests for ``scripts.backtest.backfill_era5``.

All tests run offline. No CDS network requests are made: the one test
that exercises the fetch path injects a fake ``cdsapi``-shaped client.
"""

from __future__ import annotations

import pathlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_era5 import (  # noqa: E402
    DEFAULT_STATIONS,
    OUTPUT_COLUMNS,
    STATION_COORDS,
    STATION_TZ,
    _parse_stations,
    aggregate_daily_local,
    backfill_era5,
    build_cds_request,
    build_parser,
    checkpoint_exists,
    checkpoint_path,
    fetch_station_year,
    iter_station_years,
    kelvin_to_fahrenheit,
    write_checkpoint,
    write_partitioned,
    xarray_to_hourly,
)

FIXTURE = _REPO / "tests" / "backtest" / "fixtures" / "era5" / "tiny.nc"


# ---------------------------------------------------------------------------
# Constants / station metadata
# ---------------------------------------------------------------------------


class TestStationMetadata:
    def test_fifteen_core_stations(self):
        assert len(DEFAULT_STATIONS) == 15
        assert set(DEFAULT_STATIONS) == set(STATION_COORDS.keys())
        assert set(DEFAULT_STATIONS) == set(STATION_TZ.keys())
        assert all(s.isupper() and len(s) == 4 for s in DEFAULT_STATIONS)

    def test_timezones_valid(self):
        from zoneinfo import ZoneInfo

        for station, tz_name in STATION_TZ.items():
            # Will raise ZoneInfoNotFoundError on bad string.
            ZoneInfo(tz_name)
            assert station in STATION_COORDS


# ---------------------------------------------------------------------------
# Unit conversion
# ---------------------------------------------------------------------------


class TestKelvinToFahrenheit:
    def test_freezing_point(self):
        assert abs(kelvin_to_fahrenheit(273.15) - 32.0) < 1e-6

    def test_boiling_point(self):
        assert abs(kelvin_to_fahrenheit(373.15) - 212.0) < 1e-6

    def test_series(self):
        s = pd.Series([273.15, 300.0])
        out = kelvin_to_fahrenheit(s)
        assert abs(out.iloc[0] - 32.0) < 1e-6
        assert abs(out.iloc[1] - 80.33) < 1e-2


# ---------------------------------------------------------------------------
# Daily aggregation with local time zone
# ---------------------------------------------------------------------------


class TestDailyAggregationLocalTz:
    def test_simple_two_day_window(self):
        # 48 hourly UTC samples; KNYC is UTC-5 (EST) — each UTC day maps
        # cleanly to a local day shifted by 5h.
        times = pd.date_range("2024-01-01T00:00:00Z", periods=48, freq="1h")
        t_k = np.linspace(270.0, 280.0, 48)
        hourly = pd.DataFrame({"timestamp_utc": times, "t_k": t_k})
        out = aggregate_daily_local(hourly, "KNYC", "America/New_York")
        # Jan 1 UTC 00:00 = Dec 31 19:00 EST, so the fixture covers:
        # Dec 31 (5 hours), Jan 1 (24 hours), Jan 2 (19 hours).
        assert list(out["date"]) == [
            pd.Timestamp("2023-12-31").date(),
            pd.Timestamp("2024-01-01").date(),
            pd.Timestamp("2024-01-02").date(),
        ]
        assert list(out["n_hours"]) == [5, 24, 19]
        # Monotonically increasing input → max is last element of each day.
        assert (out["t_high_f"] >= out["t_low_f"]).all()
        # Source + tz annotations are attached.
        assert (out["source"] == "ERA5").all()
        assert (out["tz"] == "America/New_York").all()
        assert (out["station"] == "KNYC").all()

    def test_dst_spring_forward(self):
        # Spring DST in America/New_York 2024: 2024-03-10 02:00 local
        # becomes 03:00 local. The civil day has 23 local hours.
        # Build exactly 23 samples covering Mar 10 local (06:00 UTC
        # through 03:00 UTC next day), all in UTC.
        start = pd.Timestamp("2024-03-10T05:00:00Z")  # 00:00 EST (pre-DST)
        # Mar 10 EDT ends at 04:00 UTC Mar 11 (= 00:00 EDT Mar 11). That's
        # 23 distinct local-day hours.
        times = pd.date_range(start, periods=23, freq="1h")
        t_k = np.full(23, 280.0, dtype="float64")
        hourly = pd.DataFrame({"timestamp_utc": times, "t_k": t_k})
        out = aggregate_daily_local(hourly, "KNYC", "America/New_York")
        mar10 = out[out["date"] == pd.Timestamp("2024-03-10").date()]
        assert len(mar10) == 1
        # DST spring-forward: only 23 hours fall inside the civil day.
        assert int(mar10["n_hours"].iloc[0]) == 23

    def test_dst_fall_back(self):
        # Fall DST 2024-11-03 in America/New_York: the civil day has 25
        # local hours. Build 25 hourly UTC samples starting at 04:00 UTC
        # Nov 3 (= 00:00 EDT Nov 3) through 04:00 UTC Nov 4 exclusive.
        start = pd.Timestamp("2024-11-03T04:00:00Z")
        times = pd.date_range(start, periods=25, freq="1h")
        t_k = np.full(25, 285.0, dtype="float64")
        hourly = pd.DataFrame({"timestamp_utc": times, "t_k": t_k})
        out = aggregate_daily_local(hourly, "KNYC", "America/New_York")
        nov3 = out[out["date"] == pd.Timestamp("2024-11-03").date()]
        assert len(nov3) == 1
        assert int(nov3["n_hours"].iloc[0]) == 25

    def test_empty_input(self):
        empty = pd.DataFrame({"timestamp_utc": [], "t_k": []})
        out = aggregate_daily_local(empty, "KNYC", "America/New_York")
        assert list(out.columns) == OUTPUT_COLUMNS
        assert len(out) == 0


# ---------------------------------------------------------------------------
# xarray extraction
# ---------------------------------------------------------------------------


class TestXarrayToHourly:
    def test_fixture_loads(self):
        ds = xr.open_dataset(FIXTURE)
        lat, lon = STATION_COORDS["KNYC"]
        df = xarray_to_hourly(ds, lat, lon)
        assert list(df.columns) == ["timestamp_utc", "t_k"]
        assert len(df) == 48
        # Nearest-neighbour should pick the centre cell (bias 0.0).
        # Our synthetic base is 275 + 5*sin((h-6)*2π/24); centre bias 0.
        # At h=0: 275 + 5*sin(-π/2) = 270.
        assert abs(float(df["t_k"].iloc[0]) - 270.0) < 1e-3


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------


class TestBuildCdsRequest:
    def test_basic_fields(self):
        req = build_cds_request(2024, 40.7789, -73.9692)
        assert req["product_type"] == "reanalysis"
        assert req["variable"] == "2m_temperature"
        assert req["year"] == "2024"
        assert len(req["day"]) == 31
        assert len(req["month"]) == 12
        assert len(req["time"]) == 24
        # Bounding box in [N, W, S, E] order, ±0.25° around the station.
        north, west, south, east = req["area"]
        assert north > south
        assert east > west
        assert abs(north - 41.03) < 0.02
        assert abs(south - 40.53) < 0.02
        assert req["format"] == "netcdf"


# ---------------------------------------------------------------------------
# Station-year iteration
# ---------------------------------------------------------------------------


class TestIterStationYears:
    def test_single_station_single_year(self):
        pairs = list(iter_station_years(["KNYC"], "2023-06-01", "2023-08-15"))
        assert pairs == [("KNYC", 2023)]

    def test_spans_years(self):
        pairs = list(iter_station_years(["KNYC"], "2022-12-30", "2024-02-01"))
        assert pairs == [("KNYC", 2022), ("KNYC", 2023), ("KNYC", 2024)]

    def test_multiple_stations(self):
        pairs = list(iter_station_years(["KNYC", "KLAX"], "2023-01-01", "2023-12-31"))
        assert pairs == [("KNYC", 2023), ("KLAX", 2023)]


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------


class TestCheckpoints:
    def test_checkpoint_roundtrip(self, tmp_path):
        assert not checkpoint_exists(tmp_path, "KNYC", "2024")
        write_checkpoint(tmp_path, "KNYC", "2024")
        assert checkpoint_exists(tmp_path, "KNYC", "2024")
        cp = checkpoint_path(tmp_path, "KNYC", "2024")
        assert cp.exists()
        # Content is a timestamp string; non-empty.
        assert cp.read_text().strip()

    def test_checkpoint_skip_on_rerun(self, tmp_path):
        # First run: should process and drop a checkpoint.
        summary = backfill_era5(
            stations=["KNYC"],
            start="2024-01-01",
            end="2024-01-02",
            out_dir=tmp_path,
            offline=True,
            fixture=FIXTURE,
        )
        assert summary["years_processed"] == 1
        assert summary["years_skipped"] == 0
        assert checkpoint_exists(tmp_path, "KNYC", "2024")

        # Second run: should skip thanks to the sentinel.
        summary2 = backfill_era5(
            stations=["KNYC"],
            start="2024-01-01",
            end="2024-01-02",
            out_dir=tmp_path,
            offline=True,
            fixture=FIXTURE,
        )
        assert summary2["years_processed"] == 0
        assert summary2["years_skipped"] == 1


# ---------------------------------------------------------------------------
# Partitioned writer
# ---------------------------------------------------------------------------


class TestWritePartitioned:
    def _sample_daily(self) -> pd.DataFrame:
        dates = [
            pd.Timestamp("2024-01-31").date(),
            pd.Timestamp("2024-02-01").date(),
            pd.Timestamp("2024-02-28").date(),
        ]
        df = pd.DataFrame(
            {
                "date": dates,
                "station": ["KNYC", "KNYC", "KNYC"],
                "tz": ["America/New_York"] * 3,
                "t_high_f": np.array([40.1, 41.2, 39.0], dtype="float32"),
                "t_low_f": np.array([30.1, 31.2, 29.0], dtype="float32"),
                "t_avg_f": np.array([35.0, 36.0, 34.0], dtype="float32"),
                "n_hours": np.array([24, 24, 24], dtype="int16"),
                "source": ["ERA5", "ERA5", "ERA5"],
            }
        )
        return df[OUTPUT_COLUMNS]

    def test_partition_layout(self, tmp_path):
        df = self._sample_daily()
        n = write_partitioned(df, tmp_path)
        assert n == 2  # Jan + Feb
        jan = tmp_path / "station=KNYC" / "year=2024" / "month=01" / "data.parquet"
        feb = tmp_path / "station=KNYC" / "year=2024" / "month=02" / "data.parquet"
        assert jan.exists()
        assert feb.exists()
        feb_df = pd.read_parquet(feb)
        assert len(feb_df) == 2
        assert list(feb_df.columns) == OUTPUT_COLUMNS

    def test_merge_on_rewrite(self, tmp_path):
        df1 = self._sample_daily().iloc[[0]]  # Jan 31 only
        df2 = self._sample_daily().iloc[[0, 1]]  # Jan 31 (same) + Feb 1
        write_partitioned(df1, tmp_path)
        write_partitioned(df2, tmp_path)
        jan = pd.read_parquet(
            tmp_path / "station=KNYC" / "year=2024" / "month=01" / "data.parquet"
        )
        # After dedupe, Jan 31 should appear exactly once.
        assert len(jan) == 1


# ---------------------------------------------------------------------------
# Offline end-to-end smoke
# ---------------------------------------------------------------------------


class TestOfflineSmoke:
    def test_offline_end_to_end(self, tmp_path):
        summary = backfill_era5(
            stations=["KNYC"],
            start="2024-01-01",
            end="2024-01-02",
            out_dir=tmp_path,
            offline=True,
            fixture=FIXTURE,
        )
        assert summary["stations"] == 1
        assert summary["years_processed"] == 1
        assert summary["rows_written"] >= 1

        # Partition layout: station=KNYC/year=2024/month=01/data.parquet
        parquet = (
            tmp_path
            / "station=KNYC"
            / "year=2024"
            / "month=01"
            / "data.parquet"
        )
        assert parquet.exists()
        df = pd.read_parquet(parquet)
        assert list(df.columns) == OUTPUT_COLUMNS
        assert df["station"].iloc[0] == "KNYC"
        assert df["tz"].iloc[0] == "America/New_York"
        assert df["source"].iloc[0] == "ERA5"
        # Jan 1 local has 24 hourly samples in the fixture.
        jan1 = df[df["date"] == pd.Timestamp("2024-01-01").date()]
        assert len(jan1) == 1
        assert int(jan1["n_hours"].iloc[0]) == 24
        # Temperature values should be plausible (our sinusoid spans ~30-44 °F).
        assert 20.0 < float(jan1["t_high_f"].iloc[0]) < 60.0
        assert 20.0 < float(jan1["t_low_f"].iloc[0]) < 60.0
        assert float(jan1["t_high_f"].iloc[0]) >= float(jan1["t_low_f"].iloc[0])

    def test_offline_missing_fixture_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            backfill_era5(
                stations=["KNYC"],
                start="2024-01-01",
                end="2024-01-02",
                out_dir=tmp_path,
                offline=True,
                fixture=tmp_path / "nope.nc",
            )

    def test_offline_requires_fixture(self, tmp_path):
        with pytest.raises(ValueError, match="fixture"):
            backfill_era5(
                stations=["KNYC"],
                start="2024-01-01",
                end="2024-01-02",
                out_dir=tmp_path,
                offline=True,
                fixture=None,
            )

    def test_bad_date_range_raises(self, tmp_path):
        with pytest.raises(ValueError, match="precedes"):
            backfill_era5(
                stations=["KNYC"],
                start="2024-06-01",
                end="2024-01-01",
                out_dir=tmp_path,
                offline=True,
                fixture=FIXTURE,
            )

    def test_unknown_station_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown station"):
            backfill_era5(
                stations=["KZZZ"],
                start="2024-01-01",
                end="2024-01-02",
                out_dir=tmp_path,
                offline=True,
                fixture=FIXTURE,
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCliArgParsing:
    def test_valid_required_args(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "--stations",
                "KNYC",
                "--start",
                "2024-01-01",
                "--end",
                "2024-01-02",
                "--output",
                "/tmp/out",
            ]
        )
        assert args.stations == "KNYC"
        assert args.start == "2024-01-01"
        assert args.end == "2024-01-02"
        assert args.output == "/tmp/out"
        assert not args.offline
        assert args.fixture is None

    def test_offline_with_fixture(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "--stations",
                "KNYC,KLAX",
                "--start",
                "2024-01-01",
                "--end",
                "2024-01-02",
                "--output",
                "/tmp/out",
                "--offline",
                "--fixture",
                str(FIXTURE),
            ]
        )
        assert args.offline
        assert args.fixture == FIXTURE

    def test_missing_required_raises(self, capsys):
        parser = build_parser()
        with pytest.raises(SystemExit):
            # Missing --output.
            parser.parse_args(
                ["--stations", "KNYC", "--start", "2024-01-01", "--end", "2024-01-02"]
            )

    def test_parse_stations_all_expands(self):
        assert _parse_stations("all") == list(DEFAULT_STATIONS)
        assert _parse_stations("ALL") == list(DEFAULT_STATIONS)

    def test_parse_stations_list(self):
        assert _parse_stations("knyc,klax") == ["KNYC", "KLAX"]
        assert _parse_stations(" KNYC , KBOS ") == ["KNYC", "KBOS"]

    def test_parse_stations_empty_raises(self):
        import argparse

        with pytest.raises(argparse.ArgumentTypeError):
            _parse_stations("")


# ---------------------------------------------------------------------------
# Live fetch retry path (with a fake client — no network)
# ---------------------------------------------------------------------------


class _FakeCdsClient:
    """Tiny stand-in that mimics ``cdsapi.Client.retrieve`` semantics.

    Fails the first ``fail_times`` invocations, then writes a trivial
    netCDF to ``target``.
    """

    def __init__(self, fail_times: int = 0):
        self.fail_times = fail_times
        self.calls = 0

    def retrieve(self, dataset: str, request: dict, target: str) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(f"Simulated CDS failure #{self.calls}")
        # Write a tiny valid netCDF so downstream can open it.
        import xarray as xr

        times = pd.date_range("2024-01-01", periods=24, freq="1h")
        ds = xr.Dataset(
            data_vars={
                "t2m": (
                    ("time", "latitude", "longitude"),
                    np.full((24, 1, 1), 275.0, dtype="float32"),
                )
            },
            coords={
                "time": times,
                "latitude": np.array([40.75], dtype="float32"),
                "longitude": np.array([-74.0], dtype="float32"),
            },
        )
        ds.to_netcdf(target)


class TestFetchStationYearRetry:
    def test_succeeds_after_retries(self, tmp_path, monkeypatch):
        # Patch sleep so retries don't actually wait.
        import scripts.backtest.backfill_era5 as mod

        monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
        fake = _FakeCdsClient(fail_times=2)
        out = fetch_station_year(
            "KNYC", 2024, 40.75, -74.0, tmp_path, client=fake
        )
        assert out.exists()
        assert fake.calls == 3  # 2 failures + 1 success

    def test_exhaustion_raises(self, tmp_path, monkeypatch):
        import scripts.backtest.backfill_era5 as mod

        monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
        fake = _FakeCdsClient(fail_times=99)
        with pytest.raises(RuntimeError, match="CDS retrieve failed"):
            fetch_station_year("KNYC", 2024, 40.75, -74.0, tmp_path, client=fake)


# ---------------------------------------------------------------------------
# No-CDS-key-leak guard
# ---------------------------------------------------------------------------


class TestNoSecretLeak:
    def test_source_does_not_hardcode_key(self):
        src = (
            Path(__file__).parent.parent.parent
            / "scripts"
            / "backtest"
            / "backfill_era5.py"
        )
        text = src.read_text()
        # Script must not hard-code the CDS key.
        assert "911d399f" not in text
