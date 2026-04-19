"""Tests for ``scripts.backtest.backfill_hf_asos``.

All tests run offline \u2014 the live Synoptic client is replaced by a
fake httpx client in the one test that exercises the network path.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_hf_asos import (  # noqa: E402
    DEFAULT_STATIONS,
    OUTPUT_COLUMNS,
    backfill_hf_asos,
    checkpoint_exists,
    fetch_station_window,
    iter_station_windows,
    parse_synoptic_response,
    write_partitioned,
)

FIXTURE_DIR = _REPO / "tests" / "backtest" / "fixtures" / "hf_asos"


class TestWindowIteration:
    def test_default_station_count(self):
        assert len(DEFAULT_STATIONS) == 15
        # Ensure uppercase ICAO codes.
        assert all(s.isupper() and len(s) == 4 for s in DEFAULT_STATIONS)

    def test_single_window(self):
        windows = list(iter_station_windows(["KNYC"], "2024-07-01", "2024-07-05", 7))
        assert windows == [("KNYC", "2024-07-01", "2024-07-05")]

    def test_multiple_windows(self):
        windows = list(iter_station_windows(["KNYC"], "2024-07-01", "2024-07-15", 7))
        # 7-day windows: 01-07, 08-14, 15-15.
        assert [w[1] for w in windows] == ["2024-07-01", "2024-07-08", "2024-07-15"]
        assert [w[2] for w in windows] == ["2024-07-07", "2024-07-14", "2024-07-15"]

    def test_cross_stations(self):
        windows = list(
            iter_station_windows(["KNYC", "KMDW"], "2024-07-01", "2024-07-07", 7)
        )
        assert len(windows) == 2
        assert {w[0] for w in windows} == {"KNYC", "KMDW"}


class TestOfflineRoundTrip:
    def test_offline_end_to_end(self, tmp_path):
        summary = backfill_hf_asos(
            stations=["KNYC", "KMDW"],
            start="2024-07-01",
            end="2024-07-01",
            out_dir=tmp_path,
            offline=True,
            fixture_dir=FIXTURE_DIR,
        )
        assert summary["windows_processed"] == 2
        assert summary["windows_skipped"] == 0
        assert summary["files_written"] == 2
        assert summary["rows_written"] == 10

        # Partitioned layout exists.
        knyc = tmp_path / "station=KNYC" / "date=2024-07-01" / "data.parquet"
        kmdw = tmp_path / "station=KMDW" / "date=2024-07-01" / "data.parquet"
        assert knyc.exists() and kmdw.exists()

        df = pd.read_parquet(knyc)
        # Schema check.
        assert list(df.columns) == OUTPUT_COLUMNS
        assert len(df) == 5
        assert str(df["timestamp_utc"].dtype).startswith("datetime64[ns, UTC")
        for col in [
            "air_temp_c",
            "dewpoint_c",
            "wind_speed_ms",
            "wind_dir_deg",
            "altimeter_pa",
            "sea_level_pressure_pa",
            "precip_mm_last_5m",
        ]:
            assert df[col].dtype == "float32", f"column {col} has wrong dtype"

        # Checkpoint sentinels exist.
        assert checkpoint_exists(tmp_path, "KNYC", "2024-07-01")
        assert checkpoint_exists(tmp_path, "KMDW", "2024-07-01")

    def test_checkpoint_skip_second_run(self, tmp_path):
        backfill_hf_asos(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            out_dir=tmp_path,
            offline=True,
            fixture_dir=FIXTURE_DIR,
        )
        # Remove the data parquet, but keep the checkpoint \u2014 a second run
        # should skip and NOT re-create the parquet file.
        data_path = tmp_path / "station=KNYC" / "date=2024-07-01" / "data.parquet"
        data_path.unlink()
        summary2 = backfill_hf_asos(
            stations=["KNYC"],
            start="2024-07-01",
            end="2024-07-01",
            out_dir=tmp_path,
            offline=True,
            fixture_dir=FIXTURE_DIR,
        )
        assert summary2["windows_processed"] == 0
        assert summary2["windows_skipped"] == 1
        assert not data_path.exists()

    def test_missing_fixture_returns_empty(self, tmp_path):
        summary = backfill_hf_asos(
            stations=["KXYZ"],
            start="2024-07-01",
            end="2024-07-01",
            out_dir=tmp_path,
            offline=True,
            fixture_dir=FIXTURE_DIR,
        )
        assert summary["rows_written"] == 0
        assert summary["files_written"] == 0
        # Checkpoint is still written so re-runs won't re-try the window.
        assert checkpoint_exists(tmp_path, "KXYZ", "2024-07-01")


class TestWritePartitioned:
    def test_empty_input(self, tmp_path):
        n = write_partitioned(pd.DataFrame(columns=OUTPUT_COLUMNS), tmp_path)
        assert n == 0

    def test_two_days_two_files(self, tmp_path):
        ts = pd.to_datetime(
            [
                "2024-07-01T14:00:00Z",
                "2024-07-01T14:02:00Z",
                "2024-07-02T15:00:00Z",
            ],
            utc=True,
        )
        df = pd.DataFrame({
            "timestamp_utc": ts,
            "station": ["KNYC"] * 3,
            "air_temp_c": pd.Series([25.0, 25.1, 26.0], dtype="float32"),
            "dewpoint_c": pd.Series([20.0, 20.1, 21.0], dtype="float32"),
            "wind_speed_ms": pd.Series([3.0, 3.1, 2.8], dtype="float32"),
            "wind_dir_deg": pd.Series([180.0, 185.0, 190.0], dtype="float32"),
            "altimeter_pa": pd.Series([101325.0] * 3, dtype="float32"),
            "sea_level_pressure_pa": pd.Series([101500.0] * 3, dtype="float32"),
            "precip_mm_last_5m": pd.Series([0.0] * 3, dtype="float32"),
        })
        n = write_partitioned(df, tmp_path)
        assert n == 2
        assert (tmp_path / "station=KNYC" / "date=2024-07-01" / "data.parquet").exists()
        assert (tmp_path / "station=KNYC" / "date=2024-07-02" / "data.parquet").exists()


class TestSynopticResponseParsing:
    def test_parses_observations_block(self):
        payload = {
            "STATION": [
                {
                    "STID": "NYC",  # Synoptic strips leading K sometimes
                    "OBSERVATIONS": {
                        "date_time": [
                            "2024-07-01T14:00:00Z",
                            "2024-07-01T14:02:00Z",
                        ],
                        "air_temp_set_1": [28.0, 28.2],
                        "dew_point_temperature_set_1": [22.0, 22.1],
                        "wind_speed_set_1": [3.0, 3.1],
                        "wind_direction_set_1": [180.0, 185.0],
                        "altimeter_set_1": [101325.0, 101326.0],
                        "sea_level_pressure_set_1": [101500.0, 101501.0],
                        "precip_accum_five_minute_set_1": [0.0, 0.0],
                    },
                }
            ]
        }
        df = parse_synoptic_response(payload, "KNYC")
        assert list(df.columns) == OUTPUT_COLUMNS
        assert len(df) == 2
        assert df.loc[0, "station"] == "KNYC"
        assert abs(df.loc[0, "air_temp_c"] - 28.0) < 1e-5

    def test_empty_payload(self):
        df = parse_synoptic_response({"STATION": []}, "KNYC")
        assert list(df.columns) == OUTPUT_COLUMNS
        assert df.empty

    def test_missing_variable_set(self):
        payload = {
            "STATION": [
                {
                    "STID": "KNYC",
                    "OBSERVATIONS": {
                        "date_time": ["2024-07-01T14:00:00Z"],
                        "air_temp_set_1": [28.0],
                        # wind_direction missing \u2014 should produce NaN column.
                    },
                }
            ]
        }
        df = parse_synoptic_response(payload, "KNYC")
        assert pd.isna(df.loc[0, "wind_dir_deg"])
        assert df.loc[0, "air_temp_c"] == pytest.approx(28.0, abs=1e-5)


class _FakeResponse:
    def __init__(self, status_code: int, json_payload: dict):
        self.status_code = status_code
        self._payload = json_payload

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeClient:
    """Deterministic httpx.Client replacement for tests."""

    def __init__(self, payload: dict, *, status_code: int = 200):
        self._payload = payload
        self._status_code = status_code
        self.calls: list[dict] = []

    def get(self, url: str, params: dict | None = None):
        self.calls.append({"url": url, "params": params or {}})
        return _FakeResponse(self._status_code, self._payload)

    def close(self) -> None:
        pass


class TestFetchStationWindow:
    def test_uses_apikey_query_param(self):
        payload = {
            "STATION": [
                {
                    "STID": "KNYC",
                    "OBSERVATIONS": {
                        "date_time": ["2024-07-01T14:00:00Z"],
                        "air_temp_set_1": [28.0],
                    },
                }
            ]
        }
        client = _FakeClient(payload)
        df = fetch_station_window(
            "KNYC", "2024-07-01", "2024-07-01", apikey="SECRET_KEY", client=client
        )
        assert len(client.calls) == 1
        params = client.calls[0]["params"]
        assert params.get("apikey") == "SECRET_KEY"
        assert "token" not in params, "must use ?apikey= not ?token="
        # Response was parsed into the output schema.
        assert list(df.columns) == OUTPUT_COLUMNS
        assert len(df) == 1

    def test_sends_expected_vars_and_units(self):
        payload = {"STATION": []}
        client = _FakeClient(payload)
        fetch_station_window(
            "KMDW", "2024-07-01", "2024-07-07", apikey="k", client=client
        )
        params = client.calls[0]["params"]
        assert "air_temp" in params["vars"]
        assert "dew_point_temperature" in params["vars"]
        assert "precip_accum_five_minute" in params["vars"]
        assert params["units"] == "temp|C,speed|mps,pres|pa,precip|mm"
        assert params["stid"] == "KMDW"


def test_parse_synoptic_response_fixture_json_smoke():
    """Exercise parser with a small hand-rolled payload, including no data."""
    payload = json.loads('{"STATION": []}')
    df = parse_synoptic_response(payload, "KATL")
    assert df.empty
