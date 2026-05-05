"""Tests for ``scripts.backtest.backfill_microclimate``.

All tests are offline — no network I/O. HTTP is exercised only through a
fake session whose ``get`` method returns a canned JSON payload.
"""

from __future__ import annotations

import math
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_microclimate import (  # noqa: E402
    _from_open_meteo_name,
    _to_open_meteo_name,
    aggregate_hourly_to_daily,
    aggregation_policy,
    backfill_microclimate,
    build_request_params,
    circular_mean_deg,
    fetch_station_microclimate,
    payload_to_hourly_frame,
    write_partitioned,
)


def test_to_open_meteo_name_translates_lowercase_hpa() -> None:
    assert _to_open_meteo_name("wind_direction_850hpa") == "wind_direction_850hPa"
    assert _to_open_meteo_name("wind_speed_700hpa") == "wind_speed_700hPa"
    assert _to_open_meteo_name("temperature_925hpa") == "temperature_925hPa"
    assert _to_open_meteo_name("relative_humidity_850hpa") == "relative_humidity_850hPa"


def test_to_open_meteo_name_passes_through_non_pressure_vars() -> None:
    assert _to_open_meteo_name("cloud_cover") == "cloud_cover"
    assert _to_open_meteo_name("temperature_2m") == "temperature_2m"
    assert _to_open_meteo_name("wind_speed_10m") == "wind_speed_10m"
    # Idempotent on already-correct names.
    assert _to_open_meteo_name("wind_direction_850hPa") == "wind_direction_850hPa"


def test_from_open_meteo_name_inverse() -> None:
    assert _from_open_meteo_name("wind_direction_850hPa") == "wind_direction_850hpa"
    assert _from_open_meteo_name("cloud_cover") == "cloud_cover"


def test_build_request_params_uses_api_casing_for_pressure_vars() -> None:
    params = build_request_params(
        lat=40.0,
        lon=-74.0,
        start="2024-08-01",
        end="2024-08-02",
        model="gfs_seamless",
        variables=["cloud_cover", "wind_direction_850hpa", "temperature_700hpa"],
    )
    assert params["hourly"] == "cloud_cover,wind_direction_850hPa,temperature_700hPa"


def test_payload_to_hourly_frame_accepts_api_casing() -> None:
    payload = {
        "hourly": {
            "time": ["2024-08-01T00:00", "2024-08-01T01:00"],
            "wind_direction_850hPa": [180.0, 200.0],
            "cloud_cover": [50.0, 60.0],
        }
    }
    df = payload_to_hourly_frame(payload, ["cloud_cover", "wind_direction_850hpa"])
    assert list(df.columns) == ["cloud_cover", "wind_direction_850hpa"]
    assert df["wind_direction_850hpa"].tolist() == [180.0, 200.0]


def test_to_open_meteo_name_aliases_soil_temperature_0cm() -> None:
    # GFS-seamless returns 100% nulls for ``soil_temperature_0cm`` but
    # populated values for ``soil_temperature_0_to_10cm``. Verify the alias.
    assert _to_open_meteo_name("soil_temperature_0cm") == "soil_temperature_0_to_10cm"


def test_from_open_meteo_name_reverses_soil_temperature_alias() -> None:
    assert _from_open_meteo_name("soil_temperature_0_to_10cm") == "soil_temperature_0cm"


def test_build_request_params_sends_aliased_soil_temperature() -> None:
    params = build_request_params(
        lat=41.786,
        lon=-87.752,
        start="2024-06-01",
        end="2024-06-02",
        model="gfs_seamless",
        variables=["temperature_2m", "soil_temperature_0cm"],
    )
    # The wire name must be the populated variant, not the canonical name.
    hourly_param = params["hourly"]
    assert "soil_temperature_0_to_10cm" in hourly_param
    assert "soil_temperature_0cm," not in hourly_param  # canonical not on wire
    assert not hourly_param.endswith("soil_temperature_0cm")


def test_payload_to_hourly_frame_renames_aliased_soil_temperature_back() -> None:
    # API returns the aliased name; parquet column must be the canonical name.
    payload = {
        "hourly": {
            "time": ["2024-06-01T00:00", "2024-06-01T01:00"],
            "temperature_2m": [20.0, 19.5],
            "soil_temperature_0_to_10cm": [24.7, 24.1],
        }
    }
    df = payload_to_hourly_frame(
        payload, ["temperature_2m", "soil_temperature_0cm"]
    )
    assert list(df.columns) == ["temperature_2m", "soil_temperature_0cm"]
    assert df["soil_temperature_0cm"].tolist() == [24.7, 24.1]

# ---------------------------------------------------------------------------
# 1. Aggregation policy dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variable,expected",
    [
        ("temperature_2m", "mean"),
        ("dew_point_2m", "mean"),
        ("soil_temperature_0cm", "mean"),
        ("wind_speed_10m", "mean"),
        ("wind_speed_850hpa", "mean"),
        ("relative_humidity_850hpa", "mean"),
        ("cloud_cover", "mean"),
        ("cloud_cover_low", "mean"),
        ("shortwave_radiation", "mean"),
        ("wind_direction_10m", "circular_mean"),
        ("wind_direction_850hpa", "circular_mean"),
        ("wind_direction_700hpa", "circular_mean"),
        ("wind_direction_925hpa", "circular_mean"),
        ("precipitation", "sum"),
        ("cape", "max"),
        ("boundary_layer_height", "max"),
    ],
)
def test_aggregation_policy_maps_each_required_variable(variable: str, expected: str):
    assert aggregation_policy(variable) == expected


# ---------------------------------------------------------------------------
# 2. Circular mean primitive
# ---------------------------------------------------------------------------


def test_circular_mean_wraps_across_zero():
    # 350° and 10° should average to 0°, not 180°.
    got = circular_mean_deg(np.array([350.0, 10.0]))
    # arctan2 may return ~360 or ~0; normalise.
    assert math.isclose(got % 360.0, 0.0, abs_tol=1e-6) or math.isclose(
        got % 360.0, 360.0, abs_tol=1e-6
    )


def test_circular_mean_ignores_nan():
    got = circular_mean_deg(np.array([90.0, np.nan, 90.0]))
    assert math.isclose(got, 90.0, abs_tol=1e-6)


def test_circular_mean_all_nan_returns_nan():
    got = circular_mean_deg(np.array([np.nan, np.nan]))
    assert math.isnan(got)


# ---------------------------------------------------------------------------
# 3. Daily aggregation end-to-end
# ---------------------------------------------------------------------------


def _two_day_hourly_frame() -> pd.DataFrame:
    """48-hour frame spanning exactly two calendar days."""
    idx = pd.date_range("2024-08-01T00:00", periods=48, freq="h")
    return pd.DataFrame(
        {
            "temperature_2m": np.concatenate([np.full(24, 20.0), np.full(24, 30.0)]),
            "cape": np.concatenate(
                [np.arange(24, dtype=float), np.arange(24, 48, dtype=float)]
            ),
            "precipitation": np.concatenate(
                [np.full(24, 0.5), np.full(24, 1.0)]
            ),
            "wind_direction_10m": np.concatenate(
                [np.full(24, 350.0), np.full(24, 10.0)]
            ),
            "boundary_layer_height": np.concatenate(
                [np.arange(24, dtype=float) * 100.0, np.arange(24, dtype=float) * 200.0]
            ),
        },
        index=idx,
    )


def test_aggregate_hourly_to_daily_mean_sum_max_circular():
    hourly = _two_day_hourly_frame()
    daily = aggregate_hourly_to_daily(
        hourly,
        [
            "temperature_2m",
            "cape",
            "precipitation",
            "wind_direction_10m",
            "boundary_layer_height",
        ],
    )
    # Two rows, one per day.
    assert len(daily) == 2
    # Temperature: daily mean
    assert math.isclose(daily.iloc[0]["temperature_2m"], 20.0)
    assert math.isclose(daily.iloc[1]["temperature_2m"], 30.0)
    # CAPE: daily max
    assert daily.iloc[0]["cape"] == 23.0
    assert daily.iloc[1]["cape"] == 47.0
    # Precipitation: daily sum
    assert math.isclose(daily.iloc[0]["precipitation"], 24 * 0.5)
    assert math.isclose(daily.iloc[1]["precipitation"], 24 * 1.0)
    # Wind direction: circular mean (constant per day).
    assert math.isclose(daily.iloc[0]["wind_direction_10m"], 350.0, abs_tol=1e-6)
    assert math.isclose(daily.iloc[1]["wind_direction_10m"], 10.0, abs_tol=1e-6)
    # Boundary-layer height: daily max
    assert daily.iloc[0]["boundary_layer_height"] == 2300.0
    assert daily.iloc[1]["boundary_layer_height"] == 4600.0


def test_aggregate_skips_missing_variables_without_raising():
    hourly = _two_day_hourly_frame().drop(columns=["cape"])
    daily = aggregate_hourly_to_daily(
        hourly,
        ["temperature_2m", "cape", "precipitation"],
    )
    assert "temperature_2m" in daily.columns
    assert "cape" not in daily.columns
    assert "precipitation" in daily.columns


# ---------------------------------------------------------------------------
# 4. HTTP request params + URL selection
# ---------------------------------------------------------------------------


def test_build_request_params_includes_all_variables_and_timezone():
    params = build_request_params(
        lat=40.78,
        lon=-73.97,
        start="2024-08-01",
        end="2024-08-02",
        model="gfs_seamless",
        variables=["temperature_2m", "wind_speed_10m"],
        api_key="secret",
    )
    assert params["latitude"] == 40.78
    assert params["longitude"] == -73.97
    assert params["hourly"] == "temperature_2m,wind_speed_10m"
    assert params["models"] == "gfs_seamless"
    assert params["timezone"] == "auto"
    assert params["apikey"] == "secret"


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]):
        self._payload = payload
        self.status_code = 200
        self.text = ""

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeSession:
    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: int = 0) -> _FakeResponse:
        self.calls.append((url, dict(params)))
        return _FakeResponse(self.payload)


def _knyc_payload(days: int = 2) -> dict[str, Any]:
    hours = days * 24
    times = pd.date_range("2024-08-01T00:00", periods=hours, freq="h")
    return {
        "latitude": 40.78,
        "longitude": -73.97,
        "timezone": "America/New_York",
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "cloud_cover": [50.0] * hours,
            "wind_speed_10m": [3.0] * hours,
            "shortwave_radiation": [200.0] * hours,
            "wind_direction_850hpa": [180.0] * hours,
        },
    }


def test_fetch_station_microclimate_aggregates_and_targets_historical_host(monkeypatch):
    monkeypatch.setenv("OPEN_METEO_API_KEY", "pro-key")
    session = _FakeSession(_knyc_payload(days=3))
    df = fetch_station_microclimate(
        "KNYC",
        "2024-08-01",
        "2024-08-03",
        model="gfs_seamless",
        api_key="pro-key",
        session=session,
    )
    assert not df.empty
    # Three days in payload → three rows.
    assert len(df) == 3
    # Date is YYYY-MM-DD string in local tz.
    assert list(df["date"]) == ["2024-08-01", "2024-08-02", "2024-08-03"]
    assert set(df.columns) >= {
        "date",
        "station",
        "source",
        "cloud_cover",
        "wind_speed_10m",
        "shortwave_radiation",
        "wind_direction_850hpa",
    }
    # Source column records provenance.
    assert df["source"].iloc[0] == "OPEN_METEO_HISTORICAL_FORECAST_gfs_seamless"
    # We used the Pro host because OPEN_METEO_API_KEY was set.
    assert session.calls, "expected at least one HTTP call"
    url, params = session.calls[0]
    assert "customer-historical-forecast-api.open-meteo.com" in url
    assert params.get("apikey") == "pro-key"


def test_fetch_station_microclimate_returns_empty_for_seasonal_only_station():
    df = fetch_station_microclimate(
        "KATL",
        "2024-08-01",
        "2024-08-02",
        session=_FakeSession({}),
    )
    assert df.empty


# ---------------------------------------------------------------------------
# 5. Partitioned write
# ---------------------------------------------------------------------------


def test_write_partitioned_creates_station_year_month_layout(tmp_path):
    df = pd.DataFrame(
        {
            "date": ["2024-07-31", "2024-08-01", "2024-08-15"],
            "station": ["KNYC", "KNYC", "KNYC"],
            "source": ["OPEN_METEO_HISTORICAL_FORECAST_gfs_seamless"] * 3,
            "cloud_cover": [10.0, 20.0, 30.0],
        }
    )
    written = write_partitioned(df, tmp_path)
    assert len(written) == 2  # two distinct months
    assert (tmp_path / "station=KNYC" / "year=2024" / "month=07" / "data.parquet").exists()
    assert (tmp_path / "station=KNYC" / "year=2024" / "month=08" / "data.parquet").exists()
    aug = pd.read_parquet(
        tmp_path / "station=KNYC" / "year=2024" / "month=08" / "data.parquet"
    )
    assert list(aug["date"]) == ["2024-08-01", "2024-08-15"]


# ---------------------------------------------------------------------------
# 6. End-to-end with fixture payloads (no network)
# ---------------------------------------------------------------------------


def test_backfill_microclimate_writes_parquet_for_knyc_fixture(tmp_path):
    results = backfill_microclimate(
        stations=["KNYC"],
        start="2024-08-01",
        end="2024-08-02",
        output_root=tmp_path,
        fixture_payloads={"KNYC": _knyc_payload(days=2)},
        sleep_fn=lambda *_: None,
    )
    assert "KNYC" in results
    written = tmp_path / "station=KNYC" / "year=2024" / "month=08" / "data.parquet"
    assert written.exists()
    out = pd.read_parquet(written)
    assert list(out["date"]) == ["2024-08-01", "2024-08-02"]
    for col in ("cloud_cover", "wind_speed_10m", "shortwave_radiation", "wind_direction_850hpa"):
        assert col in out.columns


def test_backfill_microclimate_skips_non_overlap_stations(tmp_path):
    results = backfill_microclimate(
        stations=["KATL", "KDCA"],
        start="2024-08-01",
        end="2024-08-02",
        output_root=tmp_path,
        fixture_payloads={"KATL": _knyc_payload(days=1)},
        sleep_fn=lambda *_: None,
    )
    assert results == {}
    assert not any(tmp_path.iterdir())


# ---------------------------------------------------------------------------
# 7. Payload -> frame parsing
# ---------------------------------------------------------------------------


def test_payload_to_hourly_frame_preserves_nan_for_missing_vars():
    payload = _knyc_payload(days=1)
    df = payload_to_hourly_frame(
        payload, ["cloud_cover", "nonexistent_variable"]
    )
    assert len(df) == 24
    assert df["nonexistent_variable"].isna().all()


# ---------------------------------------------------------------------------
# 8. FIX-STAGE2-MICRO-V2: per-station UTC hour slices
# ---------------------------------------------------------------------------


from scripts.backtest.backfill_microclimate import (  # noqa: E402
    _STATION_HOUR_SLICES,
    extract_hour_slices,
)


def _hourly_frame_with_offset(days: int, utc_offset_seconds: int) -> pd.DataFrame:
    """Build a local-tz hourly frame whose values encode the local hour.

    Each row's ``hour_signal`` is the local hour (0–23) so we can verify
    that the UTC-hour selector picks the right rows after offsetting.
    """
    hours = days * 24
    idx = pd.date_range("2024-08-01T00:00", periods=hours, freq="h")
    df = pd.DataFrame(
        {
            "wind_direction_925hpa": [50.0 + (i % 24) for i in range(hours)],
            "wind_speed_925hpa": [3.0 + 0.1 * (i % 24) for i in range(hours)],
            "temperature_2m": [20.0 + (i % 24) for i in range(hours)],
            "soil_temperature_0cm": [10.0 + (i % 24) for i in range(hours)],
        },
        index=idx,
    )
    df.attrs["utc_offset_seconds"] = utc_offset_seconds
    return df


def test_extract_hour_slices_picks_correct_utc_hour():
    # Chicago is UTC-5 in summer (CDT). Local hour 14 == UTC hour 19.
    df = _hourly_frame_with_offset(days=3, utc_offset_seconds=-5 * 3600)
    out = extract_hour_slices(
        df,
        ["wind_direction_925hpa", "wind_speed_925hpa"],
        hours_utc=[19],
    )
    # One row per local calendar day (3 days).
    assert len(out) == 3
    # Columns are renamed.
    assert list(out.columns) == [
        "wind_direction_925hpa_h19",
        "wind_speed_925hpa_h19",
    ]
    # 19 UTC = 14 local. The values encode local-hour, so should be 50+14=64.
    assert out.iloc[0]["wind_direction_925hpa_h19"] == 64.0
    # 14 local hour: 3 + 0.1*14 = 4.4
    assert math.isclose(out.iloc[0]["wind_speed_925hpa_h19"], 4.4, abs_tol=1e-9)


def test_extract_hour_slices_multiple_hours_join_outer():
    df = _hourly_frame_with_offset(days=2, utc_offset_seconds=-5 * 3600)
    out = extract_hour_slices(
        df,
        ["temperature_2m"],
        hours_utc=[9, 19],
    )
    # h09 UTC = 04 local: 20+4 = 24.0; h19 UTC = 14 local: 20+14 = 34.0
    assert "temperature_2m_h09" in out.columns
    assert "temperature_2m_h19" in out.columns
    assert out.iloc[0]["temperature_2m_h09"] == 24.0
    assert out.iloc[0]["temperature_2m_h19"] == 34.0


def test_extract_hour_slices_empty_input_returns_empty():
    out = extract_hour_slices(pd.DataFrame(), ["temperature_2m"], [19])
    assert out.empty


def test_extract_hour_slices_no_matching_hour_returns_empty():
    df = _hourly_frame_with_offset(days=1, utc_offset_seconds=0)
    # Only 24 hours; hour 99 will never match.
    out = extract_hour_slices(df, ["temperature_2m"], [99])
    assert out.empty


def test_station_hour_slices_covers_all_overlap_cities():
    # Sanity: every Stage-2 overlap city has a configured hour slice list.
    expected = {"KMDW", "KDEN", "KLAX", "KMIA", "KNYC"}
    assert expected.issubset(set(_STATION_HOUR_SLICES.keys()))
    # All values are non-empty lists of valid UTC hours.
    for st, hours in _STATION_HOUR_SLICES.items():
        assert len(hours) >= 1
        for h in hours:
            assert 0 <= int(h) <= 23


def _kmdw_payload(days: int = 2) -> dict[str, Any]:
    """Synthetic KMDW payload (Chicago, UTC-5 summer) where each variable's
    value at any hour equals (constant + local_hour). Lets tests verify
    UTC-hour slicing picked the right index.
    """
    hours = days * 24
    times = pd.date_range("2024-08-01T00:00", periods=hours, freq="h")
    return {
        "latitude": 41.79,
        "longitude": -87.75,
        "timezone": "America/Chicago",
        "utc_offset_seconds": -5 * 3600,
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "wind_direction_925hpa": [50.0 + (i % 24) for i in range(hours)],
            "wind_speed_925hpa": [3.0 + 0.1 * (i % 24) for i in range(hours)],
            "temperature_2m": [20.0 + (i % 24) for i in range(hours)],
            "soil_temperature_0_to_10cm": [10.0 + (i % 24) for i in range(hours)],
        },
    }


def test_backfill_microclimate_emits_hour_columns_for_kmdw(tmp_path):
    """End-to-end: fixture path produces ``{var}_h{HH}`` columns alongside
    daily aggregates and writes them to the partitioned parquet tree."""
    results = backfill_microclimate(
        stations=["KMDW"],
        start="2024-08-01",
        end="2024-08-02",
        output_root=tmp_path,
        fixture_payloads={"KMDW": _kmdw_payload(days=2)},
        sleep_fn=lambda *_: None,
    )
    assert "KMDW" in results
    df = results["KMDW"]
    # Daily aggregate columns still present.
    for var in ["wind_direction_925hpa", "wind_speed_925hpa",
                "temperature_2m", "soil_temperature_0cm"]:
        assert var in df.columns, f"missing daily column {var}"
    # Hour-specific columns present at the configured hours [9, 19].
    for var in ["wind_direction_925hpa", "wind_speed_925hpa",
                "temperature_2m", "soil_temperature_0cm"]:
        for h in (9, 19):
            col = f"{var}_h{h:02d}"
            assert col in df.columns, f"missing hour column {col}"
    # h19 UTC = 14 local; temperature value at local hour 14 = 20+14 = 34.0
    assert df.iloc[0]["temperature_2m_h19"] == 34.0
    # h09 UTC = 04 local; temperature value at local hour 4 = 20+4 = 24.0
    assert df.iloc[0]["temperature_2m_h09"] == 24.0


def test_fetch_station_microclimate_emits_hour_columns(monkeypatch):
    """Live-fetch path (mocked session) also produces hour-specific columns."""
    monkeypatch.setenv("OPEN_METEO_API_KEY", "pro-key")
    session = _FakeSession(_kmdw_payload(days=2))
    df = fetch_station_microclimate(
        "KMDW",
        start="2024-08-01",
        end="2024-08-02",
        model="gfs_seamless",
        api_key="pro-key",
        session=session,
    )
    assert not df.empty
    # h19 column for KMDW lake-breeze inputs.
    assert "wind_direction_925hpa_h19" in df.columns
    assert "wind_speed_925hpa_h19" in df.columns
    # h09 column for daily-min features.
    assert "wind_direction_925hpa_h09" in df.columns
