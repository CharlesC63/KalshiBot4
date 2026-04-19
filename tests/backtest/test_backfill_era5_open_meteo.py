"""Tests for the Open-Meteo archive provider in ``scripts.backtest.backfill_era5``.

All tests are offline. The one path that would hit the network
(``fetch_station_open_meteo_archive``) is not exercised directly; tests
mock the client's ``weather_api`` method where needed. The CDS path is
NOT touched by these tests.
"""

from __future__ import annotations

import pathlib
import sys
from unittest import mock

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_era5 import (  # noqa: E402
    OPEN_METEO_SOURCE,
    OUTPUT_COLUMNS,
    aggregate_open_meteo_to_daily,
    build_parser,
    main,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hourly_utc_range(start: str, periods: int, temps_c: list[float] | None = None):
    """Build an hourly UTC DataFrame with given start and length."""
    times = pd.date_range(start=start, periods=periods, freq="1h", tz="UTC")
    if temps_c is None:
        # Deterministic ramp so min/max are predictable.
        temps_c = [float(i) for i in range(periods)]
    return pd.DataFrame({"datetime_utc": times, "temperature_c": temps_c})


# ---------------------------------------------------------------------------
# 1. Celsius → Fahrenheit + daily max/min
# ---------------------------------------------------------------------------


def test_aggregate_celsius_to_fahrenheit_and_daily_max_min():
    """Two NY days of 24 UTC hours each; assert F conversions + max/min/n."""
    # NY is UTC-5 in January (EST). Build 48 hourly UTC rows starting
    # 2024-01-02 05:00Z — that maps to 2024-01-02 00:00 EST, so the two
    # local days are 2024-01-02 and 2024-01-03 with 24 hours each.
    # Temperatures: day 1 = 0..23 °C, day 2 = 10..33 °C.
    temps = [float(i) for i in range(24)] + [float(i + 10) for i in range(24)]
    hourly = _hourly_utc_range("2024-01-02T05:00:00Z", periods=48, temps_c=temps)

    daily = aggregate_open_meteo_to_daily(hourly, "KNYC", "America/New_York")

    assert list(daily.columns) == OUTPUT_COLUMNS
    assert len(daily) == 2
    assert list(daily["n_hours"]) == [24, 24]
    assert list(daily["station"]) == ["KNYC", "KNYC"]
    assert list(daily["tz"]) == ["America/New_York", "America/New_York"]

    # Day 1: 0..23 °C → max 23 °C = 73.4 °F, min 0 °C = 32.0 °F
    assert daily["t_high_f"].iloc[0] == pytest.approx(23 * 9 / 5 + 32, rel=1e-4)
    assert daily["t_low_f"].iloc[0] == pytest.approx(32.0, rel=1e-4)
    # Mean of 0..23 °C = 11.5 °C → 52.7 °F
    assert daily["t_avg_f"].iloc[0] == pytest.approx(11.5 * 9 / 5 + 32, rel=1e-4)

    # Day 2: 10..33 °C → max 33, min 10
    assert daily["t_high_f"].iloc[1] == pytest.approx(33 * 9 / 5 + 32, rel=1e-4)
    assert daily["t_low_f"].iloc[1] == pytest.approx(10 * 9 / 5 + 32, rel=1e-4)


# ---------------------------------------------------------------------------
# 2/3. DST transitions
# ---------------------------------------------------------------------------


def _utc_hours_for_local_date(local_date: str, tz_name: str) -> pd.DataFrame:
    """Return an hourly UTC DataFrame covering exactly the UTC hours whose
    local date (in ``tz_name``) equals ``local_date``.
    """
    # Build a generous UTC window around the target day (local midnight ± 48h).
    local_midnight = pd.Timestamp(local_date, tz=tz_name)
    start_utc = (local_midnight - pd.Timedelta(days=1)).tz_convert("UTC")
    end_utc = (local_midnight + pd.Timedelta(days=2)).tz_convert("UTC")
    times = pd.date_range(
        start=start_utc.floor("h"), end=end_utc.ceil("h"), freq="1h", tz="UTC"
    )
    local = times.tz_convert(tz_name)
    target = pd.Timestamp(local_date).date()
    mask = pd.Series(local.date) == target
    filtered = times[mask.values]
    temps = [float(i) for i in range(len(filtered))]
    return pd.DataFrame({"datetime_utc": filtered, "temperature_c": temps})


def test_aggregate_handles_dst_spring_forward():
    """Spring-forward day in America/New_York has 23 hours; informational."""
    hourly = _utc_hours_for_local_date("2024-03-10", "America/New_York")
    daily = aggregate_open_meteo_to_daily(hourly, "KNYC", "America/New_York")
    assert len(daily) == 1
    assert int(daily["n_hours"].iloc[0]) == 23


def test_aggregate_handles_dst_fall_back():
    """Fall-back day in America/New_York has 25 hours."""
    hourly = _utc_hours_for_local_date("2024-11-03", "America/New_York")
    daily = aggregate_open_meteo_to_daily(hourly, "KNYC", "America/New_York")
    assert len(daily) == 1
    assert int(daily["n_hours"].iloc[0]) == 25


# ---------------------------------------------------------------------------
# 4. Empty input
# ---------------------------------------------------------------------------


def test_aggregate_handles_empty_input():
    empty_hourly = pd.DataFrame(
        {
            "datetime_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
            "temperature_c": pd.Series([], dtype="float64"),
        }
    )
    daily = aggregate_open_meteo_to_daily(empty_hourly, "KNYC", "America/New_York")
    assert list(daily.columns) == OUTPUT_COLUMNS
    assert len(daily) == 0
    # Dtypes preserved from _empty_daily_frame.
    assert str(daily["t_high_f"].dtype) == "float32"
    assert str(daily["n_hours"].dtype) == "int16"


# ---------------------------------------------------------------------------
# 5. Source column
# ---------------------------------------------------------------------------


def test_source_column_value():
    hourly = _hourly_utc_range("2024-06-01T04:00:00Z", periods=24)
    daily = aggregate_open_meteo_to_daily(hourly, "KNYC", "America/New_York")
    assert len(daily) >= 1
    assert (daily["source"] == OPEN_METEO_SOURCE).all()
    assert OPEN_METEO_SOURCE == "OPEN_METEO_ARCHIVE_ERA5"


# ---------------------------------------------------------------------------
# 6/7. CLI flag defaults + acceptance
# ---------------------------------------------------------------------------


def test_provider_flag_defaults_to_cds():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--stations",
            "KNYC",
            "--start",
            "2025-01-01",
            "--end",
            "2025-01-01",
            "--output",
            "/tmp/x",
        ]
    )
    assert args.provider == "cds"


def test_provider_flag_accepts_open_meteo_archive():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--stations",
            "KNYC",
            "--start",
            "2025-01-01",
            "--end",
            "2025-01-01",
            "--output",
            "/tmp/x",
            "--provider",
            "open-meteo-archive",
        ]
    )
    assert args.provider == "open-meteo-archive"


# ---------------------------------------------------------------------------
# 8. Missing API key
# ---------------------------------------------------------------------------


def test_open_meteo_provider_requires_api_key(tmp_path, monkeypatch):
    """main() with --provider open-meteo-archive must raise when the key is unset."""
    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    argv = [
        "--stations",
        "KNYC",
        "--start",
        "2025-01-01",
        "--end",
        "2025-01-01",
        "--output",
        str(tmp_path / "out"),
        "--provider",
        "open-meteo-archive",
    ]
    # Also patch os.environ lookup inside main to be defensive (monkeypatch
    # already removes it, but double-check with an explicit patch dict).
    with mock.patch.dict("os.environ", {}, clear=False):
        # Ensure key is truly absent even if .env.local was sourced earlier.
        import os as _os

        _os.environ.pop("OPEN_METEO_API_KEY", None)
        with pytest.raises((ValueError, SystemExit)) as excinfo:
            main(argv)
    assert "OPEN_METEO_API_KEY" in str(excinfo.value)
