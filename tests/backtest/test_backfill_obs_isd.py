"""Tests for the NOAA ISD provider in ``scripts.backtest.backfill_obs``.

Covers:

- TMP/DEW field parsing (valid, missing sentinel, negative).
- Station-mapping load from ``data/isd_station_mapping.csv`` (all 15 ICAOs,
  correct USAF + WBAN values).
- S3 key format: ``{year}/{usaf}{wban}.csv`` — no dash, no .gz.
- HTTPS fallback URL construction when S3 raises ``ClientError``.
- FM-15 filter in CSV parse.
- ``to_daily`` produces ``(station, date, target, obs)`` rows with both
  max and min per (station, date) in Fahrenheit.

All tests are offline (S3 + HTTPS mocked).
"""

from __future__ import annotations

import io
import pathlib
import sys
from datetime import date
from unittest.mock import MagicMock

import pandas as pd
import pytest
from botocore.exceptions import ClientError

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_obs import (  # noqa: E402
    OUTPUT_COLUMNS,
    ISDProvider,
    _parse_isd_tmp_field,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


REAL_MAPPING = _REPO / "data" / "isd_station_mapping.csv"


@pytest.fixture
def provider_with_mock_s3() -> tuple[ISDProvider, MagicMock]:
    """Build an ``ISDProvider`` with a mock S3 client pointing at the real mapping."""
    mock_s3 = MagicMock()
    provider = ISDProvider(REAL_MAPPING, s3_client=mock_s3)
    return provider, mock_s3


# ---------------------------------------------------------------------------
# _parse_isd_tmp_field
# ---------------------------------------------------------------------------


def test_parse_tmp_field_valid() -> None:
    assert _parse_isd_tmp_field("+0061,5") == (6.1, "5")


def test_parse_tmp_field_missing() -> None:
    # +9999 is the ISD sentinel for missing temperature.
    assert _parse_isd_tmp_field("+9999,9") == (None, "9")


def test_parse_tmp_field_negative() -> None:
    assert _parse_isd_tmp_field("-0037,1") == (-3.7, "1")


# ---------------------------------------------------------------------------
# Station mapping
# ---------------------------------------------------------------------------


def test_station_mapping_loaded(provider_with_mock_s3: tuple[ISDProvider, MagicMock]) -> None:
    provider, _ = provider_with_mock_s3
    mapping = provider.mapping

    # All 15 validated stations must be present.
    expected_icaos = {
        "KNYC", "KMDW", "KHOU", "KPHX", "KDFW",
        "KDEN", "KATL", "KLAX", "KSFO", "KMIA",
        "KBOS", "KSEA", "KDCA", "KMSP", "KLAS",
    }
    assert set(mapping) == expected_icaos

    # Spot-check a few USAF/WBAN pairs from the validated CSV.
    assert mapping["KNYC"] == ("725053", "94728")
    assert mapping["KMDW"] == ("725340", "14819")
    assert mapping["KLAX"] == ("722950", "23174")
    assert mapping["KDFW"] == ("722590", "03927")
    assert mapping["KDEN"] == ("725650", "03017")


# ---------------------------------------------------------------------------
# _download_year — S3 primary path
# ---------------------------------------------------------------------------


def test_fetch_year_s3_key_format(
    provider_with_mock_s3: tuple[ISDProvider, MagicMock],
) -> None:
    provider, mock_s3 = provider_with_mock_s3
    body = MagicMock()
    body.read.return_value = b"STATION,DATE,REPORT_TYPE\n"
    mock_s3.get_object.return_value = {"Body": body}

    # KNYC → usaf=725053, wban=94728; 2024 → key must be "2024/72505394728.csv".
    raw = provider._download_year("725053", "94728", 2024)
    assert raw == b"STATION,DATE,REPORT_TYPE\n"

    mock_s3.get_object.assert_called_once()
    _, kwargs = mock_s3.get_object.call_args
    assert kwargs["Bucket"] == "noaa-global-hourly-pds"
    assert kwargs["Key"] == "2024/72505394728.csv"
    # Key must not contain a dash or a .gz extension (regression guard).
    assert "-" not in kwargs["Key"]
    assert not kwargs["Key"].endswith(".gz")


# ---------------------------------------------------------------------------
# _download_year — HTTPS fallback on S3 error
# ---------------------------------------------------------------------------


def test_fetch_year_fallback_to_https(
    provider_with_mock_s3: tuple[ISDProvider, MagicMock],
) -> None:
    provider, mock_s3 = provider_with_mock_s3
    # S3 raises — provider must fall back to HTTPS.
    mock_s3.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "boom"}}, "GetObject"
    )

    mock_session = MagicMock()
    mock_response = MagicMock()
    mock_response.content = b"STATION,DATE,REPORT_TYPE\n"
    mock_response.raise_for_status = MagicMock()
    mock_session.get.return_value = mock_response
    provider._http = mock_session  # inject

    raw = provider._download_year("725053", "94728", 2024)
    assert raw == b"STATION,DATE,REPORT_TYPE\n"
    mock_session.get.assert_called_once()
    url_arg = mock_session.get.call_args[0][0]
    assert url_arg == (
        "https://www.ncei.noaa.gov/data/global-hourly/access/2024/72505394728.csv"
    )


# ---------------------------------------------------------------------------
# _parse_year — FM-15 filter
# ---------------------------------------------------------------------------


def test_parse_csv_filters_fm15(
    provider_with_mock_s3: tuple[ISDProvider, MagicMock],
) -> None:
    provider, _ = provider_with_mock_s3
    # Synthetic 4-row CSV with mixed REPORT_TYPE. All multi-subfield cells
    # (TMP/DEW/WND/SLP/VIS) are quoted because ISD subfield separators are
    # commas, which would otherwise collide with CSV record separators.
    csv_body = (
        "STATION,DATE,REPORT_TYPE,TMP,DEW,WND,SLP,VIS\n"
        "72505394728,2024-04-19T14:53:00,FM-15,\"+0061,5\",\"+0045,5\",\"180,1,N,0050,1\",\"10132,1\",\"016093,1,N,1\"\n"
        "72505394728,2024-04-19T14:55:00,FM-12,\"+0062,5\",\"+0046,5\",\"180,1,N,0050,1\",\"10132,1\",\"016093,1,N,1\"\n"
        "72505394728,2024-04-19T15:53:00,FM-15,\"+0073,5\",\"+0050,5\",\"190,1,N,0060,1\",\"10130,1\",\"016093,1,N,1\"\n"
        "72505394728,2024-04-19T16:00:00,SAO,\"+0080,5\",\"+0055,5\",\"200,1,N,0070,1\",\"10129,1\",\"016093,1,N,1\"\n"
    )
    out = provider._parse_year(csv_body.encode("utf-8"))
    assert len(out) == 2
    # Only FM-15 rows; TMP decoded to Celsius.
    tmp_vals = sorted(out["tmp_c"].tolist())
    assert tmp_vals == [6.1, 7.3]
    # Dedup check: station/timestamp columns present.
    assert set(["station", "timestamp", "tmp_c", "dew_c", "wind_mps"]).issubset(
        out.columns
    )


def test_parse_year_handles_missing_tmp_sentinel(
    provider_with_mock_s3: tuple[ISDProvider, MagicMock],
) -> None:
    provider, _ = provider_with_mock_s3
    csv_body = (
        "STATION,DATE,REPORT_TYPE,TMP,DEW,WND,SLP,VIS\n"
        "72505394728,2024-04-19T14:53:00,FM-15,\"+9999,9\",\"+9999,9\",\"999,9,9,9999,9\",\"99999,9\",\"999999,9,N,9\"\n"
        "72505394728,2024-04-19T15:53:00,FM-15,\"+0073,5\",\"+0050,5\",\"190,1,N,0060,1\",\"10130,1\",\"016093,1,N,1\"\n"
    )
    out = provider._parse_year(csv_body.encode("utf-8"))
    # First row's tmp_c should be NaN (sentinel → None → NaN in float col),
    # second is 7.3.
    assert len(out) == 2
    assert pd.isna(out.iloc[0]["tmp_c"])
    assert out.iloc[1]["tmp_c"] == 7.3


# ---------------------------------------------------------------------------
# to_daily
# ---------------------------------------------------------------------------


def test_to_daily_produces_max_min_rows(
    provider_with_mock_s3: tuple[ISDProvider, MagicMock],
) -> None:
    provider, _ = provider_with_mock_s3
    # 3 hourly rows, one station, one UTC day. tmp_c values: 0, 10, 20 → °F: 32, 50, 68.
    hourly = pd.DataFrame(
        {
            "station": ["KNYC", "KNYC", "KNYC"],
            "timestamp": pd.to_datetime(
                [
                    "2024-04-19T06:53:00Z",
                    "2024-04-19T14:53:00Z",
                    "2024-04-19T20:53:00Z",
                ],
                utc=True,
            ),
            "tmp_c": [0.0, 10.0, 20.0],
            "tmp_qc": ["5", "5", "5"],
            "dew_c": [None, None, None],
            "dew_qc": [None, None, None],
            "wind_dir_deg": [None, None, None],
            "wind_mps": [None, None, None],
            "slp_hpa": [None, None, None],
            "vis_m": [None, None, None],
        }
    )

    daily = provider.to_daily(hourly)
    assert list(daily.columns) == OUTPUT_COLUMNS
    # Exactly 2 rows: max + min for (KNYC, 2024-04-19).
    assert len(daily) == 2
    assert set(daily["target"]) == {"max", "min"}
    max_row = daily[daily["target"] == "max"].iloc[0]
    min_row = daily[daily["target"] == "min"].iloc[0]
    assert max_row["station"] == "KNYC"
    assert max_row["date"] == "2024-04-19"
    assert max_row["obs"] == pytest.approx(68.0)
    assert min_row["obs"] == pytest.approx(32.0)


def test_to_daily_empty_returns_schema(
    provider_with_mock_s3: tuple[ISDProvider, MagicMock],
) -> None:
    provider, _ = provider_with_mock_s3
    out = provider.to_daily(pd.DataFrame(columns=["station", "timestamp", "tmp_c"]))
    assert list(out.columns) == OUTPUT_COLUMNS
    assert len(out) == 0


# ---------------------------------------------------------------------------
# fetch_station — integration across download + parse + date filter
# ---------------------------------------------------------------------------


def test_fetch_station_assembles_and_filters_dates(
    provider_with_mock_s3: tuple[ISDProvider, MagicMock],
) -> None:
    provider, mock_s3 = provider_with_mock_s3
    # Two rows: one inside the requested window, one outside.
    csv_body = (
        "STATION,DATE,REPORT_TYPE,TMP,DEW,WND,SLP,VIS\n"
        "72505394728,2024-04-19T14:53:00,FM-15,\"+0061,5\",\"+0045,5\",\"180,1,N,0050,1\",\"10132,1\",\"016093,1,N,1\"\n"
        "72505394728,2024-05-02T14:53:00,FM-15,\"+0073,5\",\"+0050,5\",\"190,1,N,0060,1\",\"10130,1\",\"016093,1,N,1\"\n"
    )
    body = MagicMock()
    body.read.return_value = csv_body.encode("utf-8")
    mock_s3.get_object.return_value = {"Body": body}

    out = provider.fetch_station("KNYC", date(2024, 4, 1), date(2024, 4, 30))
    assert len(out) == 1
    assert (out["station"] == "KNYC").all()
    assert out.iloc[0]["tmp_c"] == 6.1
