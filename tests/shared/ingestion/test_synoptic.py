"""Unit tests for `kalshibot4.shared.ingestion.synoptic` — pure translation
+ DST/LST helpers. `fetch_recent_metars()` hits the Synoptic network and
belongs in integration tests."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np

from kalshibot4.shared.ingestion.synoptic import (
    _float_or_none,
    _get_lst_date,
    _get_station_timezone,
    _int_or_none,
    _parse_omo_from_raw,
    _translate_timeseries_response,
    is_dst_active,
)
from kalshibot4.shared.models import MetarObs

SAMPLE_TIMESERIES = {
    "STATION": [
        {
            "STID": "KNYC",
            "NAME": "CENTRAL PARK, NY",
            "OBSERVATIONS": {
                "date_time": [
                    "2026-04-18T12:00:00Z",
                    "2026-04-18T13:00:00Z",
                ],
                "air_temp_set_1": [60.0, 62.5],
                "dew_point_temperature_set_1": [50.0, 52.0],
                "wind_speed_set_1": [5.0, 7.0],
                "wind_direction_set_1": [180, 200],
                "visibility_set_1": [10.0, 10.0],
                "raw_metar_set_1": [
                    "METAR KNYC 181200Z 18005KT 10SM CLR 16/10 A3000 RMK 10167 20044",
                    "SPECI KNYC 181300Z 20007KT 10SM CLR 17/11 A3000",
                ],
            },
        }
    ]
}


def test_translate_timeseries_returns_metar_obs_in_order():
    observations = _translate_timeseries_response(SAMPLE_TIMESERIES, "KNYC")
    assert len(observations) == 2
    first, second = observations
    assert isinstance(first, MetarObs)
    assert first.station == "KNYC"
    assert first.obs_time_utc == datetime(2026, 4, 18, 12, 0, tzinfo=UTC)
    assert first.temp_f == 60.0
    assert first.dewpoint_f == 50.0
    assert first.wind_speed_kt == 5.0
    assert first.wind_dir_deg == 180
    assert first.visibility_sm == 10.0
    assert first.is_speci is False
    # Second obs is a SPECI per the raw text
    assert second.is_speci is True


def test_translate_timeseries_drops_rows_with_missing_temp():
    payload = {
        "STATION": [
            {
                "OBSERVATIONS": {
                    "date_time": ["2026-04-18T12:00:00Z", "2026-04-18T13:00:00Z"],
                    "air_temp_set_1": [None, 72.0],
                    "raw_metar_set_1": ["", "METAR KNYC ..."],
                }
            }
        ]
    }
    out = _translate_timeseries_response(payload, "KNYC")
    assert len(out) == 1
    assert out[0].temp_f == 72.0


def test_translate_timeseries_empty_station_list():
    assert _translate_timeseries_response({"STATION": []}, "KNYC") == []
    assert _translate_timeseries_response({}, "KNYC") == []


def test_translate_timeseries_missing_dewpoint_is_nan():
    payload = {
        "STATION": [
            {
                "OBSERVATIONS": {
                    "date_time": ["2026-04-18T12:00:00Z"],
                    "air_temp_set_1": [72.0],
                    "dew_point_temperature_set_1": [None],
                    "raw_metar_set_1": [""],
                }
            }
        ]
    }
    out = _translate_timeseries_response(payload, "KNYC")
    assert len(out) == 1
    assert np.isnan(out[0].dewpoint_f)


def test_parse_omo_from_raw_positive():
    # 10167 → sign=0 (+), 167 tenths = 16.7°C → 62.06°F
    raw = "METAR KNYC 181200Z 18005KT 10SM CLR 16/10 A3000 RMK 10167 20044"
    f = _parse_omo_from_raw(raw)
    assert f is not None
    assert abs(f - (16.7 * 9 / 5 + 32)) < 1e-6


def test_parse_omo_from_raw_negative():
    # 11050 → sign=1 (-), 050 tenths = -5.0°C → 23°F
    raw = "METAR KMSP 151200Z RMK 11050 21100"
    f = _parse_omo_from_raw(raw)
    assert f is not None
    assert abs(f - 23.0) < 1e-6


def test_parse_omo_from_raw_no_remark():
    assert _parse_omo_from_raw("METAR KNYC 181200Z 18005KT 10SM CLR 16/10") is None
    assert _parse_omo_from_raw("") is None


def test_int_or_none_rounds():
    assert _int_or_none(None) is None
    assert _int_or_none("bogus") is None
    assert _int_or_none(179.6) == 180
    assert _int_or_none("45") == 45


def test_float_or_none_handles_strings_and_bad_values():
    assert _float_or_none(None) is None
    assert _float_or_none("bogus") is None
    assert _float_or_none("7.5") == 7.5
    assert _float_or_none(7) == 7.0


def test_get_station_timezone_from_stations_yaml():
    # KNYC is in the shipped stations.yaml
    assert _get_station_timezone("KNYC") == "America/New_York"
    assert _get_station_timezone("KLAX") == "America/Los_Angeles"


def test_get_station_timezone_unknown_k_station_falls_back_to_eastern():
    # A K-prefixed station not in yaml should still get an Eastern fallback
    # so the DST helpers never NoneType-crash.
    assert _get_station_timezone("KZZZ") == "America/New_York"


def test_get_lst_date_dst_window_flips_to_prior_day():
    # July 15, 2026 04:30 UTC = 12:30 AM EDT (= 11:30 PM EST on July 14).
    # NWS CLI attributes this to July 14, not July 15.
    utc = datetime(2026, 7, 15, 4, 30, tzinfo=UTC)
    assert _get_lst_date(utc, "KNYC") == date(2026, 7, 14)


def test_get_lst_date_non_dst_month_matches_eastern_offset():
    # January 15, 2026 12:00 UTC = 07:00 EST → still Jan 15.
    utc = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
    assert _get_lst_date(utc, "KNYC") == date(2026, 1, 15)


def test_is_dst_active_summer_vs_winter():
    summer = datetime(2026, 7, 15, 16, 0, tzinfo=UTC)
    winter = datetime(2026, 1, 15, 16, 0, tzinfo=UTC)
    assert is_dst_active("KNYC", summer) is True
    assert is_dst_active("KNYC", winter) is False


def test_is_dst_active_phoenix_never_observes_dst():
    # Arizona (except Navajo Nation) does not observe DST.
    summer = datetime(2026, 7, 15, 16, 0, tzinfo=UTC)
    assert is_dst_active("KPHX", summer) is False
