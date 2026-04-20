"""Unit tests for `kalshibot4.shared.ingestion.metar_utils`.

These helpers were extracted from `synoptic.py` in PR A. We copy a minimal
subset of the originally-Synoptic-located tests here to prove the move was
behaviour-preserving; the full suite still lives in `test_synoptic.py` and
exercises the re-exported names.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from kalshibot4.shared.ingestion.metar_utils import (
    _get_lst_date,
    _get_station_timezone,
    _parse_omo_from_raw,
    is_dst_active,
)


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


def test_get_lst_date_dst_window_flips_to_prior_day():
    # July 15, 2026 04:30 UTC = 12:30 AM EDT (= 11:30 PM EST on July 14).
    utc = datetime(2026, 7, 15, 4, 30, tzinfo=UTC)
    assert _get_lst_date(utc, "KNYC") == date(2026, 7, 14)


def test_get_lst_date_non_dst_month_matches_eastern_offset():
    utc = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
    assert _get_lst_date(utc, "KNYC") == date(2026, 1, 15)


def test_is_dst_active_summer_vs_winter():
    summer = datetime(2026, 7, 15, 16, 0, tzinfo=UTC)
    winter = datetime(2026, 1, 15, 16, 0, tzinfo=UTC)
    assert is_dst_active("KNYC", summer) is True
    assert is_dst_active("KNYC", winter) is False


def test_is_dst_active_phoenix_never_observes_dst():
    summer = datetime(2026, 7, 15, 16, 0, tzinfo=UTC)
    assert is_dst_active("KPHX", summer) is False


def test_get_station_timezone_from_stations_yaml():
    assert _get_station_timezone("KNYC") == "America/New_York"
    assert _get_station_timezone("KLAX") == "America/Los_Angeles"


def test_get_station_timezone_unknown_k_station_falls_back_to_eastern():
    assert _get_station_timezone("KZZZ") == "America/New_York"
