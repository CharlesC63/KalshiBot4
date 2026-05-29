"""Unit tests for ``kalshibot4.shared.util.dates`` — the LST settlement-day
boundary that Kalshi/NWS-CLI uses (DST-ignored)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from kalshibot4.shared.util.dates import local_day, station_std_utc_offset


def test_local_day_eastern_non_dst():
    # 2026-01-15 03:00 UTC - 5h (EST) = 2026-01-14 22:00 → local day 01-14.
    utc = datetime(2026, 1, 15, 3, 0, tzinfo=UTC)
    assert local_day(utc, "KNYC") == date(2026, 1, 14)


def test_local_day_western_differs_from_utc_day():
    # 2026-04-18 02:00 UTC: UTC calendar day is 04-18, but KLAX standard offset
    # (-8h, DST-ignored) puts it at 04-17 18:00 → local day 04-17.
    utc = datetime(2026, 4, 18, 2, 0, tzinfo=UTC)
    assert utc.date() == date(2026, 4, 18)  # UTC day
    assert local_day(utc, "KLAX") == date(2026, 4, 17)  # local (LST) day differs


def test_local_day_is_dst_ignored():
    # July (DST) instant just after local-daylight midnight still counts toward
    # the prior LST day: 2026-07-15 04:30 UTC = 12:30 AM EDT = 11:30 PM EST 07-14.
    utc = datetime(2026, 7, 15, 4, 30, tzinfo=UTC)
    assert local_day(utc, "KNYC") == date(2026, 7, 14)


def test_local_day_naive_is_assumed_utc():
    naive = datetime(2026, 4, 18, 2, 0)
    aware = datetime(2026, 4, 18, 2, 0, tzinfo=UTC)
    assert local_day(naive, "KLAX") == local_day(aware, "KLAX") == date(2026, 4, 17)


def test_local_day_phoenix_no_dst_equals_wallclock_year_round():
    # KPHX never observes DST, so the standard offset (-7h) holds all year.
    for month in (1, 7):
        utc = datetime(2026, month, 10, 5, 0, tzinfo=UTC)
        assert local_day(utc, "KPHX") == (utc + timedelta(hours=-7)).date()


def test_station_std_utc_offset_known_standard_offsets():
    assert station_std_utc_offset("KNYC", 2026) == timedelta(hours=-5)  # EST
    assert station_std_utc_offset("KLAX", 2026) == timedelta(hours=-8)  # PST
    assert station_std_utc_offset("KDEN", 2026) == timedelta(hours=-7)  # MST
    assert station_std_utc_offset("KPHX", 2026) == timedelta(hours=-7)  # MST (no DST)


def test_station_std_utc_offset_unknown_station_defaults_eastern():
    assert station_std_utc_offset("ZZZZ", 2026) == timedelta(hours=-5)
