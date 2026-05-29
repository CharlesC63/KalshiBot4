"""Station-local calendar-day helpers — the single source of truth for the
Kalshi / NWS-CLI settlement day boundary.

Kalshi settles daily high/low temperature markets on the NWS CLI report, whose
day boundary is **Local Standard Time (LST), DST-ignored**: midnight to midnight
at the station's *standard-time* UTC offset regardless of whether daylight
saving is in effect (during DST, 00:30 local daylight time counts toward the
*prior* calendar day). Grouping observations or forecasts by the UTC calendar
day — or even by DST-aware wall-clock local time — mis-bins extremes near local
midnight and skews both training truth and live forecasts.

This module defines that boundary once:

* ``local_day`` returns the LST calendar date for a single UTC instant.
* ``station_std_utc_offset`` exposes the constant LST offset so callers grouping
  a whole column (e.g. the ensemble daily-extremes builder) can shift the column
  vectorised instead of calling ``local_day`` per row.

``metar_utils._get_lst_date`` delegates here, so the LST rule lives in exactly
one place.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from kalshibot4.shared.config.loaders import load_stations

# Every traded station is a US ICAO code; fall back to Eastern when a station
# has no timezone configured (mirrors metar_utils / settlement.intelligence).
_DEFAULT_TZ = "America/New_York"

__all__ = ["local_day", "station_std_utc_offset"]


def _station_tz_name(station: str) -> str:
    """IANA timezone string for ``station``, with a US-safe default."""
    entry = load_stations().get(station)
    if entry and entry.get("timezone"):
        return str(entry["timezone"])
    return _DEFAULT_TZ


def station_std_utc_offset(station: str, year: int) -> timedelta:
    """The station's *standard-time* UTC offset (DST-ignored) for ``year``.

    January is non-DST for every US timezone, so the January offset is the
    standard-time offset. The result (negative for US stations) is the value to
    *add* to a UTC instant to reach Local Standard Time. The offset does not vary
    by year for any currently-traded station, but ``year`` is taken explicitly so
    the reference January matches the instant being converted.
    """
    tz = ZoneInfo(_station_tz_name(station))
    jan = datetime(year, 1, 15, tzinfo=tz)
    offset = jan.utcoffset()
    # ZoneInfo always yields an offset for a concrete instant; guard defensively.
    return offset if offset is not None else timedelta(0)


def local_day(valid_time_utc: datetime, station: str) -> date:
    """Station-local **standard-time** calendar date for a UTC instant.

    Matches the NWS CLI / Kalshi settlement day boundary (LST, DST-ignored). A
    naive ``valid_time_utc`` is assumed to already be in UTC.
    """
    if valid_time_utc.tzinfo is None:
        valid_time_utc = valid_time_utc.replace(tzinfo=UTC)
    else:
        valid_time_utc = valid_time_utc.astimezone(UTC)
    offset = station_std_utc_offset(station, valid_time_utc.year)
    return (valid_time_utc + offset).date()
