"""Provider-agnostic METAR helpers — raw-METAR parsing + timezone math.

Extracted from `synoptic.py` so both the legacy Synoptic client and the new
NWS aviationweather client can share the same behaviour bit-for-bit.

Functions here operate on raw METAR text or station metadata only — they do
not hit any upstream API.

DST WINDOW EXPLOIT (preserved from KB3 — see `is_dst_active`):
    NWS CLI uses LOCAL STANDARD TIME for day boundaries regardless of DST.
    During DST, 12:30 AM local daylight time = 11:30 PM LST of the prior day
    and counts toward the prior day's max/min.

OMO 6HR MAX (preserved from KB3 — see `_parse_omo_from_raw`):
    The "1SNTTTT" remark in 6-hourly METARs (00/06/12/18Z) reports the max
    temperature observed in the previous 6 hours.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from kalshibot4.shared.config.loaders import load_stations

__all__ = [
    "_get_lst_date",
    "_get_station_timezone",
    "_parse_omo_from_raw",
    "is_dst_active",
]


def _parse_omo_from_raw(raw_metar: str) -> float | None:
    """Pure parser: scan a raw METAR for the `1SNTTTT` remark and return °F."""
    if not raw_metar:
        return None
    for part in raw_metar.split():
        if len(part) == 5 and part[0] == "1" and part[1] in ("0", "1"):
            try:
                sign = 1 if part[1] == "0" else -1
                temp_tenths_c = int(part[2:]) * sign
                temp_c = temp_tenths_c / 10.0
                return temp_c * 9.0 / 5.0 + 32.0
            except ValueError:
                continue
    return None


def is_dst_active(station_icao: str, utc_time: datetime) -> bool:
    """Whether DST is active at a station's local time.

    See module docstring for the NWS-CLI LST-boundary exploit this enables.
    """
    tz_name = _get_station_timezone(station_icao)
    if tz_name is None:
        return False
    local_time = utc_time.astimezone(ZoneInfo(tz_name))
    return bool(local_time.dst())


def _get_lst_date(utc_time: datetime, station_icao: str) -> date:
    """UTC → local-standard-time date (DST-ignored), matching NWS CLI day rollover."""
    tz_name = _get_station_timezone(station_icao) or "America/New_York"
    tz = ZoneInfo(tz_name)
    # January is guaranteed non-DST for US timezones — gives standard offset.
    jan_time = datetime(utc_time.year, 1, 15, tzinfo=UTC)
    std_offset = jan_time.astimezone(tz).utcoffset()
    if std_offset is None:
        return utc_time.date()
    lst_time = utc_time + std_offset
    return lst_time.date()


def _get_station_timezone(station_icao: str) -> str | None:
    """Look up IANA timezone string for a station via `config/stations.yaml`."""
    stations = load_stations()
    entry = stations.get(station_icao)
    if entry and entry.get("timezone"):
        return str(entry["timezone"])
    if station_icao and station_icao.startswith("K"):
        return "America/New_York"
    return None
