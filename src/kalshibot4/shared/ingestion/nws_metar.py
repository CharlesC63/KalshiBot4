"""NWS aviationweather.gov METAR client — replacement for Synoptic.

Uses the public aviationweather.gov data API. No auth required. The endpoint
accepts a comma-separated list of ICAO ids, so we batch all configured
stations into a single request per cycle (see `fetch_recent_metars_batch`).

Temperatures in the NWS response are in °C — we convert to °F here so the
`MetarObs` shape stays bit-for-bit compatible with what Synoptic produced
under `units=english`.

Provider-agnostic helpers (`_parse_omo_from_raw`, `_get_lst_date`,
`is_dst_active`, `_get_station_timezone`) live in `metar_utils` and are
shared between this client and the legacy Synoptic client.
"""

from __future__ import annotations

import time
from datetime import UTC, date, datetime

import httpx
import numpy as np
from loguru import logger

from kalshibot4.shared.ingestion.metar_utils import (
    _get_lst_date,
    _parse_omo_from_raw,
)
from kalshibot4.shared.models import MetarObs

NWS_METAR_URL = "https://aviationweather.gov/api/data/metar"
DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_RETRIES = 2
RETRY_BACKOFFS = (1.0, 2.0)

__all__ = [
    "fetch_daily_max_min",
    "fetch_omo_6hr_max",
    "fetch_recent_metars",
    "fetch_recent_metars_batch",
]


def fetch_recent_metars(
    station_icao: str,
    hours_back: int = 6,
    *,
    client: httpx.Client | None = None,
) -> list[MetarObs]:
    """Fetch recent METAR observations for a single station via NWS.

    Thin wrapper around `fetch_recent_metars_batch` for call-site parity with
    the Synoptic client. Returned list is sorted newest-first.
    """
    batch = fetch_recent_metars_batch([station_icao], hours_back=hours_back, client=client)
    return batch.get(station_icao, [])


def fetch_recent_metars_batch(
    icaos: list[str],
    hours_back: int = 6,
    *,
    client: httpx.Client | None = None,
) -> dict[str, list[MetarObs]]:
    """Fetch recent METARs for a batch of stations in a single NWS request.

    Args:
        icaos: ICAO station codes (e.g. ``["KNYC", "KMDW"]``).
        hours_back: Hours of history to request (default 6).
        client: Optional pre-built httpx.Client (tests inject MockTransport).

    Returns:
        Mapping ``{icao: [MetarObs, ...]}`` sorted newest-first per station.
        Stations with no observations are present with an empty list.
    """
    if not icaos:
        return {}

    params = {
        "ids": ",".join(icaos),
        "format": "json",
        "hours": str(hours_back),
        "taf": "false",
    }

    records = _fetch_with_retries(params, client=client)
    if records is None:
        return {icao: [] for icao in icaos}

    # Group records by station so callers see per-icao lists.
    by_station: dict[str, list[dict]] = {icao: [] for icao in icaos}
    for rec in records:
        icao = rec.get("icaoId")
        if not icao:
            continue
        by_station.setdefault(icao, []).append(rec)

    out: dict[str, list[MetarObs]] = {}
    for icao, recs in by_station.items():
        obs = _translate_nws_response(recs)
        obs.sort(key=lambda x: x.obs_time_utc, reverse=True)
        out[icao] = obs
        logger.debug(f"Fetched {len(obs)} METARs for {icao} (NWS)")
    # Ensure every requested station has a key even if NWS omitted it.
    for icao in icaos:
        out.setdefault(icao, [])
    return out


def _fetch_with_retries(
    params: dict[str, str],
    *,
    client: httpx.Client | None = None,
) -> list[dict] | None:
    """Execute the NWS GET with bounded retries on transient 5xx / network errors.

    Returns the parsed JSON list on success, or ``None`` on give-up.
    """
    owned_client = client is None
    http = client or httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS)
    try:
        last_exc: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = http.get(NWS_METAR_URL, params=params)
                if resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"NWS 5xx: {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, list):
                    logger.warning(
                        f"NWS aviationweather returned non-list payload: {type(payload).__name__}"
                    )
                    return []
                return payload
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < MAX_RETRIES:
                    sleep_s = RETRY_BACKOFFS[attempt]
                    logger.debug(
                        f"NWS transient error (attempt {attempt + 1}): "
                        f"{exc} — retrying in {sleep_s}s"
                    )
                    time.sleep(sleep_s)
                    continue
                break
            except httpx.HTTPError as exc:
                # Non-retriable client error (4xx).
                logger.warning(f"NWS aviationweather non-retriable error: {exc}")
                return None
        logger.warning(f"NWS aviationweather gave up after {MAX_RETRIES + 1} attempts: {last_exc}")
        return None
    finally:
        if owned_client:
            http.close()


def _translate_nws_response(records: list[dict]) -> list[MetarObs]:
    """Pure translation: NWS METAR JSON records → list[MetarObs].

    NWS temps/dewpoints are in °C; we convert to °F to match the
    Synoptic-era contract. Missing dewpoints become ``np.nan`` (not ``None``)
    because `MetarObs.dewpoint_f` is typed ``float``.
    """
    out: list[MetarObs] = []
    for rec in records:
        temp_c = _float_or_none(rec.get("temp"))
        if temp_c is None:
            # Skip rows missing the primary temperature reading — matches the
            # Synoptic translator, which also requires ``air_temp`` present.
            continue

        icao = rec.get("icaoId") or ""
        obs_time = _parse_obs_time(rec)
        if obs_time is None:
            continue

        dewp_c = _float_or_none(rec.get("dewp"))
        raw_metar = str(rec.get("rawOb") or "")
        out.append(
            MetarObs(
                station=icao,
                obs_time_utc=obs_time,
                temp_f=_c_to_f(temp_c),
                dewpoint_f=_c_to_f(dewp_c) if dewp_c is not None else np.nan,
                raw_metar=raw_metar,
                is_speci="SPECI" in raw_metar,
                wind_speed_kt=_float_or_none(rec.get("wspd")),
                wind_dir_deg=_parse_wind_dir(rec.get("wdir")),
                visibility_sm=_parse_visibility(rec.get("visib")),
            )
        )
    return out


def _parse_obs_time(rec: dict) -> datetime | None:
    """Best-effort observation timestamp: prefer ``obsTime`` (epoch), else ``reportTime``."""
    obs_time = rec.get("obsTime")
    if obs_time is not None:
        try:
            return datetime.fromtimestamp(int(obs_time), tz=UTC)
        except (TypeError, ValueError, OSError):
            pass
    report_time = rec.get("reportTime")
    if report_time:
        try:
            # NWS ``reportTime`` may be ``"2026-04-18 12:00:00"`` or
            # ISO-8601 with offset; accept both.
            raw = str(report_time).replace("Z", "+00:00").replace(" ", "T")
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed
        except ValueError:
            return None
    return None


def _c_to_f(temp_c: float) -> float:
    return temp_c * 9.0 / 5.0 + 32.0


def _float_or_none(x: object) -> float | None:
    if x is None:
        return None
    try:
        return float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _int_or_none(x: object) -> int | None:
    if x is None:
        return None
    try:
        return round(float(x))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _parse_wind_dir(x: object) -> int | None:
    """Accept int, numeric string, ``"VRB"``, or ``None``."""
    if x is None:
        return None
    if isinstance(x, str) and x.strip().upper() == "VRB":
        return None
    return _int_or_none(x)


def _parse_visibility(x: object) -> float | None:
    """Handle ``"10+"``, ``"P6SM"``, plain numerics, or ``None``.

    - ``"10+"`` → 10.0 (strip trailing plus — value is "at least 10 sm")
    - ``"P6SM"`` → 6.0 (METAR prefix 'P' == "plus", suffix 'SM' stripped)
    - ``"M1/4SM"`` → None (METAR prefix 'M' == "minus"; rare, treated as unparseable)
    - numeric-looking strings → float(str)
    """
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if not s:
        return None
    # Strip the METAR suffix if present.
    if s.upper().endswith("SM"):
        s = s[:-2]
    # METAR "plus" prefix.
    if s.startswith("P"):
        s = s[1:]
    # Trailing "+" from NWS ("10+").
    if s.endswith("+"):
        s = s[:-1]
    return _float_or_none(s)


def fetch_omo_6hr_max(
    station_icao: str,
    utc_time: datetime,
) -> float | None:
    """Fetch the 6-hour observed max from METAR `1SNTTTT` remarks.

    Same contract as the Synoptic version: scans the most recent ~8h of raw
    METARs for the first record carrying the `1SNTTTT` group and returns the
    decoded °F value (or ``None``).
    """
    observations = fetch_recent_metars(station_icao, hours_back=8)
    for obs in observations:
        temp_f = _parse_omo_from_raw(obs.raw_metar)
        if temp_f is not None:
            logger.debug(f"Found OMO 6hr max for {station_icao}: {temp_f:.1f}°F")
            return temp_f
    return None


def fetch_daily_max_min(
    station_icao: str,
    target_date: date,
) -> tuple[float, float]:
    """Fetch daily max/min from METARs using LST day boundaries (matches NWS CLI).

    Args:
        station_icao: ICAO station code.
        target_date: LST date to compute max/min for.

    Returns:
        ``(max_temp_f, min_temp_f)`` in Fahrenheit.

    Raises:
        ValueError: If no observations are available for the LST day.
    """
    observations = fetch_recent_metars(station_icao, hours_back=36)
    if not observations:
        raise ValueError(f"No METAR observations available for {station_icao}")

    valid = [
        obs for obs in observations if _get_lst_date(obs.obs_time_utc, station_icao) == target_date
    ]
    if not valid:
        raise ValueError(f"No METAR observations for {station_icao} on {target_date} (LST)")

    temps = [obs.temp_f for obs in valid]
    return max(temps), min(temps)
