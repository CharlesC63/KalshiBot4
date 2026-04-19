"""ASOS observation backfill — Synoptic primary, IEM fallback.

Downloads hourly temperature observations and computes daily max/min per
station. Two upstream sources are used, in order:

1. **Synoptic Data** ``/v2/stations/timeseries`` (enterprise tier, ~1 year
   history). Preferred because it does not rate-limit anywhere near as
   aggressively as IEM.
2. **Iowa Environmental Mesonet ASOS archive** CGI (``asos.py``). Used as
   a fallback when Synoptic returns an error or has a gap for a given
   ``(station, day-chunk)`` slice. IEM is self-throttled to ≤10 req/min
   and honours 429 with capped exponential backoff + jitter.

Why the fallback design
-----------------------
Issue #28 documented a 60-day × 15-station backfill against IEM that
produced exactly one successful fetch followed by HTTP 429 on every
subsequent request (IEM ToS: self-throttle to ≤10 req/min). Synoptic now
has a 1-year enterprise key restored (tracked separately in #36 — that
1-year ceiling is the hard limit on the training window), so we invert
the priority.

Schema (unchanged — downstream consumers depend on this)
--------------------------------------------------------
``[station, date, target, obs]``

- ``station``: ICAO (uppercase)
- ``date``: ``YYYY-MM-DD``
- ``target``: ``"max"`` or ``"min"``
- ``obs``: daily extreme temperature, **°F**

Checkpointing
-------------
Each ``(station, chunk_start)`` is cached under
``{output.parent}/_checkpoints_obs/{station}_{chunk_start}.parquet`` and
skipped on re-run. A sentinel ``.done`` marker is written even when the
chunk produced zero rows (e.g. all sources exhausted their retries) so
we do not loop forever on a permanent upstream outage.

Environment
-----------
- ``SYNOPTIC_TOKEN`` — Synoptic enterprise apikey. If unset, the script
  logs a warning and runs in IEM-only mode (still throttled).
- ``KB4_IEM_RATE_LIMIT_RPM`` (default ``10``) — IEM requests per minute.
- ``KB4_IEM_MAX_RETRIES`` (default ``5``) — IEM retries on 429 before
  skipping a chunk with a logged warning.

Usage
-----
::

    python scripts/backtest/backfill_obs.py \\
        --stations KNYC,KMDW \\
        --start 2024-01-01 --end 2024-12-31 \\
        --output data/backtest/obs.parquet

    # Offline fixture mode (no network)
    python scripts/backtest/backfill_obs.py \\
        --offline \\
        --fixture tests/backtest/fixtures/tiny_backtest.parquet \\
        --output /tmp/obs.parquet

Citations
---------
- Synoptic Data API v2: https://docs.synopticdata.com/services/time-series
- IEM ASOS archive: https://mesonet.agron.iastate.edu/ASOS/
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import random
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Iterable

import boto3
import botocore
import botocore.config
import botocore.exceptions
import pandas as pd
import requests
from loguru import logger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
SYNOPTIC_TIMESERIES_URL = "https://api.synopticdata.com/v2/stations/timeseries"

TIMEOUT_S = 30

# Default IEM rate-limit config (overridable via env).
DEFAULT_IEM_RATE_LIMIT_RPM = 10
DEFAULT_IEM_MAX_RETRIES = 5

# Exponential backoff schedule for IEM 429s (seconds). Capped at 300s
# (5 minutes) per issue #31 acceptance criteria.
IEM_BACKOFF_SCHEDULE_S: tuple[float, ...] = (30.0, 60.0, 120.0, 240.0, 300.0)

# Jitter added uniformly on top of each backoff delay [0, JITTER_S).
IEM_BACKOFF_JITTER_S = 5.0

# Chunk granularity for fetching + checkpointing (days per slice).
DEFAULT_CHUNK_DAYS = 7

# Output schema (do NOT change — downstream consumers depend on this).
OUTPUT_COLUMNS: list[str] = ["station", "date", "target", "obs"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RateLimitConfig:
    """IEM self-throttle + retry config."""

    rpm: int = DEFAULT_IEM_RATE_LIMIT_RPM
    max_retries: int = DEFAULT_IEM_MAX_RETRIES

    @property
    def min_interval_s(self) -> float:
        # ≤10 rpm → ≥6s between requests.
        return 60.0 / max(self.rpm, 1)


def load_rate_limit_config_from_env() -> RateLimitConfig:
    rpm = int(os.environ.get("KB4_IEM_RATE_LIMIT_RPM", DEFAULT_IEM_RATE_LIMIT_RPM))
    retries = int(os.environ.get("KB4_IEM_MAX_RETRIES", DEFAULT_IEM_MAX_RETRIES))
    return RateLimitConfig(rpm=rpm, max_retries=retries)


# ---------------------------------------------------------------------------
# Date chunking + checkpointing
# ---------------------------------------------------------------------------


def iter_day_chunks(
    start: str, end: str, chunk_days: int = DEFAULT_CHUNK_DAYS
) -> Iterable[tuple[str, str]]:
    """Yield ``(chunk_start, chunk_end)`` ISO-date pairs (both inclusive)."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    cur = start_ts
    while cur <= end_ts:
        chunk_end = min(cur + pd.Timedelta(days=chunk_days - 1), end_ts)
        yield (cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d"))
        cur = chunk_end + pd.Timedelta(days=1)


def checkpoint_dir(output: Path) -> Path:
    return Path(output).parent / "_checkpoints_obs"


def checkpoint_paths(output: Path, station: str, chunk_start: str) -> tuple[Path, Path]:
    """Return ``(parquet_cache_path, done_sentinel_path)`` for a chunk."""
    root = checkpoint_dir(output)
    return (
        root / f"{station}_{chunk_start}.parquet",
        root / f"{station}_{chunk_start}.done",
    )


def checkpoint_exists(output: Path, station: str, chunk_start: str) -> bool:
    _, done = checkpoint_paths(output, station, chunk_start)
    return done.exists()


def load_checkpoint(output: Path, station: str, chunk_start: str) -> pd.DataFrame:
    """Load a cached chunk dataframe from disk. Returns empty frame on miss."""
    parquet_cache, done = checkpoint_paths(output, station, chunk_start)
    if done.exists() and parquet_cache.exists():
        try:
            return pd.read_parquet(parquet_cache)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning(
                "Failed to read checkpoint {} — ignoring: {}", parquet_cache, exc
            )
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def write_checkpoint(
    output: Path, station: str, chunk_start: str, df: pd.DataFrame
) -> None:
    parquet_cache, done = checkpoint_paths(output, station, chunk_start)
    parquet_cache.parent.mkdir(parents=True, exist_ok=True)
    # Normalise schema before persisting.
    if df is None or df.empty:
        safe = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        safe = df[OUTPUT_COLUMNS].copy()
    safe.to_parquet(parquet_cache, index=False)
    done.write_text(pd.Timestamp.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Synoptic (primary) fetch + parse
# ---------------------------------------------------------------------------


def _celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def parse_synoptic_hourly(payload: dict, station: str) -> pd.DataFrame:
    """Parse Synoptic ``timeseries`` JSON into ``[station, valid, tmpf]`` rows.

    Synoptic returns ``air_temp`` in degrees Celsius (we request
    ``units=temp|C``). We convert to °F here so the downstream
    ``asos_to_daily`` collapse is unit-consistent with IEM (which emits
    tmpf natively).
    """
    stations_list = payload.get("STATION") or []
    want = station.upper()
    # Synoptic sometimes strips the leading "K" from ICAO codes.
    want_candidates = {want, want.lstrip("K")}
    block: dict | None = None
    for b in stations_list:
        stid = str(b.get("STID", "")).upper()
        if stid in want_candidates:
            block = b
            break
    if block is None and stations_list:
        block = stations_list[0]
    if not block:
        return pd.DataFrame(columns=["station", "valid", "tmpf"])

    obs = block.get("OBSERVATIONS") or {}
    dates = obs.get("date_time")
    if not dates:
        return pd.DataFrame(columns=["station", "valid", "tmpf"])

    # Try the two canonical suffixes Synoptic uses.
    temps: list | None = None
    for key in ("air_temp_set_1", "air_temp_set_1d"):
        if key in obs:
            temps = obs[key]
            break
    if temps is None:
        return pd.DataFrame(columns=["station", "valid", "tmpf"])

    rows = []
    for ts, temp_c in zip(dates, temps):
        if temp_c is None:
            continue
        try:
            tmpf = _celsius_to_fahrenheit(float(temp_c))
        except (TypeError, ValueError):
            continue
        rows.append({"station": want, "valid": ts, "tmpf": tmpf})
    return pd.DataFrame(rows, columns=["station", "valid", "tmpf"])


def fetch_synoptic_chunk(
    station: str,
    chunk_start: str,
    chunk_end: str,
    apikey: str,
    *,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch one (station, chunk) slice from Synoptic.

    Returns a DataFrame with columns ``[station, valid, tmpf]``. On any
    error (HTTP 4xx other than 429, 5xx, or exception) returns an empty
    DataFrame — the caller then falls through to the IEM path.
    """
    close_session = False
    if session is None:
        session = requests.Session()
        close_session = True

    start_ts = pd.Timestamp(chunk_start, tz="UTC")
    end_ts = pd.Timestamp(chunk_end, tz="UTC") + pd.Timedelta(hours=23, minutes=59)
    params = {
        "stid": station,
        "start": start_ts.strftime("%Y%m%d%H%M"),
        "end": end_ts.strftime("%Y%m%d%H%M"),
        "vars": "air_temp",
        "units": "temp|C",
        "apikey": apikey,
    }
    logger.info(
        "Fetching Synoptic (primary) for {} ({} → {})", station, chunk_start, chunk_end
    )
    try:
        resp = session.get(SYNOPTIC_TIMESERIES_URL, params=params, timeout=TIMEOUT_S)
    except Exception as exc:
        logger.warning(
            "Synoptic request error for {} {}–{}: {} — will try IEM fallback",
            station, chunk_start, chunk_end, exc,
        )
        if close_session:
            session.close()
        return pd.DataFrame(columns=["station", "valid", "tmpf"])

    try:
        if resp.status_code >= 400:
            logger.warning(
                "Synoptic HTTP {} for {} {}–{} — will try IEM fallback",
                resp.status_code, station, chunk_start, chunk_end,
            )
            return pd.DataFrame(columns=["station", "valid", "tmpf"])
        try:
            payload = resp.json()
        except ValueError as exc:
            logger.warning(
                "Synoptic non-JSON response for {} {}–{}: {} — falling back to IEM",
                station, chunk_start, chunk_end, exc,
            )
            return pd.DataFrame(columns=["station", "valid", "tmpf"])
        return parse_synoptic_hourly(payload, station)
    finally:
        if close_session:
            session.close()


# ---------------------------------------------------------------------------
# IEM (fallback) fetch + parse
# ---------------------------------------------------------------------------


def _parse_iem_csv(body: str, station: str) -> pd.DataFrame:
    """Parse IEM CSV response body into ``[station, valid, tmpf]`` rows."""
    lines = [ln for ln in body.splitlines() if not ln.startswith("#")]
    if not lines:
        return pd.DataFrame(columns=["station", "valid", "tmpf"])

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    rows = []
    for row in reader:
        tmpf = row.get("tmpf", "M")
        if tmpf in ("M", "T", ""):
            continue
        try:
            rows.append(
                {
                    "station": row.get("station", station).strip(),
                    "valid": row.get("valid", ""),
                    "tmpf": float(tmpf),
                }
            )
        except ValueError:
            pass
    return pd.DataFrame(rows, columns=["station", "valid", "tmpf"])


def fetch_iem_chunk(
    station: str,
    chunk_start: str,
    chunk_end: str,
    *,
    session: requests.Session | None = None,
    rate_limit: RateLimitConfig | None = None,
    sleep_func: Callable[[float], None] = time.sleep,
    jitter_func: Callable[[], float] = lambda: random.uniform(0.0, IEM_BACKOFF_JITTER_S),
) -> pd.DataFrame:
    """Fetch one chunk from IEM with self-throttling + backoff on 429.

    Self-throttle: at most ``rate_limit.rpm`` requests per minute
    (implemented as a simple pre-sleep of ``60/rpm`` seconds **before**
    each attempt).

    On HTTP 429 we sleep according to ``IEM_BACKOFF_SCHEDULE_S`` +
    jitter, up to ``rate_limit.max_retries`` attempts. After the budget
    is exhausted we log a warning and return an empty frame (the caller
    will still checkpoint so the next run doesn't re-hammer IEM for the
    same chunk — operators can delete the sentinel to retry).
    """
    rate_limit = rate_limit or RateLimitConfig()
    close_session = False
    if session is None:
        session = requests.Session()
        close_session = True

    params = {
        "station": station,
        "data": "tmpf",
        "year1": chunk_start[:4],
        "month1": chunk_start[5:7],
        "day1": chunk_start[8:10],
        "year2": chunk_end[:4],
        "month2": chunk_end[5:7],
        "day2": chunk_end[8:10],
        "tz": "UTC",
        "format": "comma",
        "latlon": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
    }

    try:
        for attempt in range(1, rate_limit.max_retries + 1):
            # Self-throttle BEFORE every attempt (including the first) so
            # that a tight for-loop of fetch_iem_chunk calls naturally
            # caps at ``rpm`` requests per minute.
            sleep_func(rate_limit.min_interval_s)

            logger.info(
                "Fetching IEM ASOS (fallback) for {} ({} → {}) attempt {}/{}",
                station, chunk_start, chunk_end, attempt, rate_limit.max_retries,
            )
            try:
                resp = session.get(IEM_ASOS_URL, params=params, timeout=TIMEOUT_S)
            except Exception as exc:
                logger.warning(
                    "IEM request error for {} {}–{} attempt {}: {}",
                    station, chunk_start, chunk_end, attempt, exc,
                )
                # Treat connection errors like a 429: back off and retry.
                delay = IEM_BACKOFF_SCHEDULE_S[
                    min(attempt - 1, len(IEM_BACKOFF_SCHEDULE_S) - 1)
                ] + jitter_func()
                sleep_func(delay)
                continue

            if resp.status_code == 429:
                delay = IEM_BACKOFF_SCHEDULE_S[
                    min(attempt - 1, len(IEM_BACKOFF_SCHEDULE_S) - 1)
                ] + jitter_func()
                logger.warning(
                    "IEM 429 for {} {}–{} attempt {}/{} — sleeping {:.1f}s",
                    station, chunk_start, chunk_end, attempt,
                    rate_limit.max_retries, delay,
                )
                sleep_func(delay)
                continue

            if resp.status_code >= 400:
                logger.warning(
                    "IEM HTTP {} for {} {}–{} — skipping chunk",
                    resp.status_code, station, chunk_start, chunk_end,
                )
                return pd.DataFrame(columns=["station", "valid", "tmpf"])

            return _parse_iem_csv(resp.text, station)

        logger.warning(
            "IEM retries exhausted for {} {}–{} — skipping chunk (rows=0)",
            station, chunk_start, chunk_end,
        )
        return pd.DataFrame(columns=["station", "valid", "tmpf"])
    finally:
        if close_session:
            session.close()


# ---------------------------------------------------------------------------
# Daily aggregation (unchanged public contract)
# ---------------------------------------------------------------------------


def asos_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Convert hourly ASOS data to daily max/min temperatures.

    Args:
        df: Hourly DataFrame with columns [station, valid, tmpf].

    Returns:
        DataFrame with columns [station, date, target, obs].
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = df.copy()
    df["valid"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    df = df.dropna(subset=["valid"])
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df["date"] = df["valid"].dt.date.astype(str)

    daily_max = (
        df.groupby(["station", "date"])["tmpf"]
        .max()
        .reset_index()
        .rename(columns={"tmpf": "obs"})
    )
    daily_max["target"] = "max"

    daily_min = (
        df.groupby(["station", "date"])["tmpf"]
        .min()
        .reset_index()
        .rename(columns={"tmpf": "obs"})
    )
    daily_min["target"] = "min"

    result = pd.concat([daily_max, daily_min], ignore_index=True)
    return result[OUTPUT_COLUMNS]


# ---------------------------------------------------------------------------
# NOAA Integrated Surface Database (ISD) provider — opt-in via --provider isd
# ---------------------------------------------------------------------------
#
# Why a separate provider class
# -----------------------------
# Synoptic's enterprise tier caps history at ~1 year and IEM throttles hard.
# NOAA's ISD (https://registry.opendata.aws/noaa-isd/) exposes the full
# hourly METAR archive back to the 1940s through an unsigned S3 bucket
# (``s3://noaa-global-hourly-pds``), with a free HTTPS mirror at
# ``https://www.ncei.noaa.gov/data/global-hourly/access/``. This gives us
# multi-year backfills without any key or rate-limit gymnastics.
#
# The file format is the ``isd-lite`` *modernised CSV* layout (a.k.a.
# ``global-hourly``): one file per (station-year), 91 columns, UTF-8,
# uncompressed. We only need a handful of fields for daily max/min temp.
#
# NOTE: this implementation deliberately ignores a 6-point set of errata in
# the upstream NOAA-ISD report (files are ``.csv`` not ``.gz``; filename is
# ``{USAF}{WBAN}.csv`` with no dash; UTF-8 not latin-1; 91-col CSV not
# 277-col fixed-width; no ``isdparser`` package; station mapping values in
# the report sample table are unverified). See ``data/isd_station_mapping.csv``
# for the validated 15-station mapping.

ISD_S3_BUCKET = "noaa-global-hourly-pds"
ISD_HTTPS_BASE = "https://www.ncei.noaa.gov/data/global-hourly/access"
# ISD uses "+9999"/"-9999"/"9999" etc. as missing-value sentinels across
# numeric subfields. Normalise via strip + int compare against this set.
ISD_MISSING_SENTINELS = {9999, -9999, 999, -999, 99999, -99999}


def _parse_isd_numeric_field(
    raw: str,
    scale: float = 10.0,
    index: int = 0,
) -> float | None:
    """Extract one scaled numeric subfield from an ISD comma-group.

    ISD encodes each observation as a comma-separated group where the first
    subfield is usually the value (signed, zero-padded) and subsequent
    subfields are quality / type flags. Missing values are encoded as
    ``9999`` / ``+9999`` / ``-9999`` (or ``99999`` for pressure, etc.).

    Returns ``None`` on any parse failure or sentinel value; otherwise
    returns ``int(value) / scale``.
    """
    if raw is None:
        return None
    parts = str(raw).split(",")
    if index >= len(parts):
        return None
    token = parts[index].strip()
    if not token:
        return None
    try:
        ivalue = int(token)
    except ValueError:
        return None
    if ivalue in ISD_MISSING_SENTINELS:
        return None
    return ivalue / scale


def _parse_isd_tmp_field(raw: str) -> tuple[float | None, str | None]:
    """Parse an ISD ``TMP``/``DEW`` field → ``(celsius_or_None, qc_flag)``.

    Examples:
    ``"+0061,5"`` → ``(6.1, "5")``
    ``"-0037,1"`` → ``(-3.7, "1")``
    ``"+9999,9"`` → ``(None, "9")``
    """
    if raw is None:
        return (None, None)
    parts = str(raw).split(",")
    if len(parts) < 2:
        return (None, None)
    value_str, qc = parts[0].strip(), parts[1].strip()
    try:
        ivalue = int(value_str)
    except ValueError:
        return (None, qc or None)
    if ivalue in ISD_MISSING_SENTINELS:
        return (None, qc or None)
    return (ivalue / 10.0, qc or None)


class ISDProvider:
    """NOAA Integrated Surface Database provider (unsigned S3, HTTPS fallback).

    Parameters
    ----------
    station_mapping_path
        Path to ``isd_station_mapping.csv`` (columns ``icao,usaf,wban,...``).
    s3_client
        Optional pre-built boto3 S3 client (tests inject a mock). If
        ``None`` we build an unsigned client against the public bucket.
    http_session
        Optional ``requests.Session`` for the HTTPS fallback path.
    """

    def __init__(
        self,
        station_mapping_path: Path,
        *,
        s3_client=None,
        http_session: requests.Session | None = None,
    ) -> None:
        self.station_mapping_path = Path(station_mapping_path)
        mapping_df = pd.read_csv(
            self.station_mapping_path,
            dtype={"icao": str, "usaf": str, "wban": str},
        )
        # Normalise: uppercase ICAO, preserve left-zero-padded usaf/wban.
        self._mapping: dict[str, tuple[str, str]] = {}
        for _, row in mapping_df.iterrows():
            icao = str(row["icao"]).strip().upper()
            usaf = str(row["usaf"]).strip()
            wban = str(row["wban"]).strip()
            # WBAN is canonically 5 digits, USAF is 6; pad defensively.
            usaf = usaf.zfill(6)
            wban = wban.zfill(5)
            self._mapping[icao] = (usaf, wban)

        if s3_client is None:
            s3_client = boto3.client(
                "s3",
                config=botocore.config.Config(signature_version=botocore.UNSIGNED),
            )
        self._s3 = s3_client
        self._http = http_session  # lazily created on first fallback if None

    @property
    def mapping(self) -> dict[str, tuple[str, str]]:
        return dict(self._mapping)

    # ---- Download ---------------------------------------------------------

    def _download_year(self, usaf: str, wban: str, year: int) -> bytes:
        """Fetch one ``{year}/{usaf}{wban}.csv`` file.

        Primary path: unsigned S3 ``GetObject``. On any S3-side error
        (``ClientError``, ``EndpointConnectionError``, ...) we fall back to
        the NCEI HTTPS mirror. Returns the raw CSV bytes.
        """
        key = f"{year}/{usaf}{wban}.csv"
        try:
            resp = self._s3.get_object(Bucket=ISD_S3_BUCKET, Key=key)
            return resp["Body"].read()
        except (
            botocore.exceptions.ClientError,
            botocore.exceptions.EndpointConnectionError,
            botocore.exceptions.BotoCoreError,
            Exception,  # last-ditch: anything else (e.g. DNS) also falls through
        ) as exc:
            logger.warning(
                "ISD S3 fetch failed for {}/{} ({}); falling back to HTTPS",
                year, f"{usaf}{wban}", exc,
            )
            url = f"{ISD_HTTPS_BASE}/{year}/{usaf}{wban}.csv"
            session = self._http or requests.Session()
            try:
                resp = session.get(url, timeout=TIMEOUT_S)
                resp.raise_for_status()
                return resp.content
            finally:
                if self._http is None:
                    session.close()

    # ---- Parse ------------------------------------------------------------

    def _parse_year(self, csv_bytes: bytes) -> pd.DataFrame:
        """Parse one ISD year CSV into a tidy hourly DataFrame.

        Columns returned: ``station`` (USAF-WBAN concat), ``timestamp`` (UTC),
        ``tmp_c``, ``tmp_qc``, ``dew_c``, ``dew_qc``, ``wind_dir_deg``,
        ``wind_mps``, ``slp_hpa``, ``vis_m``. Only ``REPORT_TYPE == FM-15``
        (METAR routine) rows are kept.
        """
        if not csv_bytes:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        df = pd.read_csv(
            io.BytesIO(csv_bytes),
            dtype=str,
            keep_default_na=False,
        )
        if "REPORT_TYPE" not in df.columns:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        df = df[df["REPORT_TYPE"].str.strip() == "FM-15"].copy()
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )

        df["timestamp"] = pd.to_datetime(df["DATE"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"])

        tmp_parsed = df.get("TMP", pd.Series([""] * len(df))).apply(_parse_isd_tmp_field)
        df["tmp_c"] = tmp_parsed.apply(lambda t: t[0])
        df["tmp_qc"] = tmp_parsed.apply(lambda t: t[1])

        dew_parsed = df.get("DEW", pd.Series([""] * len(df))).apply(_parse_isd_tmp_field)
        df["dew_c"] = dew_parsed.apply(lambda t: t[0])
        df["dew_qc"] = dew_parsed.apply(lambda t: t[1])

        # WND = "dir,dir_qc,type,speed,speed_qc"
        wnd_col = df.get("WND", pd.Series([""] * len(df)))
        df["wind_dir_deg"] = wnd_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=1.0, index=0)
        )
        df["wind_mps"] = wnd_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=10.0, index=3)
        )

        # SLP = "pressure_tenths_hpa,qc" (scale 10 → hPa)
        slp_col = df.get("SLP", pd.Series([""] * len(df)))
        df["slp_hpa"] = slp_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=10.0, index=0)
        )

        # VIS = "distance_m,qc,variability,variability_qc" (scale 1 → metres)
        vis_col = df.get("VIS", pd.Series([""] * len(df)))
        df["vis_m"] = vis_col.apply(
            lambda s: _parse_isd_numeric_field(s, scale=1.0, index=0)
        )

        # Station column: re-use STATION (USAF-WBAN concatenation) if present.
        if "STATION" in df.columns:
            df["station"] = df["STATION"].str.strip()
        else:
            df["station"] = ""

        return df[
            [
                "station", "timestamp", "tmp_c", "tmp_qc",
                "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                "slp_hpa", "vis_m",
            ]
        ].reset_index(drop=True)

    # ---- Fetch ------------------------------------------------------------

    def fetch_station(
        self, icao: str, start_date: date, end_date: date
    ) -> pd.DataFrame:
        """Fetch all FM-15 rows for one station across ``[start_date, end_date]``.

        Returns a tidy hourly DataFrame with a ``station`` column set to the
        upper-case ICAO (not the USAF-WBAN concat).
        """
        icao = icao.strip().upper()
        if icao not in self._mapping:
            logger.warning("ISD: unknown ICAO {} — no mapping entry", icao)
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        usaf, wban = self._mapping[icao]

        years = list(range(start_date.year, end_date.year + 1))
        frames: list[pd.DataFrame] = []
        for year in years:
            logger.info("ISD: fetching {} {} (usaf={} wban={})", icao, year, usaf, wban)
            try:
                raw = self._download_year(usaf, wban, year)
            except Exception as exc:
                logger.warning(
                    "ISD: download failed for {} {}: {} — skipping year",
                    icao, year, exc,
                )
                continue
            frame = self._parse_year(raw)
            if frame.empty:
                continue
            frames.append(frame)

        if not frames:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )

        out = pd.concat(frames, ignore_index=True)
        # Filter to the requested date window (UTC calendar date).
        start_ts = pd.Timestamp(start_date).tz_localize("UTC")
        end_ts = pd.Timestamp(end_date).tz_localize("UTC") + pd.Timedelta(
            hours=23, minutes=59, seconds=59
        )
        out = out[(out["timestamp"] >= start_ts) & (out["timestamp"] <= end_ts)]
        # Overwrite station column with ICAO; dedupe by timestamp.
        out["station"] = icao
        out = out.drop_duplicates(subset=["station", "timestamp"], keep="first")
        out = out.sort_values("timestamp").reset_index(drop=True)
        return out

    def fetch_all(
        self,
        icaos: list[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        """Concatenate ``fetch_station`` across all ``icaos`` (serial)."""
        frames: list[pd.DataFrame] = []
        for icao in icaos:
            frames.append(self.fetch_station(icao, start_date, end_date))
        if not frames:
            return pd.DataFrame(
                columns=[
                    "station", "timestamp", "tmp_c", "tmp_qc",
                    "dew_c", "dew_qc", "wind_dir_deg", "wind_mps",
                    "slp_hpa", "vis_m",
                ]
            )
        return pd.concat(frames, ignore_index=True)

    # ---- Daily aggregation -----------------------------------------------

    def to_daily(self, hourly_df: pd.DataFrame) -> pd.DataFrame:
        """Collapse hourly ISD to daily max/min °F rows matching ``OUTPUT_COLUMNS``.

        v0 groups on the **UTC** calendar date. A future ``--tz`` flag can
        swap in local-time day boundaries; we deliberately keep this simple
        because all downstream backtest consumers already treat the schema
        as UTC-dated.
        """
        if hourly_df is None or hourly_df.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        df = hourly_df.copy()
        df = df.dropna(subset=["tmp_c"])
        if df.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        df["tmpf"] = df["tmp_c"].astype(float).apply(_celsius_to_fahrenheit)
        # Ensure timestamp is UTC-aware before extracting the date part.
        ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.assign(timestamp=ts).dropna(subset=["timestamp"])
        df["date"] = df["timestamp"].dt.date.astype(str)

        daily_max = (
            df.groupby(["station", "date"])["tmpf"]
            .max()
            .reset_index()
            .rename(columns={"tmpf": "obs"})
        )
        daily_max["target"] = "max"

        daily_min = (
            df.groupby(["station", "date"])["tmpf"]
            .min()
            .reset_index()
            .rename(columns={"tmpf": "obs"})
        )
        daily_min["target"] = "min"

        result = pd.concat([daily_max, daily_min], ignore_index=True)
        return result[OUTPUT_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Back-compat shim (old name) — still hits IEM directly but with throttling.
# ---------------------------------------------------------------------------


def fetch_station(
    station: str,
    start: str,
    end: str,
    session: requests.Session,
) -> pd.DataFrame:
    """Legacy helper: single IEM fetch for a (station, range) slice.

    Retained for back-compat with any external caller that imported this
    symbol from the pre-#31 version. Internally defers to the throttled
    ``fetch_iem_chunk``.
    """
    return fetch_iem_chunk(station, start, end, session=session)


# ---------------------------------------------------------------------------
# Per-chunk orchestration (Synoptic primary → IEM fallback)
# ---------------------------------------------------------------------------


def fetch_chunk_with_fallback(
    station: str,
    chunk_start: str,
    chunk_end: str,
    *,
    synoptic_apikey: str | None,
    synoptic_session: requests.Session | None = None,
    iem_session: requests.Session | None = None,
    rate_limit: RateLimitConfig | None = None,
    sleep_func: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Fetch one chunk daily-aggregated DataFrame, Synoptic-primary.

    Returns a frame with the ``OUTPUT_COLUMNS`` schema.
    """
    hourly = pd.DataFrame(columns=["station", "valid", "tmpf"])
    if synoptic_apikey:
        hourly = fetch_synoptic_chunk(
            station, chunk_start, chunk_end, synoptic_apikey, session=synoptic_session
        )

    if hourly is None or hourly.empty:
        if synoptic_apikey:
            logger.info(
                "Synoptic returned no rows for {} {}–{} — falling back to IEM",
                station, chunk_start, chunk_end,
            )
        hourly = fetch_iem_chunk(
            station,
            chunk_start,
            chunk_end,
            session=iem_session,
            rate_limit=rate_limit,
            sleep_func=sleep_func,
        )

    return asos_to_daily(hourly)


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def backfill_observations(
    stations: list[str],
    start: str,
    end: str,
    output: Path,
    offline: bool = False,
    fixture: Path | None = None,
    *,
    synoptic_apikey: str | None = None,
    rate_limit: RateLimitConfig | None = None,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    synoptic_session: requests.Session | None = None,
    iem_session: requests.Session | None = None,
    sleep_func: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Fetch and cache ASOS observations for multiple stations.

    Args:
        stations: List of ICAO identifiers.
        start: ISO date string.
        end: ISO date string.
        output: Output Parquet path.
        offline: If True, read from fixture instead of network.
        fixture: Path to fixture Parquet (required when offline=True).
        synoptic_apikey: Synoptic enterprise apikey. If None, falls back
            to the ``SYNOPTIC_TOKEN`` env var. If still missing, the
            script runs in IEM-only mode.
        rate_limit: IEM rate-limit config. If None, read from env.
        chunk_days: Days per (station, chunk) slice (default 7).
        synoptic_session: Optional injected ``requests.Session`` for
            Synoptic (tests use a mock).
        iem_session: Optional injected ``requests.Session`` for IEM.
        sleep_func: Injectable sleep for tests (default ``time.sleep``).

    Returns:
        Daily obs DataFrame with columns [station, date, target, obs].
    """
    output = Path(output)

    if offline:
        if fixture is None or not Path(fixture).exists():
            logger.error("--offline requires a valid --fixture path.")
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        logger.info("Offline mode: reading fixture {}", fixture)
        df = pd.read_parquet(fixture)
        if "station" in df.columns and "date" in df.columns:
            mask = (
                df["station"].isin(stations)
                & (df["date"] >= start)
                & (df["date"] <= end)
            )
            df = df[mask].reset_index(drop=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output, index=False)
        return df

    # --- Live network mode ------------------------------------------------
    if synoptic_apikey is None:
        synoptic_apikey = os.environ.get("SYNOPTIC_TOKEN") or None
    if not synoptic_apikey:
        logger.warning(
            "SYNOPTIC_TOKEN not set — running in IEM-only mode (throttled)."
        )
    rate_limit = rate_limit or load_rate_limit_config_from_env()

    own_synoptic = False
    own_iem = False
    if synoptic_session is None and synoptic_apikey:
        synoptic_session = requests.Session()
        own_synoptic = True
    if iem_session is None:
        iem_session = requests.Session()
        own_iem = True

    try:
        frames: list[pd.DataFrame] = []
        for station in stations:
            for chunk_start, chunk_end in iter_day_chunks(start, end, chunk_days):
                if checkpoint_exists(output, station, chunk_start):
                    logger.info(
                        "Checkpoint present — resuming from cache for {} {}–{}",
                        station, chunk_start, chunk_end,
                    )
                    frames.append(load_checkpoint(output, station, chunk_start))
                    continue

                try:
                    daily = fetch_chunk_with_fallback(
                        station,
                        chunk_start,
                        chunk_end,
                        synoptic_apikey=synoptic_apikey,
                        synoptic_session=synoptic_session,
                        iem_session=iem_session,
                        rate_limit=rate_limit,
                        sleep_func=sleep_func,
                    )
                except Exception as exc:
                    logger.warning(
                        "Unhandled error fetching {} {}–{}: {} — skipping",
                        station, chunk_start, chunk_end, exc,
                    )
                    daily = pd.DataFrame(columns=OUTPUT_COLUMNS)

                write_checkpoint(output, station, chunk_start, daily)
                frames.append(daily)
    finally:
        if own_synoptic and synoptic_session is not None:
            synoptic_session.close()
        if own_iem and iem_session is not None:
            iem_session.close()

    if not frames:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        result = pd.concat(frames, ignore_index=True)
        if not result.empty:
            # Deduplicate in case checkpoints overlap with fresh pulls.
            result = result.drop_duplicates(
                subset=["station", "date", "target"], keep="last"
            ).reset_index(drop=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    # Ensure schema is preserved even when empty.
    for col in OUTPUT_COLUMNS:
        if col not in result.columns:
            result[col] = pd.Series(dtype="object")
    result = result[OUTPUT_COLUMNS]
    result.to_parquet(output, index=False)
    logger.info("Saved {} daily obs rows to {}", len(result), output)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


DEFAULT_ISD_STATION_MAPPING = Path("data/isd_station_mapping.csv")


def _run_isd_provider(
    stations: list[str],
    start: str,
    end: str,
    output: Path,
    mapping_path: Path,
) -> pd.DataFrame:
    """Driver for the ``--provider isd`` path.

    Mirrors the output contract of :func:`backfill_observations`: writes a
    Parquet file at ``output`` with columns ``OUTPUT_COLUMNS`` and returns
    the in-memory DataFrame. Checkpointing is not wired for ISD v0 — the
    public bucket is fast enough to re-fetch a full year in a few seconds.
    """
    start_d = pd.Timestamp(start).date()
    end_d = pd.Timestamp(end).date()
    logger.info(
        "ISD provider: stations={} start={} end={} mapping={}",
        stations, start_d, end_d, mapping_path,
    )
    provider = ISDProvider(mapping_path)
    hourly = provider.fetch_all(stations, start_d, end_d)
    daily = provider.to_daily(hourly)
    output.parent.mkdir(parents=True, exist_ok=True)
    for col in OUTPUT_COLUMNS:
        if col not in daily.columns:
            daily[col] = pd.Series(dtype="object")
    daily = daily[OUTPUT_COLUMNS]
    daily.to_parquet(output, index=False)
    logger.info("Saved {} daily obs rows to {} (provider=isd)", len(daily), output)
    return daily


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill ASOS observations (Synoptic primary, IEM fallback; opt-in NOAA ISD).")
    parser.add_argument("--stations", default="KNYC,KMDW,KMIA,KLAX,KDEN")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--output", default="data/backtest/obs.parquet")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fixture", default=None)
    parser.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    parser.add_argument(
        "--synoptic-apikey",
        default=None,
        help="Synoptic apikey (defaults to SYNOPTIC_TOKEN env var)",
    )
    parser.add_argument(
        "--provider",
        choices=["synoptic-iem", "isd"],
        default="synoptic-iem",
        help=(
            "Observation data source. 'synoptic-iem' (default) uses Synoptic "
            "Data + IEM fallback. 'isd' uses NOAA Integrated Surface Database "
            "via unsigned S3 (s3://noaa-global-hourly-pds) with an HTTPS "
            "mirror fallback."
        ),
    )
    parser.add_argument(
        "--isd-station-mapping",
        default=str(DEFAULT_ISD_STATION_MAPPING),
        help="Path to ISD station mapping CSV (icao,usaf,wban,...). Only used when --provider isd.",
    )
    args = parser.parse_args()

    stations = [s.strip().upper() for s in args.stations.split(",")]
    fixture = Path(args.fixture) if args.fixture else None

    if args.provider == "isd":
        _run_isd_provider(
            stations=stations,
            start=args.start,
            end=args.end,
            output=Path(args.output),
            mapping_path=Path(args.isd_station_mapping),
        )
        return

    backfill_observations(
        stations=stations,
        start=args.start,
        end=args.end,
        output=Path(args.output),
        offline=args.offline,
        fixture=fixture,
        synoptic_apikey=args.synoptic_apikey,
        chunk_days=args.chunk_days,
    )


if __name__ == "__main__":
    main()
