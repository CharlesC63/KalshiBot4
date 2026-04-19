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
from pathlib import Path
from typing import Callable, Iterable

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill ASOS observations (Synoptic primary, IEM fallback).")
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
    args = parser.parse_args()

    stations = [s.strip().upper() for s in args.stations.split(",")]
    fixture = Path(args.fixture) if args.fixture else None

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
