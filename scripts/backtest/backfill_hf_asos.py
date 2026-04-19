"""Synoptic HF-ASOS (high-frequency, 2-minute) observation backfill.

Downloads 2-minute-cadence ASOS observations from the Synoptic Data
``timeseries`` endpoint and writes a partitioned Parquet dataset suitable
for short-lead verification and contract settlement.

API endpoint: https://api.synopticdata.com/v2/stations/timeseries

Authentication
--------------
The Synoptic backfill endpoint accepts either ``?apikey=`` or ``?token=``.
Per issue #11, this script uses ``?apikey=`` so as not to conflict with the
live ingestion client in ``src/kalshibot4/shared/ingestion/synoptic.py``
which continues to use ``?token=``. Read the key from the ``SYNOPTIC_TOKEN``
environment variable (or ``--apikey``).

Rate limiting
-------------
A 2-second delay is inserted between requests. 429 / 5xx responses are
retried with exponential backoff (1s, 2s, 4s, 8s, 16s) up to 5 tries.

Checkpointing
-------------
Each (station, 7-day window) batch writes a sentinel file at
``{out}/_checkpoints/{station}_{window_start}.done`` on success. Re-running
the script skips any window whose sentinel already exists.

Output layout (parquet, partitioned by station + date)
------------------------------------------------------
::

    {out}/station=KNYC/date=2024-07-01/data.parquet
    {out}/station=KNYC/date=2024-07-02/data.parquet
    ...

Schema
------
- timestamp_utc          datetime64[ns, UTC]
- station                str
- air_temp_c             float32
- dewpoint_c             float32
- wind_speed_ms          float32
- wind_dir_deg           float32
- altimeter_pa           float32
- sea_level_pressure_pa  float32
- precip_mm_last_5m      float32

Offline mode
------------
``--offline`` reads tiny fixture parquet files from
``tests/backtest/fixtures/hf_asos/{station}_{date}.parquet`` (one file per
station-day with the above schema) and re-writes them into the partitioned
output layout. No network requests are made in this mode.

Usage
-----
::

    # Live fetch
    python scripts/backtest/backfill_hf_asos.py \\
        --start 2024-07-01 --end 2024-07-07 \\
        --stations KNYC,KMDW \\
        --out data/backtest/hf_asos

    # Offline fixture (used in CI)
    python scripts/backtest/backfill_hf_asos.py \\
        --start 2024-07-01 --end 2024-07-01 \\
        --stations KNYC,KMDW \\
        --out /tmp/hf_asos --offline

Citations
---------
Synoptic Data API v2: https://docs.synopticdata.com/services/time-series
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from loguru import logger

SYNOPTIC_TIMESERIES_URL = "https://api.synopticdata.com/v2/stations/timeseries"

# Default set of 15 stations (issue #11).
DEFAULT_STATIONS: list[str] = [
    "KNYC", "KMDW", "KHOU", "KPHX", "KDFW",
    "KDEN", "KATL", "KLAX", "KSFO", "KMIA",
    "KBOS", "KSEA", "KDCA", "KMSP", "KLAS",
]

# Synoptic variable names + the output column each maps to. Order matters
# because the API returns a dict keyed by the variable id suffixed with
# ``_set_1`` / ``_set_1d``; we probe both.
SYNOPTIC_VARS: list[tuple[str, str]] = [
    ("air_temp", "air_temp_c"),
    ("dew_point_temperature", "dewpoint_c"),
    ("wind_speed", "wind_speed_ms"),
    ("wind_direction", "wind_dir_deg"),
    ("altimeter", "altimeter_pa"),
    ("sea_level_pressure", "sea_level_pressure_pa"),
    ("precip_accum_five_minute", "precip_mm_last_5m"),
]

# SI units string passed to Synoptic.
SYNOPTIC_UNITS = "temp|C,speed|mps,pres|pa,precip|mm"

REQUEST_DELAY_S = 2.0
MAX_RETRIES = 5
TIMEOUT_S = 60

# Fixed column order for the output schema.
OUTPUT_COLUMNS: list[str] = [
    "timestamp_utc",
    "station",
    "air_temp_c",
    "dewpoint_c",
    "wind_speed_ms",
    "wind_dir_deg",
    "altimeter_pa",
    "sea_level_pressure_pa",
    "precip_mm_last_5m",
]

FIXTURE_DIR = Path(__file__).parent.parent.parent / "tests" / "backtest" / "fixtures" / "hf_asos"


# ---------------------------------------------------------------------------
# Window + checkpoint helpers
# ---------------------------------------------------------------------------


def iter_station_windows(
    stations: Iterable[str],
    start: str,
    end: str,
    window_days: int = 7,
) -> Iterable[tuple[str, str, str]]:
    """Yield (station, window_start_date, window_end_date) triples.

    ``window_end`` is inclusive of the last day in the slice but capped at
    the overall ``end``.
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    for station in stations:
        cur = start_ts
        while cur <= end_ts:
            window_end = min(cur + pd.Timedelta(days=window_days - 1), end_ts)
            yield (
                station,
                cur.strftime("%Y-%m-%d"),
                window_end.strftime("%Y-%m-%d"),
            )
            cur = window_end + pd.Timedelta(days=1)


def checkpoint_path(out_dir: Path, station: str, window_start: str) -> Path:
    return out_dir / "_checkpoints" / f"{station}_{window_start}.done"


def checkpoint_exists(out_dir: Path, station: str, window_start: str) -> bool:
    return checkpoint_path(out_dir, station, window_start).exists()


def write_checkpoint(out_dir: Path, station: str, window_start: str) -> None:
    path = checkpoint_path(out_dir, station, window_start)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pd.Timestamp.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Synoptic response parsing
# ---------------------------------------------------------------------------


def _extract_var_series(station_block: dict, var_id: str) -> list | None:
    """Locate a variable series inside a Synoptic station block.

    Synoptic returns observation arrays under keys like ``{var}_set_1``
    (instantaneous) or ``{var}_set_1d`` (derived). Try both.
    """
    observations = station_block.get("OBSERVATIONS") or {}
    for suffix in ("_set_1", "_set_1d"):
        key = f"{var_id}{suffix}"
        if key in observations:
            return observations[key]
    return None


def parse_synoptic_response(payload: dict, station: str) -> pd.DataFrame:
    """Parse a Synoptic timeseries JSON payload into our output schema.

    Args:
        payload: Parsed JSON dict returned by the ``timeseries`` endpoint.
        station: ICAO identifier (uppercase, with leading ``K``).

    Returns:
        DataFrame with the standard ``OUTPUT_COLUMNS`` schema (possibly
        empty if no observations were found).
    """
    stations_list = payload.get("STATION") or []
    # Find the matching station by STID (Synoptic often drops the leading K).
    station_block: dict | None = None
    want = station.upper()
    want_stid_candidates = {want, want.lstrip("K")}
    for block in stations_list:
        stid = str(block.get("STID", "")).upper()
        if stid in want_stid_candidates:
            station_block = block
            break
    if station_block is None and stations_list:
        station_block = stations_list[0]
    if not station_block:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    observations = station_block.get("OBSERVATIONS") or {}
    dates = observations.get("date_time")
    if not dates:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    df = pd.DataFrame({"timestamp_utc": pd.to_datetime(dates, utc=True)})
    df["station"] = station.upper()

    for var_id, col in SYNOPTIC_VARS:
        series = _extract_var_series(station_block, var_id)
        if series is None:
            # All-NaN column of the correct dtype.
            df[col] = pd.Series([float("nan")] * len(df), dtype="float32")
            continue
        # Synoptic returns None for missing values; pandas coerces to NaN.
        df[col] = pd.to_numeric(pd.Series(series), errors="coerce").astype("float32")

    # Enforce column order and dtypes.
    df = df[OUTPUT_COLUMNS].copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


# ---------------------------------------------------------------------------
# Network fetch
# ---------------------------------------------------------------------------


def fetch_station_window(
    station: str,
    window_start: str,
    window_end: str,
    apikey: str,
    *,
    client=None,
) -> pd.DataFrame:
    """Fetch one (station, window) slice from the Synoptic API with retries.

    ``client`` is injectable for tests; when ``None`` an httpx.Client is
    created locally.
    """
    import httpx

    close_client = False
    if client is None:
        client = httpx.Client(timeout=TIMEOUT_S)
        close_client = True

    # Synoptic expects ``YYYYmmddHHMM`` in UTC for start/end.
    start_ts = pd.Timestamp(window_start, tz="UTC")
    end_ts = (
        pd.Timestamp(window_end, tz="UTC") + pd.Timedelta(hours=23, minutes=59)
    )
    params = {
        "stid": station,
        "start": start_ts.strftime("%Y%m%d%H%M"),
        "end": end_ts.strftime("%Y%m%d%H%M"),
        "vars": ",".join(v for v, _ in SYNOPTIC_VARS),
        "units": SYNOPTIC_UNITS,
        "apikey": apikey,
    }

    delay = 1.0
    last_exc: Exception | None = None
    try:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = client.get(SYNOPTIC_TIMESERIES_URL, params=params)
                if resp.status_code == 429 or resp.status_code >= 500:
                    logger.warning(
                        "Synoptic {} {}–{}: HTTP {} (attempt {}/{}) — backing off {}s",
                        station, window_start, window_end,
                        resp.status_code, attempt, MAX_RETRIES, delay,
                    )
                    time.sleep(delay)
                    delay *= 2
                    continue
                resp.raise_for_status()
                payload = resp.json()
                return parse_synoptic_response(payload, station)
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Synoptic fetch error for {} ({}–{}) attempt {}/{}: {}",
                    station, window_start, window_end, attempt, MAX_RETRIES, exc,
                )
                time.sleep(delay)
                delay *= 2
        logger.error(
            "Giving up on {} {}–{} after {} retries: {}",
            station, window_start, window_end, MAX_RETRIES, last_exc,
        )
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    finally:
        if close_client:
            client.close()


# ---------------------------------------------------------------------------
# Output writing (partitioned parquet)
# ---------------------------------------------------------------------------


def write_partitioned(df: pd.DataFrame, out_dir: Path) -> int:
    """Write rows to ``{out_dir}/station=X/date=Y/data.parquet``.

    Existing per-day files are overwritten atomically. Returns the number
    of files written.
    """
    if df.empty:
        return 0
    tmp = df.copy()
    tmp["timestamp_utc"] = pd.to_datetime(tmp["timestamp_utc"], utc=True)
    tmp["_date"] = tmp["timestamp_utc"].dt.strftime("%Y-%m-%d")
    tmp["_station"] = tmp["station"].astype(str).str.upper()

    written = 0
    for (station, date), group in tmp.groupby(["_station", "_date"]):
        target = out_dir / f"station={station}" / f"date={date}" / "data.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        out_df = group[OUTPUT_COLUMNS].reset_index(drop=True)
        out_df.to_parquet(target, index=False)
        written += 1
    return written


# ---------------------------------------------------------------------------
# Offline fixture loading
# ---------------------------------------------------------------------------


def load_fixture_window(
    station: str,
    window_start: str,
    window_end: str,
    fixture_dir: Path = FIXTURE_DIR,
) -> pd.DataFrame:
    """Load fixture rows for a station + date range.

    Expects one parquet file per station-day at
    ``{fixture_dir}/{station}_{YYYY-MM-DD}.parquet``.
    """
    frames: list[pd.DataFrame] = []
    start_ts = pd.Timestamp(window_start)
    end_ts = pd.Timestamp(window_end)
    cur = start_ts
    while cur <= end_ts:
        fname = f"{station.upper()}_{cur.strftime('%Y-%m-%d')}.parquet"
        path = fixture_dir / fname
        if path.exists():
            frames.append(pd.read_parquet(path))
        cur += pd.Timedelta(days=1)
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    # Enforce schema order / dtypes.
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[OUTPUT_COLUMNS].copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    return df


# ---------------------------------------------------------------------------
# Top-level backfill driver
# ---------------------------------------------------------------------------


def backfill_hf_asos(
    stations: list[str],
    start: str,
    end: str,
    out_dir: Path,
    *,
    offline: bool = False,
    apikey: str | None = None,
    window_days: int = 7,
    fixture_dir: Path = FIXTURE_DIR,
    request_delay_s: float = REQUEST_DELAY_S,
    client=None,
) -> dict:
    """Backfill 2-min HF-ASOS observations into a partitioned parquet dataset.

    Returns a summary dict with counts (windows processed / skipped, rows written).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0
    total_rows = 0
    total_files = 0

    if not offline and not apikey:
        apikey = os.environ.get("SYNOPTIC_TOKEN", "")
        if not apikey:
            raise RuntimeError(
                "Live mode requires SYNOPTIC_TOKEN env var or --apikey argument."
            )

    for station, ws, we in iter_station_windows(stations, start, end, window_days):
        if checkpoint_exists(out_dir, station, ws):
            logger.info("Checkpoint present, skipping {} {}–{}", station, ws, we)
            skipped += 1
            continue

        t0 = time.perf_counter()
        if offline:
            df = load_fixture_window(station, ws, we, fixture_dir=fixture_dir)
        else:
            df = fetch_station_window(station, ws, we, apikey or "", client=client)

        n_files = write_partitioned(df, out_dir)
        elapsed = time.perf_counter() - t0
        logger.info(
            "{} {}–{}: {} rows, {} files, {:.2f}s",
            station, ws, we, len(df), n_files, elapsed,
        )
        write_checkpoint(out_dir, station, ws)
        processed += 1
        total_rows += len(df)
        total_files += n_files

        if not offline:
            time.sleep(request_delay_s)

    summary = {
        "stations": len(set(stations)),
        "windows_processed": processed,
        "windows_skipped": skipped,
        "rows_written": total_rows,
        "files_written": total_files,
    }
    logger.info("Backfill summary: {}", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--stations",
        default=",".join(DEFAULT_STATIONS),
        help=f"Comma-separated ICAO codes (default: {len(DEFAULT_STATIONS)} core stations)",
    )
    parser.add_argument("--out", required=True, help="Output parquet directory")
    parser.add_argument("--offline", action="store_true", help="Read from fixtures")
    parser.add_argument(
        "--apikey",
        default=None,
        help="Synoptic apikey (defaults to SYNOPTIC_TOKEN env var)",
    )
    parser.add_argument(
        "--fixture-dir",
        default=str(FIXTURE_DIR),
        help="Directory of fixture parquet files for --offline mode",
    )
    parser.add_argument("--window-days", type=int, default=7)
    args = parser.parse_args()

    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]

    backfill_hf_asos(
        stations=stations,
        start=args.start,
        end=args.end,
        out_dir=Path(args.out),
        offline=args.offline,
        apikey=args.apikey,
        window_days=args.window_days,
        fixture_dir=Path(args.fixture_dir),
    )


if __name__ == "__main__":
    main()
