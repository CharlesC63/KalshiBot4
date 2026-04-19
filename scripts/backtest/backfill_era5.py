"""ERA5 reanalysis backfill (issue #12 Task A, backtest-only).

Downloads ERA5 hourly 2-meter temperature from the Copernicus Climate Data
Store (CDS) for the 15 KB4 core stations and aggregates to daily
high / low / mean over each station's **local civil day**.

This script is additive and **backtest-only**: it does not touch any
live code path. Output is a partitioned local parquet dataset:

::

    {out}/station=<ICAO>/year=<YYYY>/month=<MM>/data.parquet

Schema (one row per station-day):

- ``date`` — local civil date
- ``station`` — ICAO (e.g. ``KNYC``)
- ``tz`` — IANA time zone string
- ``t_high_f`` — float32, daily maximum temperature in °F
- ``t_low_f`` — float32, daily minimum temperature in °F
- ``t_avg_f`` — float32, arithmetic mean of 24 hourly values in °F
- ``n_hours`` — int16, number of hourly samples contributing to the day
  (should be 24; <24 flags partial DST transitions or missing data)
- ``source`` — ``"ERA5"``

CDS authentication
------------------
``cdsapi.Client()`` reads ``~/.cdsapirc`` automatically. The CDS API key is
**never** logged or echoed from this script.

Offline mode
------------
``--offline --fixture <path>`` loads a small netCDF/pickled xarray slice
from ``tests/backtest/fixtures/era5/`` and re-emits the partitioned layout.
No network requests are made.

Usage
-----
::

    # Live (CDS) — one request per station per year
    python scripts/backtest/backfill_era5.py \\
        --stations KNYC,KLAX \\
        --start 2023-01-01 --end 2024-12-31 \\
        --output data/backtest/era5.parquet

    # Offline fixture (CI)
    python scripts/backtest/backfill_era5.py \\
        --offline --fixture tests/backtest/fixtures/era5/tiny.nc \\
        --stations KNYC \\
        --start 2024-01-01 --end 2024-01-01 \\
        --output /tmp/era5_out

Citations
---------
ERA5 hourly data on single levels: Hersbach et al., 2020, ECMWF / Copernicus
Climate Change Service (C3S) Climate Data Store (CDS):
https://doi.org/10.24381/cds.adbb2d47
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from loguru import logger

# ---------------------------------------------------------------------------
# Station metadata (mirrors backfill_ensembles.py for consistency)
# ---------------------------------------------------------------------------

STATION_COORDS: dict[str, tuple[float, float]] = {
    "KNYC": (40.7789, -73.9692),
    "KMDW": (41.7868, -87.7522),
    "KMIA": (25.7959, -80.2870),
    "KLAX": (33.9425, -118.4080),
    "KDEN": (39.8561, -104.6737),
    "KATL": (33.6407, -84.4277),
    "KBOS": (42.3631, -71.0064),
    "KORD": (41.9742, -87.9073),
    "KDFW": (32.8998, -97.0403),
    "KIAH": (29.9902, -95.3368),
    "KLAS": (36.0860, -115.1522),
    "KPHX": (33.4373, -112.0078),
    "KSEA": (47.4502, -122.3088),
    "KSFO": (37.6213, -122.3790),
    "KDCA": (38.8512, -77.0402),
}

# IANA time zones for each station's local civil day.
STATION_TZ: dict[str, str] = {
    "KNYC": "America/New_York",
    "KMDW": "America/Chicago",
    "KMIA": "America/New_York",
    "KLAX": "America/Los_Angeles",
    "KDEN": "America/Denver",
    "KATL": "America/New_York",
    "KBOS": "America/New_York",
    "KORD": "America/Chicago",
    "KDFW": "America/Chicago",
    "KIAH": "America/Chicago",
    "KLAS": "America/Los_Angeles",
    "KPHX": "America/Phoenix",
    "KSEA": "America/Los_Angeles",
    "KSFO": "America/Los_Angeles",
    "KDCA": "America/New_York",
}

DEFAULT_STATIONS: list[str] = list(STATION_COORDS.keys())

ERA5_DATASET = "reanalysis-era5-single-levels"
ERA5_VARIABLE = "2m_temperature"

# CDS behaviour knobs.
SUBMIT_DELAY_S = 5.0
MAX_RETRIES = 5
RETRY_BACKOFFS_S: list[float] = [10.0, 30.0, 60.0, 120.0, 300.0]

OUTPUT_COLUMNS: list[str] = [
    "date",
    "station",
    "tz",
    "t_high_f",
    "t_low_f",
    "t_avg_f",
    "n_hours",
    "source",
]

FIXTURE_DIR = Path(__file__).parent.parent.parent / "tests" / "backtest" / "fixtures" / "era5"


# ---------------------------------------------------------------------------
# Unit conversion + daily aggregation
# ---------------------------------------------------------------------------


def kelvin_to_fahrenheit(k: Any) -> Any:
    """Convert Kelvin to Fahrenheit.

    Accepts floats, pandas Series, or numpy arrays; returns the same type.
    """
    return (k - 273.15) * 9.0 / 5.0 + 32.0


def aggregate_daily_local(
    hourly_utc: pd.DataFrame,
    station: str,
    tz_name: str,
) -> pd.DataFrame:
    """Aggregate hourly ERA5 temperatures to daily high/low/avg in local time.

    Args:
        hourly_utc: DataFrame with columns ``timestamp_utc`` (tz-aware UTC)
            and ``t_k`` (temperature in Kelvin). Must be sorted ascending.
        station: ICAO identifier (written into the output).
        tz_name: IANA time zone string for the station.

    Returns:
        DataFrame with ``OUTPUT_COLUMNS`` schema (one row per local day).
        A day with fewer than 24 hours is kept but flagged via ``n_hours``.
    """
    if hourly_utc.empty:
        return _empty_daily_frame()

    tz = ZoneInfo(tz_name)
    df = hourly_utc.copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    # Convert to local wall-clock time, then drop tz for date arithmetic.
    local_ts = df["timestamp_utc"].dt.tz_convert(tz)
    df["_local_date"] = local_ts.dt.date
    df["t_f"] = pd.Series(kelvin_to_fahrenheit(df["t_k"]), index=df.index).astype(
        "float64"
    )

    grouped = df.groupby("_local_date", sort=True)["t_f"]
    daily = pd.DataFrame(
        {
            "date": list(grouped.groups.keys()),
            "t_high_f": grouped.max().to_numpy(),
            "t_low_f": grouped.min().to_numpy(),
            "t_avg_f": grouped.mean().to_numpy(),
            "n_hours": grouped.size().to_numpy(),
        }
    )
    daily["station"] = station.upper()
    daily["tz"] = tz_name
    daily["source"] = "ERA5"
    daily = daily[OUTPUT_COLUMNS].copy()
    daily["t_high_f"] = daily["t_high_f"].astype("float32")
    daily["t_low_f"] = daily["t_low_f"].astype("float32")
    daily["t_avg_f"] = daily["t_avg_f"].astype("float32")
    daily["n_hours"] = daily["n_hours"].astype("int16")
    # Warn on partial days.
    partial = daily[daily["n_hours"] != 24]
    for _, row in partial.iterrows():
        logger.warning(
            "Partial day for {} {}: {} hours (DST transition or missing data)",
            station,
            row["date"],
            int(row["n_hours"]),
        )
    return daily.reset_index(drop=True)


def _empty_daily_frame() -> pd.DataFrame:
    df = pd.DataFrame({col: [] for col in OUTPUT_COLUMNS})
    df["t_high_f"] = df["t_high_f"].astype("float32")
    df["t_low_f"] = df["t_low_f"].astype("float32")
    df["t_avg_f"] = df["t_avg_f"].astype("float32")
    df["n_hours"] = df["n_hours"].astype("int16")
    df["station"] = df["station"].astype(str)
    df["tz"] = df["tz"].astype(str)
    df["source"] = df["source"].astype(str)
    return df


# ---------------------------------------------------------------------------
# xarray → hourly DataFrame
# ---------------------------------------------------------------------------


def xarray_to_hourly(
    ds: Any,
    lat: float,
    lon: float,
) -> pd.DataFrame:
    """Extract a single-point hourly time series from an ERA5 xarray Dataset.

    Selects the nearest grid cell to ``(lat, lon)`` and returns a DataFrame
    with columns ``timestamp_utc`` (UTC tz-aware) and ``t_k`` (Kelvin).

    Works with both ``latitude``/``longitude`` (standard ERA5) and
    ``lat``/``lon`` coordinate names.
    """
    # Detect the temperature variable.
    var_name = None
    for candidate in ("t2m", "2m_temperature", "temperature_2m", "VAR_2T"):
        if candidate in ds.data_vars:
            var_name = candidate
            break
    if var_name is None:
        # Fall back to the first data variable.
        var_name = next(iter(ds.data_vars))

    # Detect coord names.
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    time_name = "time" if "time" in ds.coords else "valid_time"

    # CDS often returns longitudes in [0, 360) — normalise query lon similarly
    # if needed.
    lon_values = ds[lon_name].values
    if float(lon_values.min()) >= 0 and lon < 0:
        query_lon = lon + 360.0
    else:
        query_lon = lon

    point = ds[var_name].sel(
        **{lat_name: lat, lon_name: query_lon}, method="nearest"
    )
    times = pd.to_datetime(point[time_name].values, utc=True)
    values = point.values
    # Squeeze any singleton dims (e.g. ``expver`` on reanalysis+ERA5T merges).
    if values.ndim > 1:
        # Flatten by selecting the first slice along all non-time dims.
        while values.ndim > 1:
            values = values[0]
    df = pd.DataFrame({"timestamp_utc": times, "t_k": values.astype("float64")})
    df = df.dropna(subset=["t_k"]).sort_values("timestamp_utc").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# CDS request construction
# ---------------------------------------------------------------------------


def build_cds_request(
    year: int,
    lat: float,
    lon: float,
    *,
    half_width_deg: float = 0.25,
) -> dict[str, Any]:
    """Build the CDS API payload for one station-year of ERA5 hourly t2m.

    Returns a dict suitable for ``cdsapi.Client().retrieve()``.
    """
    north = round(lat + half_width_deg, 2)
    south = round(lat - half_width_deg, 2)
    west = round(lon - half_width_deg, 2)
    east = round(lon + half_width_deg, 2)
    # Dec 31 23:00 UTC may fall on Jan 1 local, but CDS won't allow dates
    # beyond the current month; we bound at the requested year.
    days = [f"{d:02d}" for d in range(1, 32)]
    months = [f"{m:02d}" for m in range(1, 13)]
    hours = [f"{h:02d}:00" for h in range(24)]
    return {
        "product_type": "reanalysis",
        "variable": ERA5_VARIABLE,
        "year": str(year),
        "month": months,
        "day": days,
        "time": hours,
        "area": [north, west, south, east],  # N, W, S, E
        "format": "netcdf",
    }


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def checkpoint_path(out_dir: Path, station: str, ym: str) -> Path:
    return out_dir / "_checkpoints" / f"{station}_{ym}.done"


def checkpoint_exists(out_dir: Path, station: str, ym: str) -> bool:
    return checkpoint_path(out_dir, station, ym).exists()


def write_checkpoint(out_dir: Path, station: str, ym: str) -> None:
    path = checkpoint_path(out_dir, station, ym)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pd.Timestamp.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Partitioned parquet writer
# ---------------------------------------------------------------------------


def write_partitioned(df: pd.DataFrame, out_dir: Path) -> int:
    """Write a daily DataFrame to ``{out}/station=X/year=Y/month=M/data.parquet``.

    Returns the number of parquet files written. Existing files at the same
    partition path are overwritten. Multiple calls to the same partition
    merge rows (existing file is read, concatenated, deduplicated by date).
    """
    if df.empty:
        return 0
    tmp = df.copy()
    tmp["_year"] = pd.to_datetime(tmp["date"]).dt.year.astype(int)
    tmp["_month"] = pd.to_datetime(tmp["date"]).dt.month.astype(int)
    tmp["_station"] = tmp["station"].astype(str).str.upper()

    written = 0
    for (station, year, month), group in tmp.groupby(
        ["_station", "_year", "_month"]
    ):
        target = (
            out_dir
            / f"station={station}"
            / f"year={int(year):04d}"
            / f"month={int(month):02d}"
            / "data.parquet"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        new_rows = group[OUTPUT_COLUMNS].reset_index(drop=True)
        if target.exists():
            existing = pd.read_parquet(target)
            combined = pd.concat([existing, new_rows], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "station"], keep="last")
            combined = combined.sort_values("date").reset_index(drop=True)
            combined.to_parquet(target, index=False)
        else:
            new_rows.to_parquet(target, index=False)
        written += 1
    return written


# ---------------------------------------------------------------------------
# Live CDS fetch with retries
# ---------------------------------------------------------------------------


def fetch_station_year(
    station: str,
    year: int,
    lat: float,
    lon: float,
    download_dir: Path,
    *,
    client: Any | None = None,
) -> Path:
    """Download one station-year of ERA5 hourly t2m via CDS.

    ``client`` is injectable for tests; when ``None`` a real ``cdsapi.Client``
    is constructed (which reads ``~/.cdsapirc``).

    Returns the path to the downloaded netCDF file. Retries 429/5xx/queue
    failures with exponential backoff.
    """
    if client is None:  # pragma: no cover - exercised only in live mode
        import cdsapi

        client = cdsapi.Client()

    download_dir.mkdir(parents=True, exist_ok=True)
    target = download_dir / f"{station}_{year}.nc"
    request = build_cds_request(year, lat, lon)

    last_exc: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                "CDS retrieve {} {} (attempt {}/{})",
                station,
                year,
                attempt,
                MAX_RETRIES,
            )
            client.retrieve(ERA5_DATASET, request, str(target))
            return target
        except Exception as exc:  # cdsapi raises a variety of types
            last_exc = exc
            delay = RETRY_BACKOFFS_S[min(attempt - 1, len(RETRY_BACKOFFS_S) - 1)]
            logger.warning(
                "CDS retrieve failed for {} {} (attempt {}/{}): {} — backing off {}s",
                station,
                year,
                attempt,
                MAX_RETRIES,
                exc,
                delay,
            )
            time.sleep(delay)

    logger.error(
        "CDS retrieve exhausted for {} {} after {} attempts: {}",
        station,
        year,
        MAX_RETRIES,
        last_exc,
    )
    raise RuntimeError(
        f"CDS retrieve failed for {station} {year} after {MAX_RETRIES} attempts"
    ) from last_exc


# ---------------------------------------------------------------------------
# Fixture loading
# ---------------------------------------------------------------------------


def load_fixture(fixture_path: Path) -> Any:
    """Load an offline ERA5 fixture (netCDF or pickled xarray Dataset).

    Returns an ``xarray.Dataset``.
    """
    import xarray as xr

    if fixture_path.suffix in (".pkl", ".pickle"):
        import pickle

        with open(fixture_path, "rb") as fh:
            obj = pickle.load(fh)
        if not hasattr(obj, "data_vars"):
            raise TypeError(
                f"Fixture {fixture_path} did not unpickle to an xarray-like object"
            )
        return obj
    return xr.open_dataset(fixture_path)


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def iter_station_years(
    stations: Iterable[str],
    start: str,
    end: str,
) -> Iterable[tuple[str, int]]:
    """Yield ``(station, year)`` pairs spanning ``[start, end]`` inclusive."""
    y0 = pd.Timestamp(start).year
    y1 = pd.Timestamp(end).year
    for station in stations:
        for year in range(y0, y1 + 1):
            yield (station, year)


def backfill_era5(
    stations: list[str],
    start: str,
    end: str,
    out_dir: Path,
    *,
    offline: bool = False,
    fixture: Path | None = None,
    client: Any | None = None,
    download_dir: Path | None = None,
    submit_delay_s: float = SUBMIT_DELAY_S,
) -> dict[str, Any]:
    """Backfill ERA5 daily temperatures into a partitioned parquet dataset.

    Returns a summary dict with counts (years processed / skipped, rows written).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if download_dir is None:
        download_dir = out_dir / "_raw_nc"

    if offline and fixture is None:
        raise ValueError("--offline requires --fixture <path>")
    if offline and fixture is not None and not fixture.exists():
        raise FileNotFoundError(f"Offline fixture not found: {fixture}")

    start_date = pd.Timestamp(start).date()
    end_date = pd.Timestamp(end).date()
    if end_date < start_date:
        raise ValueError(f"--end ({end}) precedes --start ({start})")

    # Validate stations.
    for s in stations:
        if s not in STATION_COORDS:
            raise ValueError(
                f"Unknown station {s!r}; must be one of {sorted(STATION_COORDS)}"
            )

    processed = 0
    skipped = 0
    total_rows = 0
    total_files = 0

    fixture_ds = None
    if offline and fixture is not None:
        fixture_ds = load_fixture(fixture)

    for station, year in iter_station_years(stations, start, end):
        ym = f"{year:04d}"  # station-year checkpoint granularity
        if checkpoint_exists(out_dir, station, ym):
            logger.info("Checkpoint present, skipping {} {}", station, ym)
            skipped += 1
            continue

        lat, lon = STATION_COORDS[station]
        tz_name = STATION_TZ[station]

        t0 = time.perf_counter()
        if offline:
            ds = fixture_ds
        else:
            nc_path = fetch_station_year(
                station, year, lat, lon, download_dir, client=client
            )
            import xarray as xr

            ds = xr.open_dataset(nc_path)

        hourly = xarray_to_hourly(ds, lat, lon)
        # Clip hourly frame to the requested date window in local time so we
        # don't emit partial days outside [start, end].
        if not hourly.empty:
            local_dates = (
                hourly["timestamp_utc"].dt.tz_convert(ZoneInfo(tz_name)).dt.date
            )
            mask = (local_dates >= start_date) & (local_dates <= end_date)
            hourly = hourly.loc[mask].reset_index(drop=True)

        daily = aggregate_daily_local(hourly, station, tz_name)
        n_files = write_partitioned(daily, out_dir)
        elapsed = time.perf_counter() - t0
        logger.info(
            "{} {}: {} days, {} files, {:.2f}s",
            station,
            ym,
            len(daily),
            n_files,
            elapsed,
        )
        write_checkpoint(out_dir, station, ym)

        processed += 1
        total_rows += len(daily)
        total_files += n_files

        if not offline:
            time.sleep(submit_delay_s)

    summary = {
        "stations": len(set(stations)),
        "years_processed": processed,
        "years_skipped": skipped,
        "rows_written": total_rows,
        "files_written": total_files,
    }
    logger.info("Backfill summary: {}", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_stations(arg: str) -> list[str]:
    if arg.strip().lower() == "all":
        return list(DEFAULT_STATIONS)
    out = [s.strip().upper() for s in arg.split(",") if s.strip()]
    if not out:
        raise argparse.ArgumentTypeError("--stations must contain at least one ICAO")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ERA5 reanalysis backfill (backtest-only; issue #12 Task A)",
    )
    parser.add_argument(
        "--stations",
        required=True,
        help=(
            "Comma-separated ICAO codes or 'all' for the "
            f"{len(DEFAULT_STATIONS)} core stations"
        ),
    )
    parser.add_argument("--start", required=True, help="YYYY-MM-DD (local civil date)")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD (local civil date)")
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for partitioned parquet (no default)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Read from an offline fixture instead of calling CDS",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help="Path to offline fixture (.nc or pickled xarray Dataset)",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="Directory for intermediate netCDF downloads (default: {output}/_raw_nc)",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)

    stations = _parse_stations(args.stations)

    return backfill_era5(
        stations=stations,
        start=args.start,
        end=args.end,
        out_dir=Path(args.output),
        offline=args.offline,
        fixture=args.fixture,
        download_dir=args.download_dir,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
