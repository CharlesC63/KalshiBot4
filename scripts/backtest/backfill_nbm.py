"""NBM (National Blend of Models) archive backfill — **DEPRECATED**.

.. deprecated::
    This raw-grib2 NBM backfill is deprecated in favour of
    :mod:`scripts.backtest.backfill_gribstream_nbm` (see PR #44 / issue #45).

    The GribStream path was live-benchmarked at ~100× faster than this one
    (1 yr × 15 stations × 2 m TMP completed in ~96 s / 6.9 MB via a single
    HTTPS POST, vs. this script grinding through ~180 MB-per-lead-hour CONUS
    core grib2 files from the public ``noaa-nbm-grib2-pds`` S3 bucket).

    **When to still use this script (it is retained, not removed):**

    * GribStream service outage / rate-limit — raw S3 is an independent fallback.
    * Air-gapped or offline environments that can't reach the GribStream API.
    * Provenance / reproducibility audits that need the canonical NOAA bytes.

    New runs should default to ``backfill_gribstream_nbm.py``. The orchestrator
    (``assemble_backtest_dataset.py``) routes NBM through GribStream by default
    and keeps this path reachable via ``--nbm-source raw-grib2``.

Downloads station-nearest gridded forecast 2-metre temperatures from the public
``noaa-nbm-grib2-pds`` S3 bucket (anonymous / ``boto3.UNSIGNED``) for a range of
issue dates and cycles, extracts nearest-gridpoint ``t2m`` for each KB4 station,
and writes a partitioned Parquet dataset suitable for downstream backtest work.

Layout reference (CONUS core product):
    ``blend.YYYYMMDD/HH/core/blend.tHHz.core.fFFF.co.grib2``

Archive availability notes
--------------------------
Observed empirically on the public bucket:

* Earliest top-level ``blend.YYYYMMDD/`` prefix: **2020-05-18**.
* Earliest date with CONUS ``core`` product (``.co.grib2``): **2020-09-30**.
* 00Z and 12Z cycles are populated consistently from 2021-01-01 onward.

For backtest we only need the 00Z and 12Z issue cycles — this keeps the archive
footprint tractable (each CONUS core grib2 file is ~180 MB on the wire).

Output schema (long format — one row per forecast lead-hour per station-cycle):
    - ``issue_time_utc``  : ``datetime64[ns, UTC]``
    - ``valid_time_utc``  : ``datetime64[ns, UTC]``
    - ``lead_h``          : ``int16``
    - ``station``         : ``str``
    - ``t_f``             : ``float32``  (2m temperature in °F)
    - ``source``          : ``str``      ("NBM")
    - ``product``         : ``str``      ("core")
    - ``nbm_version``     : ``str``      (derived from filename)

Only lead hours in ``[0, max_lead]`` (default 72) are persisted.

Usage
-----
::

    python scripts/backtest/backfill_nbm.py \\
        --stations KNYC,KLAX \\
        --start 2023-01-01 --end 2023-01-02 \\
        --cycles 00,12 \\
        --max-lead 72 \\
        --output data/backtest/nbm.parquet

    # Offline replay through the grib2→parquet code path using a fixture:
    python scripts/backtest/backfill_nbm.py \\
        --offline \\
        --fixture tests/backtest/fixtures/nbm/tiny_nbm.pkl \\
        --stations KNYC \\
        --start 2024-01-01 --end 2024-01-01 \\
        --cycles 00 \\
        --output /tmp/nbm.parquet

Secrets
-------
The ``noaa-nbm-grib2-pds`` bucket is public. This script intentionally uses the
``boto3.UNSIGNED`` signer so that no AWS credentials (including any present in
``.env.local``) can ever be sent to this bucket. Live AWS credentials are
deliberately not read by this script.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import pickle
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

# Deprecation notice: raw-grib2 NBM path is retained as a safety net, but new
# runs should use scripts/backtest/backfill_gribstream_nbm.py (PR #44 / #45).
warnings.warn(
    "scripts/backtest/backfill_nbm.py is deprecated: the raw-grib2 NBM backfill "
    "is ~100x slower than the GribStream-based replacement in "
    "scripts/backtest/backfill_gribstream_nbm.py. Prefer that script for new "
    "runs; this one is retained only as a fallback for GribStream outages, "
    "air-gapped environments, and provenance audits. See issue #45.",
    DeprecationWarning,
    stacklevel=2,
)

# Station lat/lon table — mirrors backfill_ensembles.STATION_COORDS.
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

NBM_BUCKET = "noaa-nbm-grib2-pds"
NBM_REGION = "us-east-1"
MAX_WORKERS = 4
MAX_RETRIES = 5


# ---------------------------------------------------------------------------
# S3 client (anonymous / UNSIGNED)
# ---------------------------------------------------------------------------

def _make_s3_client() -> Any:
    """Build an anonymous (UNSIGNED) boto3 S3 client.

    Using ``UNSIGNED`` guarantees that no ambient AWS credentials (env vars,
    ``.env.local``, shared config, etc.) are ever attached to requests made by
    this script. This script's blast radius is strictly the public NBM bucket.
    """
    import boto3  # local import so tests can run without boto3 installed
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client(
        "s3",
        region_name=NBM_REGION,
        config=Config(signature_version=UNSIGNED),
    )


# ---------------------------------------------------------------------------
# Key construction
# ---------------------------------------------------------------------------

def build_nbm_key(issue_date: date, cycle: int, lead_h: int) -> str:
    """Return the S3 key for a given (issue_date, cycle, lead_h) triple."""
    return (
        f"blend.{issue_date.strftime('%Y%m%d')}/{cycle:02d}/core/"
        f"blend.t{cycle:02d}z.core.f{lead_h:03d}.co.grib2"
    )


def parse_nbm_version(key_or_path: str) -> str:
    """Extract a short version token from the NBM filename.

    The NBM bucket files don't embed an explicit version in the filename, so
    we use the enclosing ``blend.YYYYMMDD`` date as a stable, monotonically
    increasing version token. Returns ``"unknown"`` if the pattern is missing.
    """
    import re

    m = re.search(r"blend\.(\d{8})", key_or_path)
    return f"blend.{m.group(1)}" if m else "unknown"


# ---------------------------------------------------------------------------
# Nearest-gridpoint lookup
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GridIndex:
    """Nearest-neighbour lookup index built from a 2D lat/lon grid."""

    lat2d: np.ndarray
    lon2d: np.ndarray

    def nearest(self, station_lat: float, station_lon: float) -> tuple[int, int]:
        """Return the ``(y, x)`` grid index closest to the station coord.

        Uses a simple vectorised equirectangular distance approximation —
        adequate for "nearest NBM gridpoint" (grid spacing ~2.5 km) and
        dependency-free (no SciPy KDTree required).
        """
        # Normalise station lon to match the grid's convention (handle -180..180
        # vs 0..360 by coercing longitudes through cosine/sine directly).
        dlat = self.lat2d - station_lat
        dlon = ((self.lon2d - station_lon + 180.0) % 360.0) - 180.0
        # Equirectangular approximation — scale lon by cos(lat).
        cos_lat = np.cos(np.deg2rad(station_lat))
        d2 = dlat * dlat + (dlon * cos_lat) ** 2
        flat_idx = int(np.argmin(d2))
        y, x = np.unravel_index(flat_idx, self.lat2d.shape)
        return int(y), int(x)


def build_grid_index(ds: Any) -> GridIndex:
    """Build a :class:`GridIndex` from an xarray Dataset with 2D lat/lon."""
    lat = np.asarray(ds["latitude"].values, dtype=np.float64)
    lon = np.asarray(ds["longitude"].values, dtype=np.float64)
    if lat.ndim == 1 and lon.ndim == 1:
        # Regular lat/lon grid — broadcast to 2D.
        lon2d, lat2d = np.meshgrid(lon, lat)
    else:
        lat2d, lon2d = lat, lon
    return GridIndex(lat2d=lat2d, lon2d=lon2d)


# ---------------------------------------------------------------------------
# Dataset extraction (grib2 / fixture → DataFrame rows)
# ---------------------------------------------------------------------------

def _kelvin_to_fahrenheit(k: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(k) - 273.15) * 9.0 / 5.0 + 32.0


def extract_station_rows(
    ds: Any,
    stations: list[str],
    issue_time_utc: datetime,
    lead_h: int,
    nbm_version: str,
) -> list[dict[str, Any]]:
    """Pull nearest-gridpoint ``t2m`` for each station out of an xarray Dataset.

    ``ds`` must expose:
      * a 2D (or 1D broadcastable) ``latitude``/``longitude`` coord pair
      * a ``t2m`` variable in Kelvin
    """
    if "t2m" not in ds.data_vars:
        raise KeyError("Dataset missing 't2m' variable")
    idx = build_grid_index(ds)
    t2m = np.asarray(ds["t2m"].values, dtype=np.float64)
    valid_time = issue_time_utc + timedelta(hours=lead_h)

    rows: list[dict[str, Any]] = []
    for station in stations:
        coords = STATION_COORDS.get(station.upper())
        if coords is None:
            logger.warning("Unknown station {}; skipping.", station)
            continue
        y, x = idx.nearest(coords[0], coords[1])
        if t2m.ndim != 2:
            # Some datasets carry a trailing singleton time dim — squeeze.
            t2m_flat = np.squeeze(t2m)
        else:
            t2m_flat = t2m
        t_k = float(t2m_flat[y, x])
        t_f = float(_kelvin_to_fahrenheit(t_k))
        rows.append(
            {
                "issue_time_utc": issue_time_utc,
                "valid_time_utc": valid_time,
                "lead_h": np.int16(lead_h),
                "station": station.upper(),
                "t_f": np.float32(t_f),
                "source": "NBM",
                "product": "core",
                "nbm_version": nbm_version,
            }
        )
    return rows


def open_nbm_dataset(path: str | Path) -> Any:
    """Open a NBM CONUS core grib2 file and return a 2m-temperature Dataset.

    Filter is applied via ``cfgrib`` ``filter_by_keys`` to pull only the
    2-metre temperature message (shortName ``2t``, level 2 above ground).
    """
    import xarray as xr

    return xr.open_dataset(
        str(path),
        engine="cfgrib",
        backend_kwargs={
            "filter_by_keys": {
                "shortName": "2t",
                "typeOfLevel": "heightAboveGround",
                "level": 2,
            },
        },
    )


def load_fixture_dataset(path: str | Path) -> Any:
    """Load a fixture dataset.

    Two formats are supported:

    * ``.grib2`` — opened through :func:`open_nbm_dataset`.
    * ``.pkl`` / ``.pickle`` — a pickled :class:`xarray.Dataset`. We commit a
      pickled dataset in ``tests/backtest/fixtures/nbm/`` because producing a
      tiny synthetic grib2 with a real NWS-layout Lambert projection is
      awkward and bulky.
    """
    p = Path(path)
    if p.suffix.lower() in {".pkl", ".pickle"}:
        with p.open("rb") as fh:
            return pickle.load(fh)
    return open_nbm_dataset(p)


# ---------------------------------------------------------------------------
# S3 download w/ retry
# ---------------------------------------------------------------------------

def download_with_retry(
    s3_client: Any,
    key: str,
    dest: Path,
    max_retries: int = MAX_RETRIES,
) -> bool:
    """Download ``key`` into ``dest``. Returns True on success, False if missing.

    * 403 / 404 → treated as "missing" (expected archive gaps). No retry.
    * 5xx / network errors → exponential backoff up to ``max_retries``.
    """
    from botocore.exceptions import ClientError

    for attempt in range(1, max_retries + 1):
        try:
            s3_client.download_file(NBM_BUCKET, key, str(dest))
            return True
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            if code in {"NoSuchKey", "404", "403"} or status in {403, 404}:
                logger.warning("Missing NBM object {} (code={})", key, code or status)
                return False
            if attempt == max_retries:
                logger.error("S3 error on {} after {} attempts: {}", key, attempt, exc)
                return False
            sleep_s = 2 ** (attempt - 1)
            logger.warning(
                "S3 error on {} (attempt {}/{}): {} — retrying in {}s",
                key, attempt, max_retries, exc, sleep_s,
            )
            time.sleep(sleep_s)
        except Exception as exc:  # pragma: no cover - defensive
            if attempt == max_retries:
                logger.error("Network error on {} after {} attempts: {}", key, attempt, exc)
                return False
            time.sleep(2 ** (attempt - 1))
    return False


# ---------------------------------------------------------------------------
# Per-(issue_date, cycle) worker
# ---------------------------------------------------------------------------

def process_cycle(
    issue_date: date,
    cycle: int,
    stations: list[str],
    max_lead: int,
    output_root: Path,
    s3_client: Any,
    tmp_root: Path,
) -> int:
    """Process one (issue_date, cycle): download each lead-hour grib2, extract
    station rows, write partitioned parquet, and drop a checkpoint sentinel.

    Returns the number of rows written (0 if the cycle was skipped).
    """
    checkpoint = output_root / "_checkpoints" / f"{issue_date.isoformat()}_{cycle:02d}.done"
    if checkpoint.exists():
        logger.info("Checkpoint present for {} {}Z — skipping.", issue_date, cycle)
        return 0

    issue_time_utc = datetime(
        issue_date.year, issue_date.month, issue_date.day, cycle, tzinfo=UTC
    )
    cycle_rows: list[dict[str, Any]] = []
    tmp_dir = tmp_root / f"{issue_date.isoformat()}_{cycle:02d}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for lead_h in range(0, max_lead + 1):
        key = build_nbm_key(issue_date, cycle, lead_h)
        dest = tmp_dir / Path(key).name
        ok = download_with_retry(s3_client, key, dest)
        if not ok:
            continue
        try:
            ds = open_nbm_dataset(dest)
            try:
                rows = extract_station_rows(
                    ds, stations, issue_time_utc, lead_h, parse_nbm_version(key)
                )
                cycle_rows.extend(rows)
            finally:
                ds.close()
        except Exception as exc:
            logger.warning("Failed to parse {}: {}", key, exc)
        finally:
            try:
                dest.unlink()
            except OSError:
                pass

    if cycle_rows:
        _write_partitioned(cycle_rows, output_root, max_lead)
    # Always write a checkpoint so we don't re-try a cycle that legitimately
    # has no archive data.
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.touch()
    logger.info(
        "Completed {} {:02d}Z: {} rows across {} stations",
        issue_date, cycle, len(cycle_rows), len(stations),
    )
    return len(cycle_rows)


def _write_partitioned(rows: list[dict[str, Any]], output_root: Path, max_lead: int) -> None:
    """Write rows to ``station=.../issue_date=.../cycle=.../data.parquet``."""
    df = pd.DataFrame(rows)
    df = df[(df["lead_h"] >= 0) & (df["lead_h"] <= max_lead)].copy()
    if df.empty:
        return
    # Enforce dtypes so the persisted schema is stable.
    df["issue_time_utc"] = pd.to_datetime(df["issue_time_utc"], utc=True)
    df["valid_time_utc"] = pd.to_datetime(df["valid_time_utc"], utc=True)
    df["lead_h"] = df["lead_h"].astype("int16")
    df["t_f"] = df["t_f"].astype("float32")

    for (station, _issue_date, _cycle), sub in df.groupby(
        ["station", df["issue_time_utc"].dt.date, df["issue_time_utc"].dt.hour]
    ):
        cycle = int(sub["issue_time_utc"].dt.hour.iloc[0])
        issue_date = sub["issue_time_utc"].dt.date.iloc[0]
        part_dir = (
            output_root
            / f"station={station}"
            / f"issue_date={issue_date.isoformat()}"
            / f"cycle={cycle:02d}"
        )
        part_dir.mkdir(parents=True, exist_ok=True)
        sub.reset_index(drop=True).to_parquet(part_dir / "data.parquet", index=False)


# ---------------------------------------------------------------------------
# Offline replay
# ---------------------------------------------------------------------------

def run_offline(
    fixture: Path,
    stations: list[str],
    start: date,
    end: date,
    cycles: list[int],
    max_lead: int,
    output_root: Path,
) -> pd.DataFrame:
    """Replay a fixture through the grib2→parquet path for each (date, cycle).

    The fixture dataset is used as the *single* 2m-temperature snapshot; we
    synthesise one row per lead hour in ``[0, max_lead]`` per station per cycle
    by reusing the fixture grid for every lead. This exercises the nearest-
    gridpoint lookup, schema, partitioning, and lead-hour filter.
    """
    ds = load_fixture_dataset(fixture)
    try:
        all_rows: list[dict[str, Any]] = []
        day = start
        while day <= end:
            for cycle in cycles:
                issue_time_utc = datetime(
                    day.year, day.month, day.day, cycle, tzinfo=UTC
                )
                for lead_h in range(0, max_lead + 1):
                    rows = extract_station_rows(
                        ds,
                        stations,
                        issue_time_utc,
                        lead_h,
                        nbm_version=f"fixture.{day.strftime('%Y%m%d')}",
                    )
                    all_rows.extend(rows)
                # Checkpoint for completed (date, cycle).
                ckpt = (
                    output_root / "_checkpoints"
                    / f"{day.isoformat()}_{cycle:02d}.done"
                )
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                ckpt.touch()
            day += timedelta(days=1)
    finally:
        if hasattr(ds, "close"):
            ds.close()
    if not all_rows:
        return pd.DataFrame()
    _write_partitioned(all_rows, output_root, max_lead)
    df = pd.DataFrame(all_rows)
    df = df[(df["lead_h"] >= 0) & (df["lead_h"] <= max_lead)].copy()
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def backfill_nbm(
    stations: list[str],
    start: date,
    end: date,
    cycles: list[int],
    max_lead: int,
    output_root: Path,
    max_workers: int = MAX_WORKERS,
) -> int:
    """Run the full backfill across ``(issue_date, cycle)`` pairs."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    tmp_root = output_root / "_tmp_nbm"
    tmp_root.mkdir(parents=True, exist_ok=True)

    s3 = _make_s3_client()

    tasks: list[tuple[date, int]] = []
    day = start
    while day <= end:
        for cycle in cycles:
            tasks.append((day, cycle))
        day += timedelta(days=1)

    total_rows = 0
    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(
                process_cycle, d, c, stations, max_lead, output_root, s3, tmp_root
            ): (d, c)
            for d, c in tasks
        }
        for fut in cf.as_completed(futures):
            d, c = futures[fut]
            try:
                total_rows += fut.result()
            except Exception as exc:  # pragma: no cover - defensive
                logger.error("Unhandled error for {} {}Z: {}", d, c, exc)
    logger.info("Backfill complete — {} total rows written.", total_rows)
    return total_rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _parse_stations(s: str) -> list[str]:
    if s.strip().lower() == "all":
        return list(STATION_COORDS.keys())
    return [tok.strip().upper() for tok in s.split(",") if tok.strip()]


def _parse_cycles(s: str) -> list[int]:
    return [int(tok.strip()) for tok in s.split(",") if tok.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Backfill NOAA NBM 2m-temperature forecasts for KB4 stations."
    )
    p.add_argument("--stations", default="all")
    p.add_argument("--start", type=_parse_date, default=_parse_date("2023-01-01"))
    p.add_argument("--end", type=_parse_date, default=_parse_date("2024-12-31"))
    p.add_argument("--cycles", default="00,12")
    p.add_argument("--max-lead", type=int, default=72)
    p.add_argument("--output", type=Path, default=Path("data/backtest/nbm.parquet"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--fixture", type=Path, default=None)
    p.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    stations = _parse_stations(args.stations)
    cycles = _parse_cycles(args.cycles)
    output_root = Path(args.output)

    if args.offline:
        if args.fixture is None or not Path(args.fixture).exists():
            logger.error("--offline requires a valid --fixture path.")
            return 2
        df = run_offline(
            fixture=Path(args.fixture),
            stations=stations,
            start=args.start,
            end=args.end,
            cycles=cycles,
            max_lead=args.max_lead,
            output_root=output_root,
        )
        logger.info("Offline replay produced {} rows under {}", len(df), output_root)
        return 0

    total = backfill_nbm(
        stations=stations,
        start=args.start,
        end=args.end,
        cycles=cycles,
        max_lead=args.max_lead,
        output_root=output_root,
        max_workers=args.max_workers,
    )
    return 0 if total >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
