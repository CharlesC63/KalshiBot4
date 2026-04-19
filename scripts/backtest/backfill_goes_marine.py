"""GOES-16 ABI-L2 marine-layer burn-off feature for KLAX (backtest-only).

This script derives a single daily float feature — ``burn_off_hour_utc`` —
for the KLAX station from the public GOES-16 ABI-L2 archive on AWS S3
(``noaa-goes16``). The feature is a proxy for when the morning marine
stratus deck over the Los Angeles basin dissipates, which is a well-known
predictor of afternoon high temperatures during May–Sep.

**Scope:** KLAX only. The brief explicitly forbids generalizing to other
stations; KLAX's marine layer is a microclimate feature with no direct
analog at the other KB4 stations (KNYC, KMDW, KMIA, KDEN).

Algorithm
---------
1. For each UTC date in ``[start, end]`` walk the 09–15 UTC window
   (one sample per hour). This maps to roughly 01–07 AM Pacific time —
   the canonical marine-layer morning-to-burn-off window.
2. For each (date, hour) list the product prefix on the anonymous
   ``noaa-goes16`` bucket and pick the first NetCDF file.
3. Open with ``xarray``, subset to ± 0.25° around KLAX (33.94 N, −118.41 W),
   and compute the fractional cloud cover over the ROI.
     - ACMC: mean of the binary cloud mask ``BCM`` (or ``1 - clear``).
     - CMIPC: mean of (Channel-2 reflectance > ``cmipc_threshold``).
4. Detect the **burn-off hour** as the earliest UTC hour where the cloud
   fraction drops below 0.3 and stays below for ≥ 2 consecutive samples.
5. Emit one row per KLAX local (Pacific) date to a partitioned Parquet
   dataset under ``{out}/station=KLAX/year=YYYY/month=MM/data.parquet``.

Checkpoints
-----------
``{out}/_checkpoints/{YYYY-MM-DD}.done`` sentinels let re-runs skip
already-completed days.

CLI
---
::

    python scripts/backtest/backfill_goes_marine.py \\
        --start 2023-01-01 --end 2023-12-31 \\
        --product ACMC \\
        --output data/backtest/goes_klax.parquet

    # Offline smoke (uses a committed fixture, no network):
    python scripts/backtest/backfill_goes_marine.py --offline \\
        --fixture tests/backtest/fixtures/goes/tiny_acmc.nc \\
        --output /tmp/goes_klax.parquet

Credentials
-----------
The ``noaa-goes16`` bucket is **public**. This script uses
``boto3.UNSIGNED`` and must never pick up KB4's AWS credentials.

References
----------
- Product documentation: https://docs.opendata.aws/noaa-goes16/cics-readme.html
- ABI-L2 products overview: https://www.goes-r.gov/products/baseline.html
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger

# GOES-16 archive on AWS (public).
GOES_BUCKET = "noaa-goes16"
GOES_REGION = "us-east-1"

# KLAX location & ROI (decimal degrees).
KLAX_LAT = 33.94
KLAX_LON = -118.41
ROI_HALF_WIDTH_DEG = 0.25

# Sampling window: 09..15 UTC inclusive (01..07 AM PST / 02..08 AM PDT).
SAMPLE_HOURS_UTC = tuple(range(9, 16))

# Burn-off thresholds.
CLOUD_FRACTION_THRESHOLD = 0.3
BURN_OFF_CONSEC_REQUIRED = 2

# CMIPC fallback: Channel-2 reflectance above this counts as "cloudy".
CMIPC_REFLECTANCE_THRESHOLD = 0.35

# Products supported.
SUPPORTED_PRODUCTS = ("ACMC", "CMIPC")

# ThreadPoolExecutor fan-out.
MAX_WORKERS = 4

# Output schema (kept in one place so tests can assert it).
OUTPUT_COLUMNS = (
    "date",
    "station",
    "burn_off_hour_utc",
    "mean_cloud_frac_0915utc",
    "censored",
    "n_samples",
    "source",
    "product",
)

# Pacific Time for KLAX civil-date bucketing. We use a fixed -08:00 offset
# to map 09–15 UTC to the pre-noon window regardless of DST — this is
# acceptable because the full sample window always falls on the same
# local civil date in both PST and PDT.
KLAX_CIVIL_OFFSET = timezone(timedelta(hours=-8))


# ---------------------------------------------------------------------------
# Pure reducers (no I/O — easy to unit-test)
# ---------------------------------------------------------------------------


def roi_cloud_fraction(
    ds: xr.Dataset,
    product: str,
    lat: float = KLAX_LAT,
    lon: float = KLAX_LON,
    half: float = ROI_HALF_WIDTH_DEG,
    cmipc_threshold: float = CMIPC_REFLECTANCE_THRESHOLD,
) -> float:
    """Compute fractional cloud cover over the KLAX ROI from an ABI-L2 dataset.

    The function is defensive about coordinate naming: it accepts either
    ``(lat, lon)`` or ``(latitude, longitude)`` coords. For ACMC it looks
    for ``BCM`` (binary cloud mask) and treats 1 as cloudy. For CMIPC it
    looks for ``CMI`` or ``Rad`` and thresholds reflectance.

    Args:
        ds: Opened xarray Dataset.
        product: ``"ACMC"`` or ``"CMIPC"``.
        lat, lon: ROI center.
        half: Half-width of the (lat, lon) bounding box, degrees.
        cmipc_threshold: Reflectance threshold used for CMIPC.

    Returns:
        Float in ``[0, 1]``. Returns ``float("nan")`` if the ROI is empty
        or the expected variable is absent.
    """
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    if lat_name not in ds.coords or lon_name not in ds.coords:
        return float("nan")

    sub = ds.sel(
        {lat_name: slice(lat - half, lat + half), lon_name: slice(lon - half, lon + half)}
    )
    # xarray slice may be reversed if coords are descending.
    if sub[lat_name].size == 0:
        sub = ds.sel(
            {lat_name: slice(lat + half, lat - half), lon_name: slice(lon - half, lon + half)}
        )
    if sub[lat_name].size == 0 or sub[lon_name].size == 0:
        return float("nan")

    if product.upper() == "ACMC":
        if "BCM" in sub.data_vars:
            arr = np.asarray(sub["BCM"].values, dtype="float64")
            arr = np.where(np.isnan(arr), np.nan, arr)
            cloudy = (arr >= 0.5).astype("float64")
            cloudy[np.isnan(arr)] = np.nan
        else:
            return float("nan")
    elif product.upper() == "CMIPC":
        var = None
        for cand in ("CMI", "Rad", "reflectance"):
            if cand in sub.data_vars:
                var = cand
                break
        if var is None:
            return float("nan")
        arr = np.asarray(sub[var].values, dtype="float64")
        cloudy = (arr > cmipc_threshold).astype("float64")
        cloudy[np.isnan(arr)] = np.nan
    else:
        raise ValueError(f"Unsupported product: {product}")

    finite = cloudy[~np.isnan(cloudy)]
    if finite.size == 0:
        return float("nan")
    return float(finite.mean())


def detect_burn_off(
    hours: list[int],
    fractions: list[float],
    threshold: float = CLOUD_FRACTION_THRESHOLD,
    consec: int = BURN_OFF_CONSEC_REQUIRED,
) -> tuple[float, bool]:
    """Return ``(burn_off_hour_utc, censored)``.

    Parameters
    ----------
    hours: sorted list of UTC hours (e.g. ``[9,10,11,12,13,14,15]``).
    fractions: cloud fraction in ``[0,1]``, same length as ``hours``.
        NaN entries are treated as "no signal" (neither clear nor cloudy)
        and break any running consecutive-clear streak.
    threshold: cloud fraction below which a sample is "clear".
    consec: number of consecutive clear samples required.

    Returns
    -------
    tuple ``(hour, censored)``:
        * hour is the earliest UTC hour whose sample starts a clear
          streak of length ``>= consec``; if no such streak exists, we
          return ``max(hours)+1`` and ``censored=True``.
        * if ``fractions`` is empty, returns ``(NaN, True)``.
    """
    if not hours:
        return (float("nan"), True)
    if len(hours) != len(fractions):
        raise ValueError("hours and fractions must be the same length")

    streak = 0
    streak_start_hour: int | None = None
    for h, f in zip(hours, fractions, strict=True):
        if np.isnan(f):
            streak = 0
            streak_start_hour = None
            continue
        if f < threshold:
            if streak == 0:
                streak_start_hour = h
            streak += 1
            if streak >= consec and streak_start_hour is not None:
                return (float(streak_start_hour), False)
        else:
            streak = 0
            streak_start_hour = None
    # Right-censored: use max sampled hour + 1.
    return (float(max(hours) + 1), True)


# ---------------------------------------------------------------------------
# S3 listing + fetching (anonymous)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HourlySample:
    sample_dt: datetime  # UTC
    cloud_fraction: float


def _anon_s3_client() -> Any:
    """Return a boto3 S3 client using the UNSIGNED signer.

    The GOES-16 bucket is public; we must **not** pick up KB4 AWS creds.
    """
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client(
        "s3",
        region_name=GOES_REGION,
        config=Config(signature_version=UNSIGNED),
    )


def _list_first_key(client: Any, product: str, dt_utc: datetime) -> str | None:
    """Return the first S3 object key at (product, year, DOY, hour) — or None."""
    prefix = (
        f"ABI-L2-{product}/"
        f"{dt_utc.year:04d}/"
        f"{dt_utc.timetuple().tm_yday:03d}/"
        f"{dt_utc.hour:02d}/"
    )
    resp = client.list_objects_v2(Bucket=GOES_BUCKET, Prefix=prefix, MaxKeys=1)
    contents = resp.get("Contents", [])
    if not contents:
        return None
    return str(contents[0]["Key"])


def _open_s3_netcdf(client: Any, key: str) -> xr.Dataset:
    """Download one NetCDF object and open it with xarray (in-memory)."""
    resp = client.get_object(Bucket=GOES_BUCKET, Key=key)
    body = resp["Body"].read()
    # Use netcdf4 engine (in project deps). It accepts a bytes buffer via
    # in-memory file when the file is given as a path; for bytes, we fall
    # back to a scratch file if needed.
    try:
        return xr.open_dataset(io.BytesIO(body), engine="scipy")
    except Exception:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tf:
            tf.write(body)
            tf.flush()
            return xr.open_dataset(tf.name, engine="netcdf4")


def fetch_hourly_cloud_fraction(
    dt_utc: datetime,
    product: str,
    client: Any,
) -> float:
    """Download the first ABI-L2 file for (dt_utc hour) and reduce it to a
    fractional cloud cover over the KLAX ROI.

    Returns ``NaN`` on any listing / download / decode failure.
    """
    try:
        key = _list_first_key(client, product, dt_utc)
        if key is None:
            logger.warning("GOES: no object for {} hour {:02d}", dt_utc.date(), dt_utc.hour)
            return float("nan")
        with _open_s3_netcdf(client, key) as ds:
            return roi_cloud_fraction(ds, product)
    except Exception as exc:  # pragma: no cover - network guard
        logger.warning("GOES fetch failed for {} hour {:02d}: {}", dt_utc.date(), dt_utc.hour, exc)
        return float("nan")


# ---------------------------------------------------------------------------
# Day-level driver
# ---------------------------------------------------------------------------


def _iter_dates(start: str, end: str) -> list[date]:
    d0 = datetime.strptime(start, "%Y-%m-%d").date()
    d1 = datetime.strptime(end, "%Y-%m-%d").date()
    if d1 < d0:
        return []
    out: list[date] = []
    cur = d0
    while cur <= d1:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def _klax_civil_date_for_utc_window(utc_date: date) -> date:
    """Map a UTC calendar date (on which the 09–15 UTC window falls) to the
    matching KLAX Pacific civil date. 09 UTC is 01 AM PST / 02 AM PDT, so the
    whole window is on the same Pacific date as the UTC date *minus one day*.

    Example: 09–15 UTC on 2023-06-15 → 01–07 AM PDT on 2023-06-14 (not quite;
    actually on 2023-06-15 01 AM PST = 09 UTC same day … wait). Let's be
    precise: 09 UTC on 2023-06-15 is 2023-06-15 01:00 PST which is still
    2023-06-15 local date. So the Pacific date *equals* the UTC date for
    09–15 UTC; the offset only matters for hours before 08 UTC.
    """
    window_dt_utc = datetime(utc_date.year, utc_date.month, utc_date.day, 12, tzinfo=UTC)
    return window_dt_utc.astimezone(KLAX_CIVIL_OFFSET).date()


def compute_day_feature(
    utc_date: date,
    product: str,
    client: Any | None,
    offline_sample_fn: Any | None = None,
) -> dict[str, Any]:
    """Compute the one-row feature dict for a single KLAX civil date.

    If ``offline_sample_fn`` is given, it is invoked instead of hitting S3;
    signature ``fn(dt_utc: datetime, product: str) -> float``. Used by tests.
    """
    hours: list[int] = []
    fractions: list[float] = []
    for h in SAMPLE_HOURS_UTC:
        dt = datetime(utc_date.year, utc_date.month, utc_date.day, h, tzinfo=UTC)
        if offline_sample_fn is not None:
            frac = float(offline_sample_fn(dt, product))
        else:
            assert client is not None
            frac = fetch_hourly_cloud_fraction(dt, product, client)
        hours.append(h)
        fractions.append(frac)

    finite = [f for f in fractions if not np.isnan(f)]
    n_samples = len(finite)

    if n_samples < 3:
        mean09 = float(np.nan) if not finite else float(np.mean(finite))
        return {
            "date": _klax_civil_date_for_utc_window(utc_date),
            "station": "KLAX",
            "burn_off_hour_utc": np.float32(np.nan),
            "mean_cloud_frac_0915utc": np.float32(mean09),
            "censored": True,
            "n_samples": np.int16(n_samples),
            "source": "GOES16-ABI-L2",
            "product": product.upper(),
        }

    burn_hour, censored = detect_burn_off(hours, fractions)
    mean09 = float(np.mean(finite))
    return {
        "date": _klax_civil_date_for_utc_window(utc_date),
        "station": "KLAX",
        "burn_off_hour_utc": np.float32(burn_hour if not np.isnan(burn_hour) else np.nan),
        "mean_cloud_frac_0915utc": np.float32(mean09),
        "censored": bool(censored),
        "n_samples": np.int16(n_samples),
        "source": "GOES16-ABI-L2",
        "product": product.upper(),
    }


# ---------------------------------------------------------------------------
# Output layout + checkpoints
# ---------------------------------------------------------------------------


def partition_path(out_dir: Path, d: date) -> Path:
    return out_dir / "station=KLAX" / f"year={d.year:04d}" / f"month={d.month:02d}" / "data.parquet"


def checkpoint_path(out_dir: Path, d: date) -> Path:
    return out_dir / "_checkpoints" / f"{d.isoformat()}.done"


def checkpoint_exists(out_dir: Path, d: date) -> bool:
    return checkpoint_path(out_dir, d).exists()


def write_checkpoint(out_dir: Path, d: date) -> None:
    p = checkpoint_path(out_dir, d)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("ok\n", encoding="utf-8")


def write_partitioned(rows: list[dict[str, Any]], out_dir: Path) -> int:
    """Append ``rows`` to the appropriate ``station=KLAX/year=/month=`` files.

    If the target file exists, rows are merged on ``date`` (new rows win).
    Returns the number of partition files touched.
    """
    if not rows:
        return 0
    df = pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))
    # Ensure dtypes.
    df["burn_off_hour_utc"] = df["burn_off_hour_utc"].astype("float32")
    df["mean_cloud_frac_0915utc"] = df["mean_cloud_frac_0915utc"].astype("float32")
    df["censored"] = df["censored"].astype("bool")
    df["n_samples"] = df["n_samples"].astype("int16")

    touched = 0
    for (year, month), grp in df.groupby(
        [df["date"].map(lambda d: d.year), df["date"].map(lambda d: d.month)]
    ):
        sample_date = date(int(year), int(month), 1)
        target = partition_path(out_dir, sample_date)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            existing = pd.read_parquet(target)
            combined = pd.concat([existing, grp], ignore_index=True)
            combined = combined.drop_duplicates(subset=["date", "station"], keep="last")
            combined.to_parquet(target, index=False)
        else:
            grp.to_parquet(target, index=False)
        touched += 1
    return touched


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def backfill_goes_marine(
    start: str,
    end: str,
    product: str,
    output: Path,
    offline: bool = False,
    fixture: Path | None = None,
    max_workers: int = MAX_WORKERS,
) -> pd.DataFrame:
    """Run the KLAX GOES marine-layer backfill.

    Args:
        start, end: inclusive ISO dates (``"YYYY-MM-DD"``).
        product: ``"ACMC"`` or ``"CMIPC"``.
        output: output root directory (created if missing).
        offline: if True, all hourly samples are read from ``fixture`` and
            network calls are skipped.
        fixture: path to an ABI-L2 NetCDF; required when ``offline=True``.
        max_workers: ThreadPoolExecutor concurrency for live mode.

    Returns:
        DataFrame of all rows written (may be empty).
    """
    product = product.upper()
    if product not in SUPPORTED_PRODUCTS:
        raise ValueError(f"Unsupported product {product!r}; expected one of {SUPPORTED_PRODUCTS}")

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    dates = _iter_dates(start, end)
    if not dates:
        logger.warning("No dates in range {} → {}", start, end)
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS))

    # Build the per-sample fetcher.
    offline_sample_fn: Any | None = None
    client: Any | None = None
    if offline:
        if fixture is None or not Path(fixture).exists():
            logger.error("--offline requires a valid --fixture path (got {})", fixture)
            return pd.DataFrame(columns=list(OUTPUT_COLUMNS))
        fixture_ds = xr.open_dataset(fixture, engine="netcdf4")
        cached_frac = roi_cloud_fraction(fixture_ds, product)
        logger.info("Offline mode: fixture {} → cloud_fraction={:.3f}", fixture, cached_frac)

        def _offline(dt_utc: datetime, p: str) -> float:
            return cached_frac

        offline_sample_fn = _offline
    else:
        client = _anon_s3_client()

    rows: list[dict[str, Any]] = []

    def _run_one(d: date) -> dict[str, Any] | None:
        if checkpoint_exists(out_dir, d):
            logger.info("KLAX {}: checkpoint present, skipping.", d.isoformat())
            return None
        row = compute_day_feature(d, product, client, offline_sample_fn)
        return row

    if offline or max_workers <= 1:
        # Serial path (tests + tiny ranges).
        for d in dates:
            row = _run_one(d)
            if row is None:
                continue
            rows.append(row)
            write_partitioned([row], out_dir)
            write_checkpoint(out_dir, d)
            logger.info(
                "KLAX {}: burn_off={} censored={} n_samples={}",
                d.isoformat(),
                row["burn_off_hour_utc"],
                row["censored"],
                int(row["n_samples"]),
            )
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_run_one, d): d for d in dates}
            for fut in as_completed(futures):
                d = futures[fut]
                row = fut.result()
                if row is None:
                    continue
                rows.append(row)
                write_partitioned([row], out_dir)
                write_checkpoint(out_dir, d)
                logger.info(
                    "KLAX {}: burn_off={} censored={} n_samples={}",
                    d.isoformat(),
                    row["burn_off_hour_utc"],
                    row["censored"],
                    int(row["n_samples"]),
                )

    if not rows:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS))
    return pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Backfill the GOES-16 ABI-L2 marine-layer burn-off feature for KLAX. "
            "KLAX-only by design — no --stations flag."
        ),
    )
    p.add_argument("--start", default="2023-01-01", help="Inclusive ISO start date.")
    p.add_argument("--end", default="2023-12-31", help="Inclusive ISO end date.")
    p.add_argument(
        "--product",
        default="ACMC",
        choices=list(SUPPORTED_PRODUCTS),
        help="ABI-L2 product: ACMC (clear-sky mask, preferred) or CMIPC (cloud & moisture).",
    )
    p.add_argument(
        "--output",
        default="data/backtest/goes_klax.parquet",
        help="Output root (partitioned as station=KLAX/year=YYYY/month=MM/data.parquet).",
    )
    p.add_argument("--offline", action="store_true", help="Use --fixture only; skip network.")
    p.add_argument(
        "--fixture",
        default=None,
        help="Path to a local ABI-L2 NetCDF used for every sample in --offline mode.",
    )
    p.add_argument(
        "--max-workers", type=int, default=MAX_WORKERS, help="Max S3 thread-pool workers."
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    fixture = Path(args.fixture) if args.fixture else None
    backfill_goes_marine(
        start=args.start,
        end=args.end,
        product=args.product,
        output=Path(args.output),
        offline=args.offline,
        fixture=fixture,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
