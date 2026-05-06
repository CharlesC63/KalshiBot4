"""EMOS v1.5 fitter — 5-year recalibration scaffold.

This is the v1.5 fitter for the KB4 5-year EMOS recalibration. It is
**functionally equivalent** to the v1 Stage-1 Seasonal NGR fitter
(see ``V1_FORM_NOTES.md`` for a full diff). The only differences are
intentional:

* New training window: 2020-09-23 → 2025-12-31 (5y, GEFSv12 cutover).
* New data loader: reads from
  ``s3://kalshibot4-staging/training_samples/_5yr_ingestion/``
  (era5_5yr / gefs_v12 / iem_asos_daily / nws_cli / kalshi_historical).
* New output directory: ``models/emos_v1_5/``.

The math, optimiser, bounds, σ-floor, ridge penalties, output JSON
schema, and per-(station, target) partitioning are **identical** to v1.
We delegate the fit to ``kalshibot4.shared.calibration.v2.seasonal.fit_seasonal``
without alteration so the v1.5 artifacts are drop-in compatible with the
runtime predictor at ``kalshibot4.shared.calibration.emos.predict``.

DO NOT modify v1 source files. This module:

* imports ``fit_seasonal`` from the shared library (read-only use),
* writes only under ``models/emos_v1_5/``,
* does not touch the live trading bot decision logic.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import logging
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: 15 KB4 stations (locked).
STATIONS: tuple[str, ...] = (
    "KATL", "KBOS", "KDCA", "KDEN", "KDFW",
    "KHOU", "KLAS", "KLAX", "KMDW", "KMIA",
    "KMSP", "KNYC", "KPHX", "KSEA", "KSFO",
)

#: Both daily-temperature targets.
TARGETS: tuple[str, ...] = ("max", "min")

#: Locked 5-year training window (GEFSv12 cutover → end-of-2025).
DEFAULT_TRAIN_START: str = "2020-09-23"
DEFAULT_TRAIN_END: str = "2025-12-31"

#: Default output directory (v1.5 artifacts only — DOES NOT collide with v1).
DEFAULT_OUTPUT_DIR: Path = Path(
    "/home/user/workspace/kb4/models/emos_v1_5"
)

#: Default S3 prefix where the 5-year ingestion is landing.
DEFAULT_S3_BUCKET: str = "kalshibot4-staging"
DEFAULT_S3_PREFIX: str = "training_samples/_5yr_ingestion"

#: Schema for the consolidated training table the fitter expects.
CONSOLIDATED_COLUMNS: tuple[str, ...] = (
    "station", "target", "date", "ensemble_mean", "ensemble_std", "obs",
)


# ---------------------------------------------------------------------------
# Logging — file + stdout
# ---------------------------------------------------------------------------


def _make_logger(log_path: Path) -> logging.Logger:
    """Return a logger that writes to both stdout AND ``log_path``."""
    logger = logging.getLogger("emos_v1_5")
    logger.setLevel(logging.INFO)
    # Idempotent: clear any pre-existing handlers (re-runs in same process).
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataSource:
    """Description of where to read training data from.

    ``mode`` is one of:

    * ``"local_consolidated"`` — read a single pre-built parquet file with
      schema ``CONSOLIDATED_COLUMNS``. Used by the validation harness to
      replay the 1-year v1 input.
    * ``"s3_5yr_ingestion"`` — read from the new 5-year S3 layout
      (``iem_asos_daily/`` for ground truth, ``gefs_v12/`` + ``era5_5yr/``
      for ensemble inputs). Used in production once ingestion completes.
    """

    mode: str
    path: str  # local file path or s3://... URI


def _filter_window(
    df: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Restrict ``df`` to ``[start, end]`` (inclusive) on the ``date`` column."""
    if "date" not in df.columns:
        raise ValueError("input frame is missing required 'date' column")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    out = out[(out["date"] >= s) & (out["date"] <= e)].reset_index(drop=True)
    return out


def load_local_consolidated(
    path: str | Path,
    *,
    start: str = DEFAULT_TRAIN_START,
    end: str = DEFAULT_TRAIN_END,
) -> pd.DataFrame:
    """Load a v1-style consolidated parquet and apply train-window filter.

    Schema must be exactly ``CONSOLIDATED_COLUMNS``. Used by the validation
    harness to replay the 1-year input that produced v1 artifacts so the
    v1.5 fitter can be proven equivalent.
    """
    df = pd.read_parquet(path)
    missing = set(CONSOLIDATED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"consolidated parquet at {path} missing columns: {sorted(missing)}"
        )
    df = df[list(CONSOLIDATED_COLUMNS)].copy()
    df = _filter_window(df, start, end)
    df = df.dropna(
        subset=["ensemble_mean", "ensemble_std", "obs"]
    ).reset_index(drop=True)
    return df


def load_s3_5yr_ingestion(
    *,
    bucket: str = DEFAULT_S3_BUCKET,
    prefix: str = DEFAULT_S3_PREFIX,
    stations: Iterable[str] = STATIONS,
    start: str = DEFAULT_TRAIN_START,
    end: str = DEFAULT_TRAIN_END,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Load and consolidate the 5-year ingestion S3 layout.

    Layout (as of stage 4):

    * ``s3://<bucket>/<prefix>/iem_asos_daily/station=<ICAO>/year=<YYYY>/data.csv``
      — ground truth (daily max / daily min temperature).
    * ``s3://<bucket>/<prefix>/gefs_v12/station=<ICAO>/year=<YYYY>/month=<MM>/data.parquet``
      — ensemble forecasts (per-day ``ensemble_mean`` / ``ensemble_std``).
    * ``s3://<bucket>/<prefix>/era5_5yr/station=<ICAO>/year=<YYYY>/data.grib2``
      — reanalysis covariates (read-through at fit time as needed).

    The function returns a frame with ``CONSOLIDATED_COLUMNS`` so the
    downstream fit path is identical to the local-consolidated branch.

    NOTE: GEFSv12 + ERA5 + Kalshi historical ingestion is in flight at the
    time of this scaffold. ``--dry-run`` is supported precisely so this
    loader can be exercised against partial data and report row counts
    without attempting to fit.
    """
    log = logger or logging.getLogger("emos_v1_5")
    try:
        import boto3  # type: ignore
    except ImportError as exc:  # pragma: no cover — boto3 is pinned in pyproject
        raise RuntimeError(
            "boto3 is required for S3 ingestion; install via `pip install -e .`"
        ) from exc

    s3 = boto3.client("s3")
    log.info(
        "S3 loader: bucket=%s prefix=%s stations=%d window=%s..%s",
        bucket, prefix, len(list(stations)), start, end,
    )

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    years = list(range(start_ts.year, end_ts.year + 1))

    obs_frames: list[pd.DataFrame] = []
    fc_frames: list[pd.DataFrame] = []

    for station in stations:
        # ------- ground truth from IEM/ASOS (CSV per station-year) ----------
        for year in years:
            key = (
                f"{prefix}/iem_asos_daily/station={station}/year={year}/data.csv"
            )
            try:
                obj = s3.get_object(Bucket=bucket, Key=key)
                buf = obj["Body"].read()
                obs = pd.read_csv(io.BytesIO(buf))
            except s3.exceptions.NoSuchKey:
                log.warning("missing IEM/ASOS shard s3://%s/%s", bucket, key)
                continue
            except Exception as exc:  # noqa: BLE001
                log.warning("failed to read s3://%s/%s: %s", bucket, key, exc)
                continue
            # IEM/ASOS daily provides at minimum: date, max_temp_f, min_temp_f.
            obs = obs.rename(columns={"valid": "date"})
            if "date" not in obs.columns:
                log.warning("ASOS CSV %s missing 'date' column; skipping", key)
                continue
            obs["station"] = station
            obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
            obs_frames.append(obs)

        # ------- ensemble inputs from GEFSv12 (parquet per station-year-month)
        for year in years:
            for month in range(1, 13):
                key = (
                    f"{prefix}/gefs_v12/station={station}/year={year}/"
                    f"month={month:02d}/data.parquet"
                )
                try:
                    obj = s3.get_object(Bucket=bucket, Key=key)
                    fc = pd.read_parquet(io.BytesIO(obj["Body"].read()))
                except s3.exceptions.NoSuchKey:
                    continue
                except Exception as exc:  # noqa: BLE001
                    log.warning(
                        "failed to read s3://%s/%s: %s", bucket, key, exc,
                    )
                    continue
                if "station" not in fc.columns:
                    fc["station"] = station
                if "date" in fc.columns:
                    fc["date"] = pd.to_datetime(fc["date"]).dt.normalize()
                fc_frames.append(fc)

    if not obs_frames or not fc_frames:
        # Caller will see this through the dry-run summary or a graceful
        # error message — do not throw a hard error here so the scaffold
        # can be inspected before ingestion completes.
        log.warning(
            "incomplete S3 data: obs_shards=%d forecast_shards=%d",
            len(obs_frames), len(fc_frames),
        )
        return pd.DataFrame(columns=list(CONSOLIDATED_COLUMNS))

    obs_df = pd.concat(obs_frames, ignore_index=True)
    fc_df = pd.concat(fc_frames, ignore_index=True)

    # Long-form: each row is one (station, target, date) — derive 'target'
    # from whichever max/min columns the upstream provides.
    long_obs: list[pd.DataFrame] = []
    if {"max_temp_f", "min_temp_f"}.issubset(obs_df.columns):
        long_obs.append(
            obs_df[["station", "date", "max_temp_f"]]
            .rename(columns={"max_temp_f": "obs"})
            .assign(target="max")
        )
        long_obs.append(
            obs_df[["station", "date", "min_temp_f"]]
            .rename(columns={"min_temp_f": "obs"})
            .assign(target="min")
        )
    elif {"target", "obs"}.issubset(obs_df.columns):
        long_obs.append(obs_df[["station", "date", "target", "obs"]])
    else:
        raise ValueError(
            "ASOS frame must expose either {max_temp_f,min_temp_f} or "
            "{target,obs} columns"
        )
    obs_long = pd.concat(long_obs, ignore_index=True)

    if not {"target", "ensemble_mean", "ensemble_std"}.issubset(fc_df.columns):
        raise ValueError(
            "GEFS frame must expose {target, ensemble_mean, ensemble_std}"
        )

    merged = pd.merge(
        fc_df[["station", "target", "date", "ensemble_mean", "ensemble_std"]],
        obs_long[["station", "target", "date", "obs"]],
        on=["station", "target", "date"],
        how="inner",
    )
    merged = _filter_window(merged, start, end)
    merged = merged.dropna(
        subset=["ensemble_mean", "ensemble_std", "obs"]
    ).reset_index(drop=True)
    return merged


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def _doy(dates: pd.Series) -> np.ndarray:
    return pd.to_datetime(dates).dt.dayofyear.to_numpy()


def fit_one(
    df: pd.DataFrame,
    *,
    station: str,
    target: str,
    fitted_date: str,
) -> dict[str, Any]:
    """Fit a single (station, target) and return a JSON-ready dict.

    Delegates to ``kalshibot4.shared.calibration.v2.seasonal.fit_seasonal``
    without modification — this is what guarantees v1.5 is functionally
    equivalent to v1 (same imports, same defaults, same numerics).
    """
    # Local import: keep module import cheap when the validator only wants
    # to exercise the data loader.
    from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal

    sub = df[(df["station"] == station) & (df["target"] == target)].copy()
    sub = sub.sort_values("date").reset_index(drop=True)

    if sub.empty:
        raise ValueError(
            f"no rows for station={station} target={target} in training set"
        )

    params = fit_seasonal(
        ensemble_mean=sub["ensemble_mean"].to_numpy(dtype=float),
        ensemble_std=sub["ensemble_std"].to_numpy(dtype=float),
        doy=_doy(sub["date"]),
        observations=sub["obs"].to_numpy(dtype=float),
        station=station,
        target=target,
        fitted_date=fitted_date,
    )
    return dataclasses.asdict(params)


def fit_all(
    df: pd.DataFrame,
    *,
    fitted_date: str,
    stations: Iterable[str] = STATIONS,
    targets: Iterable[str] = TARGETS,
    logger: logging.Logger | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Fit every (station, target). Returns a dict keyed by the pair."""
    log = logger or logging.getLogger("emos_v1_5")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for station in stations:
        for target in targets:
            try:
                params_dict = fit_one(
                    df, station=station, target=target,
                    fitted_date=fitted_date,
                )
            except ValueError as exc:
                log.warning(
                    "fit_seasonal failed for %s/%s: %s", station, target, exc,
                )
                continue
            out[(station, target)] = params_dict
            log.info(
                "fit OK %s/%s n=%d crps=%.4f",
                station, target,
                params_dict.get("training_n", -1),
                params_dict.get("crps_score", float("nan")),
            )
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_artifacts(
    fits: dict[tuple[str, str], dict[str, Any]],
    output_dir: Path,
    *,
    train_start: str,
    train_end: str,
    fitter_version: str = "v1.5",
    source: DataSource | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Write per-(station, target) JSONs and a manifest."""
    log = logger or logging.getLogger("emos_v1_5")
    output_dir.mkdir(parents=True, exist_ok=True)
    files_written: list[str] = []
    for (station, target), payload in sorted(fits.items()):
        # Provenance is BOOKKEEPING ONLY — never consumed by the runtime
        # predictor. The schema-bearing keys come straight from
        # EMOSParamsV2 and are byte-equivalent to v1's output.
        payload = dict(payload)
        payload["_provenance"] = {
            "fitter_version": fitter_version,
            "training_window": [train_start, train_end],
            "source_mode": source.mode if source else "unknown",
            "source_path": source.path if source else "unknown",
            "fitted_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        fname = f"{station}_{target}.json"
        fpath = output_dir / fname
        fpath.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
        files_written.append(fname)
        log.info("wrote %s", fpath)

    manifest = {
        "fitter_version": fitter_version,
        "training_window": [train_start, train_end],
        "n_stations": len({s for (s, _) in fits}),
        "n_targets": len({t for (_, t) in fits}),
        "n_artifacts": len(fits),
        "files": files_written,
        "source_mode": source.mode if source else "unknown",
        "source_path": source.path if source else "unknown",
        "fitted_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    log.info("wrote manifest %s", manifest_path)
    return manifest_path


# ---------------------------------------------------------------------------
# Dry-run summary
# ---------------------------------------------------------------------------


def dry_run_report(
    df: pd.DataFrame,
    *,
    stations: Iterable[str] = STATIONS,
    targets: Iterable[str] = TARGETS,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Validate inputs without fitting; print and return the row-count report."""
    log = logger or logging.getLogger("emos_v1_5")
    rows_total = int(len(df))
    log.info("dry-run: total rows after window+dropna = %d", rows_total)

    summary: dict[str, Any] = {"total_rows": rows_total, "groups": {}}
    if rows_total == 0:
        log.warning("dry-run: zero rows — ingestion likely incomplete")
        return summary

    df_dt = df.copy()
    df_dt["date"] = pd.to_datetime(df_dt["date"])
    summary["date_min"] = str(df_dt["date"].min().date())
    summary["date_max"] = str(df_dt["date"].max().date())

    log.info(
        "dry-run: date range %s → %s",
        summary["date_min"], summary["date_max"],
    )
    log.info(
        "dry-run: stations present = %d/%d",
        df_dt["station"].nunique(), len(list(stations)),
    )

    for station in stations:
        for target in targets:
            n = int(
                ((df_dt["station"] == station) & (df_dt["target"] == target)).sum()
            )
            summary["groups"][f"{station}/{target}"] = n
            log.info("dry-run:   %s/%s rows=%d", station, target, n)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="fit_emos_v1_5",
        description=(
            "EMOS v1.5 (5-year recalibration) — functionally equivalent to v1, "
            "different training window + output dir."
        ),
    )
    p.add_argument("--start", default=DEFAULT_TRAIN_START,
                   help=f"train window start (default: {DEFAULT_TRAIN_START})")
    p.add_argument("--end", default=DEFAULT_TRAIN_END,
                   help=f"train window end (default: {DEFAULT_TRAIN_END})")
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                   type=Path,
                   help="directory to write per-(station,target) JSON artifacts")
    p.add_argument("--source-mode", choices=("s3_5yr_ingestion", "local_consolidated"),
                   default="s3_5yr_ingestion",
                   help="where to load training data from")
    p.add_argument("--local-path", default=None,
                   help="path to a v1-style consolidated.parquet "
                        "(only used when --source-mode=local_consolidated)")
    p.add_argument("--s3-bucket", default=DEFAULT_S3_BUCKET)
    p.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    p.add_argument("--dry-run", action="store_true",
                   help="validate inputs, print row counts, exit without fitting")
    p.add_argument("--fitted-date", default=None,
                   help="ISO date stamped into artifacts (default: today UTC)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output_dir = Path(args.output_dir).expanduser().resolve()
    log_path = output_dir / "fit.log"
    output_dir.mkdir(parents=True, exist_ok=True)
    log = _make_logger(log_path)

    log.info("emos_v1_5: start; argv=%s", argv if argv is not None else sys.argv[1:])
    log.info("emos_v1_5: window=%s..%s output=%s mode=%s",
             args.start, args.end, output_dir, args.source_mode)

    # Load
    if args.source_mode == "local_consolidated":
        if not args.local_path:
            log.error("--source-mode=local_consolidated requires --local-path")
            return 2
        source = DataSource(mode="local_consolidated", path=str(args.local_path))
        df = load_local_consolidated(
            args.local_path, start=args.start, end=args.end,
        )
    else:
        source = DataSource(
            mode="s3_5yr_ingestion",
            path=f"s3://{args.s3_bucket}/{args.s3_prefix}/",
        )
        df = load_s3_5yr_ingestion(
            bucket=args.s3_bucket,
            prefix=args.s3_prefix,
            stations=STATIONS,
            start=args.start,
            end=args.end,
            logger=log,
        )

    # Dry-run path: validate + exit
    if args.dry_run:
        summary = dry_run_report(df, logger=log)
        # Write a small dry-run artifact for traceability.
        (output_dir / "dry_run_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        log.info("emos_v1_5: dry-run done")
        return 0

    if df.empty:
        log.error(
            "emos_v1_5: empty training frame from source=%s — refusing to fit "
            "(use --dry-run to inspect partial data)", source.mode,
        )
        return 3

    fitted_date = args.fitted_date or date.today().isoformat()
    fits = fit_all(df, fitted_date=fitted_date, logger=log)
    if not fits:
        log.error("emos_v1_5: no fits produced — refusing to write artifacts")
        return 4

    write_artifacts(
        fits, output_dir,
        train_start=args.start, train_end=args.end,
        source=source, logger=log,
    )
    log.info("emos_v1_5: done; %d artifacts written under %s", len(fits), output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
