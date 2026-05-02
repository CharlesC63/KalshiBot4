"""Bridge GribStream + Open-Meteo Pro historical archive into the live EMOS
training_samples S3 prefix (FIX-EMOS-1).

The live EMOS Lambda reads ONLY ``s3://{bucket}/training_samples/{station}/
{target}/{YYYY-MM-DD}.json``. Live ingestion only began writing this prefix
on 2026-04-21, so all earlier history (the 2-year Open-Meteo Pro consolidated
ensembles parquet + the 1-year GribStream GEFS/NBM parquets) sits unused on
disk while the Lambda refits on n=8.  This script is a one-shot, idempotent
backfill that mirrors the on-disk archive into S3 in the live JSON schema:

    {
        "station": "KNYC",
        "target": "max" | "min",
        "valid_date": "YYYY-MM-DD",
        "ensemble_mean": float,
        "ensemble_std": float,
        "observation": float,
        "schema_version": "1"
    }

# FIX-EMOS-1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from kalshibot4.shared.models import SCHEMA_VERSION, TrainingSample  # noqa: E402
from kalshibot4.shared.s3 import paths as P  # noqa: E402

DEFAULT_STATIONS = (
    "KATL,KBOS,KDCA,KDEN,KDFW,KHOU,KLAS,KLAX,KMDW,KMIA,KMSP,KNYC,KPHX,KSEA,KSFO"
)
DEFAULT_TARGETS = "max,min"


# ----------------------------- IO helpers ----------------------------- #


def _split_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_paths_arg(values: list[str] | None) -> list[Path]:
    """Accept --flag a.parquet --flag b.parquet OR --flag a.parquet,b.parquet."""
    if not values:
        return []
    out: list[Path] = []
    for v in values:
        for piece in v.split(","):
            piece = piece.strip()
            if piece:
                out.append(Path(piece))
    return out


def _normalise_date_col(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """Coerce the date column to ISO yyyy-mm-dd strings."""
    if df.empty:
        return df
    s = df[col]
    # Already strings? Trust them but normalise via pd.to_datetime to be safe.
    parsed = pd.to_datetime(s, errors="coerce", utc=False)
    out = df.copy()
    out[col] = parsed.dt.strftime("%Y-%m-%d")
    return out


def load_ensembles(paths: Iterable[Path]) -> pd.DataFrame:
    """Load and union one or more ensembles parquets.

    Expected columns: station, date, target, ensemble_mean, ensemble_std.
    Later paths override earlier paths on (station,target,date) collisions.
    """
    frames: list[pd.DataFrame] = []
    for p in paths:
        df = pd.read_parquet(p)
        missing = {"station", "date", "target", "ensemble_mean", "ensemble_std"} - set(df.columns)
        if missing:
            raise ValueError(f"{p} missing columns: {sorted(missing)}")
        df = _normalise_date_col(df, "date")
        frames.append(df[["station", "date", "target", "ensemble_mean", "ensemble_std"]])
        logger.info("ensembles loaded path={} rows={}", p, len(df))
    if not frames:
        return pd.DataFrame(columns=["station", "date", "target", "ensemble_mean", "ensemble_std"])
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["station", "target", "date"], keep="last")
    return out


def load_obs(paths: Iterable[Path]) -> pd.DataFrame:
    """Load and union one or more obs parquets.

    Expected columns: station, date, target, obs (the realised daily max/min in °F).
    """
    frames: list[pd.DataFrame] = []
    for p in paths:
        df = pd.read_parquet(p)
        # Be defensive about column names — older snapshots used `obs`,
        # but `observation` could appear too.
        if "obs" in df.columns:
            obs_col = "obs"
        elif "observation" in df.columns:
            obs_col = "observation"
        else:
            raise ValueError(
                f"{p}: expected an 'obs' or 'observation' column, found {list(df.columns)}"
            )
        missing = {"station", "date", "target"} - set(df.columns)
        if missing:
            raise ValueError(f"{p} missing columns: {sorted(missing)}")
        df = _normalise_date_col(df, "date")
        df = df[["station", "date", "target", obs_col]].rename(columns={obs_col: "observation"})
        frames.append(df)
        logger.info("obs loaded path={} rows={}", p, len(df))
    if not frames:
        return pd.DataFrame(columns=["station", "date", "target", "observation"])
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["station", "target", "date"], keep="last")
    return out


def gefs_member_stats(gefs_path: Path | None) -> pd.DataFrame:
    """Compute (station, valid_date, target, mean, std) from the 31-member
    GEFS GribStream archive — used as a fallback only.

    The GEFS parquet stores hourly traces per member. To map onto the
    daily MAX/MIN target we group by station × member × valid_date in
    local-day terms (UTC-approximation: each station's UTC offset is
    coarse, so we use UTC date for fallback only — this is a fallback,
    not a primary signal).
    """
    if gefs_path is None or not gefs_path.exists():
        return pd.DataFrame(
            columns=["station", "date", "target", "ensemble_mean", "ensemble_std"]
        )
    df = pd.read_parquet(gefs_path)
    needed = {"station", "valid_time_utc", "member", "t_f"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{gefs_path} missing columns: {sorted(missing)}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["valid_time_utc"]).dt.strftime("%Y-%m-%d")
    # per-member daily max & min
    grouped = df.groupby(["station", "date", "member"])["t_f"]
    daily_max = grouped.max().reset_index().rename(columns={"t_f": "val"})
    daily_min = grouped.min().reset_index().rename(columns={"t_f": "val"})
    daily_max["target"] = "max"
    daily_min["target"] = "min"
    daily = pd.concat([daily_max, daily_min], ignore_index=True)
    # mean & std across members
    out = (
        daily.groupby(["station", "date", "target"])["val"]
        .agg(ensemble_mean="mean", ensemble_std="std")
        .reset_index()
    )
    out["ensemble_std"] = out["ensemble_std"].fillna(0.0)
    return out


# ----------------------------- S3 helpers ----------------------------- #


class S3Bridge:
    """Thin boto3 wrapper used only by this script.

    We deliberately don't reuse `kalshibot4.shared.s3.S3Client` because
    that loads `settings` (and therefore secrets-manager-backed env vars)
    at import time, which makes the unit tests painful. Mirroring the
    minimal call surface here is simpler and keeps this script
    self-contained.
    """

    def __init__(self, bucket: str, prefix: str, *, client: Any | None = None) -> None:
        self.bucket = bucket
        # always store with a trailing slash, mirroring shared.s3.paths
        self.prefix = prefix if prefix.endswith("/") else prefix + "/"
        self.client = client or boto3.client("s3")

    def key(self, station: str, target: str, valid_date: str) -> str:
        return f"{self.prefix}{station}/{target}/{valid_date}.json"

    def get_existing(self, key: str) -> dict[str, Any] | None:
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code")
            if code in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise
        body = resp["Body"].read()
        if isinstance(body, str):
            body = body.encode()
        return json.loads(body.decode())

    def put_json(self, key: str, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True, default=str).encode()
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=body, ContentType="application/json"
        )


# ----------------------------- Core logic ----------------------------- #


def _payload_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Compare two training_samples payloads with float-tolerant equality."""
    keys = {"station", "target", "valid_date", "schema_version"}
    if any(a.get(k) != b.get(k) for k in keys):
        return False
    for f in ("ensemble_mean", "ensemble_std", "observation"):
        av = a.get(f)
        bv = b.get(f)
        if av is None and bv is None:
            continue
        if av is None or bv is None:
            return False
        if abs(float(av) - float(bv)) > 1e-6:
            return False
    return True


def build_payloads(
    ensembles: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    stations: list[str],
    targets: list[str],
    start: str,
    end: str,
    gefs_fallback: pd.DataFrame | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (payloads, audit_rows).

    Each ``payload`` matches the live training_samples JSON schema. Each
    ``audit_row`` records (station,target,planned_date,source_ensemble,
    source_obs,status). status ∈ {"planned", "missing_obs", "missing_ensemble"}.
    """
    stn_set = set(stations)
    tgt_set = set(targets)

    # Filter to window + scope
    ens = ensembles[
        ensembles.station.isin(stn_set)
        & ensembles.target.isin(tgt_set)
        & (ensembles.date >= start)
        & (ensembles.date <= end)
    ].copy()
    obs = observations[
        observations.station.isin(stn_set)
        & observations.target.isin(tgt_set)
        & (observations.date >= start)
        & (observations.date <= end)
    ].copy()

    # If GEFS fallback present, prefer Open-Meteo (164-mem) when available,
    # else use GEFS row, and tag.
    ens["_src"] = "open_meteo_164"
    if gefs_fallback is not None and not gefs_fallback.empty:
        gef = gefs_fallback[
            gefs_fallback.station.isin(stn_set)
            & gefs_fallback.target.isin(tgt_set)
            & (gefs_fallback.date >= start)
            & (gefs_fallback.date <= end)
        ].copy()
        gef["_src"] = "gefs_31_fallback"
        # take only the rows missing from primary
        primary_keys = set(zip(ens.station, ens.target, ens.date))
        gef_missing = gef[
            [t not in primary_keys for t in zip(gef.station, gef.target, gef.date)]
        ]
        if len(gef_missing):
            logger.warning(
                "GEFS fallback contributing rows={} (primary missed)",
                len(gef_missing),
            )
        ens_full = pd.concat([ens, gef_missing], ignore_index=True)
    else:
        ens_full = ens

    obs["_src_obs"] = "obs.parquet"

    # Outer join so we can record both directions of misses
    merged = ens_full.merge(
        obs, on=["station", "target", "date"], how="outer", suffixes=("", "_y")
    )

    payloads: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        d = getattr(row, "date")
        if d is None or pd.isna(d):
            continue
        if d < start or d > end:
            continue
        st = getattr(row, "station")
        tg = getattr(row, "target")
        if st not in stn_set or tg not in tgt_set:
            continue
        em = getattr(row, "ensemble_mean")
        es = getattr(row, "ensemble_std")
        ob = getattr(row, "observation")
        src_ens = getattr(row, "_src", None)
        src_obs = getattr(row, "_src_obs", None)
        has_ens = pd.notna(em) and pd.notna(es)
        has_obs = pd.notna(ob)
        if has_ens and has_obs:
            payload = {
                "station": st,
                "target": tg,
                "valid_date": d,
                "ensemble_mean": float(em),
                "ensemble_std": float(es),
                "observation": float(ob),
                "schema_version": SCHEMA_VERSION,
            }
            payloads.append(payload)
            audit.append(
                {
                    "station": st,
                    "target": tg,
                    "planned_date": d,
                    "source_ensemble": src_ens or "",
                    "source_obs": src_obs or "",
                    "status": "planned",
                }
            )
        elif has_ens and not has_obs:
            audit.append(
                {
                    "station": st,
                    "target": tg,
                    "planned_date": d,
                    "source_ensemble": src_ens or "",
                    "source_obs": "",
                    "status": "missing_obs",
                }
            )
        elif has_obs and not has_ens:
            audit.append(
                {
                    "station": st,
                    "target": tg,
                    "planned_date": d,
                    "source_ensemble": "",
                    "source_obs": src_obs or "",
                    "status": "missing_ensemble",
                }
            )
        # else: nothing to record (no ens, no obs)
    # sort for determinism
    payloads.sort(key=lambda p: (p["station"], p["target"], p["valid_date"]))
    audit.sort(
        key=lambda a: (a["station"], a["target"], a["planned_date"], a["status"])
    )
    return payloads, audit


def write_audit_csv(audit_rows: list[dict[str, Any]], path: Path) -> None:
    cols = [
        "station",
        "target",
        "planned_date",
        "source_ensemble",
        "source_obs",
        "status",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in audit_rows:
            w.writerow({c: r.get(c, "") for c in cols})


def upload_payloads(
    payloads: list[dict[str, Any]],
    bridge: S3Bridge,
    *,
    force: bool,
) -> dict[str, int]:
    counts = {"put": 0, "exists_skip": 0, "exists_overwritten": 0, "errors": 0}
    for i, payload in enumerate(payloads, 1):
        key = bridge.key(payload["station"], payload["target"], payload["valid_date"])
        try:
            existing = bridge.get_existing(key)
        except ClientError as e:
            logger.error("get_object error key={} err={}", key, e)
            counts["errors"] += 1
            continue
        if existing is not None:
            if not force and _payload_equal(existing, payload):
                counts["exists_skip"] += 1
                continue
            if not force:
                # different content but no force → leave the live-ingestion
                # version untouched.
                counts["exists_skip"] += 1
                logger.debug(
                    "leaving live-written object untouched key={} (use --force to overwrite)",
                    key,
                )
                continue
            try:
                bridge.put_json(key, payload)
                counts["exists_overwritten"] += 1
            except ClientError as e:
                logger.error("put_object error key={} err={}", key, e)
                counts["errors"] += 1
            continue
        try:
            bridge.put_json(key, payload)
            counts["put"] += 1
        except ClientError as e:
            logger.error("put_object error key={} err={}", key, e)
            counts["errors"] += 1
        if i % 500 == 0:
            logger.info(
                "progress i={}/{} put={} skip={} overwrite={} errors={}",
                i,
                len(payloads),
                counts["put"],
                counts["exists_skip"],
                counts["exists_overwritten"],
                counts["errors"],
            )
    return counts


# ----------------------------- CLI ----------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Backfill EMOS training_samples on S3 from the on-disk Open-Meteo Pro / "
            "GribStream historical archive (FIX-EMOS-1)."
        )
    )
    p.add_argument(
        "--ensembles",
        action="append",
        required=True,
        help=(
            "Path to the consolidated ensembles parquet (cols: station,date,"
            "target,ensemble_mean,ensemble_std). Repeat or comma-separate to "
            "union multiple files."
        ),
    )
    p.add_argument(
        "--obs",
        action="append",
        required=True,
        help=(
            "Path to the obs parquet (cols: station,date,target,obs). Repeat "
            "or comma-separate to union multiple files."
        ),
    )
    p.add_argument(
        "--gefs-fallback",
        default=None,
        help=(
            "Optional path to data/backtest/full_1yr/gefs.parquet — used only "
            "for (station,target,date) triples missing from --ensembles."
        ),
    )
    p.add_argument("--bucket", required=True)
    p.add_argument("--prefix", default="training_samples")
    p.add_argument("--start", required=True, help="ISO yyyy-mm-dd, inclusive")
    p.add_argument("--end", required=True, help="ISO yyyy-mm-dd, inclusive")
    p.add_argument("--stations", default=DEFAULT_STATIONS)
    p.add_argument("--targets", default=DEFAULT_TARGETS)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite S3 objects that already exist with different content.",
    )
    p.add_argument("--audit-out", default=None, help="Path to write audit CSV.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ens_paths = _parse_paths_arg(args.ensembles)
    obs_paths = _parse_paths_arg(args.obs)
    for p in [*ens_paths, *obs_paths]:
        if not p.exists():
            logger.error("input parquet missing: {}", p)
            return 2

    stations = _split_csv(args.stations)
    targets = _split_csv(args.targets)
    logger.info(
        "config bucket={} prefix={} stations={} targets={} window=[{}..{}] dry_run={} force={}",
        args.bucket,
        args.prefix,
        len(stations),
        targets,
        args.start,
        args.end,
        args.dry_run,
        args.force,
    )

    ensembles = load_ensembles(ens_paths)
    obs = load_obs(obs_paths)
    gefs_df = (
        gefs_member_stats(Path(args.gefs_fallback))
        if args.gefs_fallback
        else None
    )

    payloads, audit = build_payloads(
        ensembles,
        obs,
        stations=stations,
        targets=targets,
        start=args.start,
        end=args.end,
        gefs_fallback=gefs_df,
    )

    # Audit summary
    by_status: dict[str, int] = defaultdict(int)
    for r in audit:
        by_status[r["status"]] += 1
    logger.info(
        "build summary planned={} missing_obs={} missing_ensemble={}",
        by_status.get("planned", 0),
        by_status.get("missing_obs", 0),
        by_status.get("missing_ensemble", 0),
    )

    # Per-station-target counts of planned writes
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for p_ in payloads:
        counts[(p_["station"], p_["target"])] += 1

    print("\n=== Per-station/target planned writes ===")
    for st in stations:
        for tg in targets:
            print(f"  {st}/{tg}: {counts.get((st, tg), 0)}")

    if args.audit_out:
        write_audit_csv(audit, Path(args.audit_out))
        logger.info("audit CSV written path={} rows={}", args.audit_out, len(audit))

    if args.dry_run:
        print("\n=== Sample payloads (first 5) ===")
        for sample in payloads[:5]:
            print(json.dumps(sample, sort_keys=True))
        print("\n=== Sample S3 keys (first 5) ===")
        sample_bridge = S3Bridge(args.bucket, args.prefix, client=_NoopClient())
        for sample in payloads[:5]:
            print(
                "s3://"
                + args.bucket
                + "/"
                + sample_bridge.key(
                    sample["station"], sample["target"], sample["valid_date"]
                )
            )
        print(f"\nTotal projected S3 PUTs (new + identical): {len(payloads)}")
        logger.info("dry-run complete; no S3 calls made")
        return 0

    bridge = S3Bridge(args.bucket, args.prefix)
    res = upload_payloads(payloads, bridge, force=args.force)
    logger.info(
        "upload complete put={} exists_skip={} exists_overwritten={} errors={}",
        res["put"],
        res["exists_skip"],
        res["exists_overwritten"],
        res["errors"],
    )
    print(json.dumps(res, sort_keys=True))
    return 0 if res["errors"] == 0 else 1


class _NoopClient:
    """Sentinel client for dry-runs — never actually called."""

    def get_object(self, *a, **kw):  # pragma: no cover - defensive
        raise RuntimeError("NoopClient: refusing S3 call in dry-run")

    def put_object(self, *a, **kw):  # pragma: no cover - defensive
        raise RuntimeError("NoopClient: refusing S3 call in dry-run")


if __name__ == "__main__":
    sys.exit(main())
