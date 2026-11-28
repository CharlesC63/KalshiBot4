"""Build the consolidated training parquet for the v1.5 EMOS fitter.

Reads raw S3 ingestion (member-level GEFS parquet + IEM/ASOS CSV) and
emits a parquet with the schema the v1.5 scaffold's
load_local_consolidated() expects:

    columns = [station, target, date, ensemble_mean, ensemble_std, obs]

Aggregation follows kb4_audit/gefs_daily_reduce.py — the canonical
GEFSv12 daily reduction used by v1 (per-member daily max/min from
hourly t_f in local TZ, then mean/std across members).

This is a PREPROCESSOR — it does NOT modify v1 code, v1 emos.py,
v1 section4_gap_emos_fit.py, or the v1.5 fitter scaffold. The fitter
is then called via --source-mode=local_consolidated.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import boto3
import pandas as pd

BUCKET = "kalshibot4-staging"
PREFIX = "training_samples/_5yr_ingestion"

STATION_TZ = {
    "KNYC": "America/New_York",
    "KMDW": "America/Chicago",
    "KMIA": "America/New_York",
    "KDEN": "America/Denver",
    "KLAX": "America/Los_Angeles",
    "KPHL": "America/New_York",
}

# IEM ASOS uses 3-letter station codes
ICAO_TO_ASOS = {
    "KNYC": "NYC",
    "KMDW": "MDW",
    "KMIA": "MIA",
    "KDEN": "DEN",
    "KLAX": "LAX",
    "KPHL": "PHL",
}

# Year coverage per station (from SCOPE_KEEP_MATRIX.json)
KEEP_MATRIX = {
    "KNYC": [2020, 2021, 2022, 2023, 2024, 2025],
    "KMDW": [2020, 2021, 2022, 2023, 2024, 2025],
    "KMIA": [2020, 2021, 2022, 2023, 2024, 2025],
    "KDEN": [2022, 2023, 2024, 2025],
    "KLAX": [2022, 2023, 2024, 2025],
    "KPHL": [2020, 2021, 2022, 2023, 2024, 2025],
}

TRAIN_START = pd.Timestamp("2020-09-23")
TRAIN_END = pd.Timestamp("2025-12-31")
MIN_HOURS_PER_DAY = 6  # drop boundary days

OUT_PARQUET = Path("/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet")
SUMMARY_JSON = Path("/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated_summary.json")


def load_gefs_for_station(s3, station: str, years: list[int]) -> pd.DataFrame:
    """Load raw GEFS member-level parquet for one station × all months×years."""
    frames = []
    for year in years:
        for month in range(1, 13):
            key = f"{PREFIX}/gefs_v12/station={station}/year={year}/month={month:02d}/data.parquet"
            try:
                obj = s3.get_object(Bucket=BUCKET, Key=key)
                buf = obj["Body"].read()
            except s3.exceptions.NoSuchKey:
                continue
            except Exception as exc:
                print(f"  WARN: failed s3://{BUCKET}/{key}: {exc}", flush=True)
                continue
            df = pd.read_parquet(io.BytesIO(buf))
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out


def reduce_gefs_to_daily(df: pd.DataFrame, station: str) -> pd.DataFrame:
    """Reduce member-level hourly GEFS to (station, target, date, ensemble_mean, ensemble_std).

    Pipeline (matches kb4_audit/gefs_daily_reduce.py):
      1. Convert valid_time_utc → local date.
      2. Per (member_idx, local_date): take max(t_f) and min(t_f) across the day.
      3. Aggregate across members: mean + std (ddof=1).
      4. Long-form by target ∈ {max, min}.
    """
    tz = STATION_TZ[station]
    df = df.copy()
    df["valid_time_utc"] = pd.to_datetime(df["valid_time_utc"], utc=True)
    df["local_date"] = df["valid_time_utc"].dt.tz_convert(tz).dt.date

    # Per (member_idx, local_date) daily max and min
    grp = (
        df.groupby(["member_idx", "local_date"], as_index=False)["t_f"]
        .agg(tmax_member="max", tmin_member="min", n_hours="count")
    )
    grp = grp[grp["n_hours"] >= MIN_HOURS_PER_DAY].copy()

    # Across members per local_date
    def _agg(col: str, target_label: str) -> pd.DataFrame:
        a = (
            grp.groupby(["local_date"])[col]
            .agg(ensemble_mean="mean", ensemble_std=lambda x: float(x.std(ddof=1)), n_members="count")
            .reset_index()
        )
        a["target"] = target_label
        a["station"] = station
        return a

    out = pd.concat([_agg("tmax_member", "max"), _agg("tmin_member", "min")], ignore_index=True)
    out["date"] = pd.to_datetime(out["local_date"])
    out = out[["station", "target", "date", "ensemble_mean", "ensemble_std", "n_members"]]
    return out


def load_obs_for_station(s3, station: str, years: list[int]) -> pd.DataFrame:
    """Load IEM/ASOS daily CSV for the station; return long-form (station, target, date, obs)."""
    asos_code = ICAO_TO_ASOS[station]
    frames = []
    for year in years:
        key = f"{PREFIX}/iem_asos_daily/station={station}/year={year}/data.csv"
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=key)
            buf = obj["Body"].read()
        except s3.exceptions.NoSuchKey:
            print(f"  WARN: no ASOS for {station} y{year}", flush=True)
            continue
        df = pd.read_csv(io.BytesIO(buf))
        # IEM produces 'day' column with 3-letter station code; we set ICAO.
        df = df.rename(columns={"day": "date"})
        df["station"] = station
        df["date"] = pd.to_datetime(df["date"])
        frames.append(df[["station", "date", "max_temp_f", "min_temp_f"]])
    if not frames:
        return pd.DataFrame(columns=["station", "target", "date", "obs"])
    obs = pd.concat(frames, ignore_index=True)
    long = pd.concat(
        [
            obs[["station", "date", "max_temp_f"]].rename(columns={"max_temp_f": "obs"}).assign(target="max"),
            obs[["station", "date", "min_temp_f"]].rename(columns={"min_temp_f": "obs"}).assign(target="min"),
        ],
        ignore_index=True,
    )
    return long[["station", "target", "date", "obs"]]


def main() -> int:
    s3 = boto3.client("s3")
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    all_rows: list[pd.DataFrame] = []
    summary = {"per_station_target": {}, "totals": {}}

    for station, years in KEEP_MATRIX.items():
        print(f"=== {station} years={years} ===", flush=True)

        print(f"  loading GEFS member-level …", flush=True)
        gefs_raw = load_gefs_for_station(s3, station, years)
        if gefs_raw.empty:
            print(f"  ERROR: no GEFS rows for {station}", flush=True)
            continue
        print(f"  GEFS rows: {len(gefs_raw):,}", flush=True)

        print(f"  reducing to daily ensemble (mean, std) …", flush=True)
        gefs_daily = reduce_gefs_to_daily(gefs_raw, station)
        print(f"  daily ensemble rows: {len(gefs_daily):,}", flush=True)

        print(f"  loading IEM ASOS truth …", flush=True)
        obs_long = load_obs_for_station(s3, station, years)
        print(f"  ASOS rows: {len(obs_long):,}", flush=True)

        merged = pd.merge(
            gefs_daily[["station", "target", "date", "ensemble_mean", "ensemble_std"]],
            obs_long,
            on=["station", "target", "date"],
            how="inner",
        )
        # Apply window
        merged = merged[(merged["date"] >= TRAIN_START) & (merged["date"] <= TRAIN_END)]
        merged = merged.dropna(subset=["ensemble_mean", "ensemble_std", "obs"]).reset_index(drop=True)
        print(f"  merged (window+dropna): {len(merged):,}", flush=True)

        for tgt in ("max", "min"):
            n = int(((merged["target"] == tgt)).sum())
            summary["per_station_target"][f"{station}/{tgt}"] = n
            print(f"    {station}/{tgt}: n={n}", flush=True)

        all_rows.append(merged)

    if not all_rows:
        print("FATAL: no merged data produced", flush=True)
        return 1

    final = pd.concat(all_rows, ignore_index=True)
    final = final[["station", "target", "date", "ensemble_mean", "ensemble_std", "obs"]]
    final["date"] = pd.to_datetime(final["date"]).dt.strftime("%Y-%m-%d")
    final.to_parquet(OUT_PARQUET, index=False)
    summary["totals"]["rows"] = int(len(final))
    summary["totals"]["stations"] = int(final["station"].nunique())
    summary["totals"]["date_min"] = str(final["date"].min())
    summary["totals"]["date_max"] = str(final["date"].max())
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {OUT_PARQUET} ({len(final):,} rows)")
    print(f"Wrote {SUMMARY_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
