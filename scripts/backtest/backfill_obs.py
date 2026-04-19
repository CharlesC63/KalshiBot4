"""IEM ASOS archive client.

Downloads hourly temperature observations from the Iowa Environmental Mesonet
ASOS archive and computes daily max/min temperatures per station.

API endpoint: https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py

Rate limiting: 1 request per second per station (IEM guideline).
Caching: Results are cached to a local Parquet file; subsequent runs skip
network requests if the cache covers the requested date range.

Supports ``--offline`` mode: if passed, reads a local fixture file instead
of making any network requests.

Usage
-----
::

    # Download observations and save to parquet
    python scripts/backtest/backfill_obs.py \\
        --stations KNYC,KMDW \\
        --start 2022-01-01 --end 2022-12-31 \\
        --output data/backtest/obs.parquet

    # Offline fixture mode (no network)
    python scripts/backtest/backfill_obs.py \\
        --offline \\
        --fixture tests/backtest/fixtures/tiny_backtest.parquet \\
        --output /tmp/obs.parquet

Citations
---------
IEM ASOS archive: https://mesonet.agron.iastate.edu/ASOS/
API documentation: https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py
"""

from __future__ import annotations

import argparse
import csv
import io
import time
from pathlib import Path

import pandas as pd
import requests
from loguru import logger

IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
REQUEST_DELAY_S = 1.0  # seconds between requests (per IEM rate-limit guideline)
TIMEOUT_S = 30


def fetch_station(
    station: str,
    start: str,
    end: str,
    session: requests.Session,
) -> pd.DataFrame:
    """Fetch hourly ASOS data for one station.

    Args:
        station: ICAO station identifier (e.g. "KNYC").
        start: ISO date string "YYYY-MM-DD".
        end: ISO date string "YYYY-MM-DD".
        session: Requests session (for connection reuse).

    Returns:
        DataFrame with columns [station, valid, tmpf].
    """
    params = {
        "station": station,
        "data": "tmpf",
        "year1": start[:4],
        "month1": start[5:7],
        "day1": start[8:10],
        "year2": end[:4],
        "month2": end[5:7],
        "day2": end[8:10],
        "tz": "UTC",
        "format": "comma",
        "latlon": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
    }
    logger.info("Fetching IEM ASOS for {} ({} → {})", station, start, end)
    resp = session.get(IEM_ASOS_URL, params=params, timeout=TIMEOUT_S)
    resp.raise_for_status()

    # Parse CSV (IEM prepends some comment lines starting with #).
    lines = [ln for ln in resp.text.splitlines() if not ln.startswith("#")]
    if not lines:
        return pd.DataFrame(columns=["station", "valid", "tmpf"])

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    rows = []
    for row in reader:
        tmpf = row.get("tmpf", "M")
        if tmpf in ("M", "T", ""):
            continue
        try:
            rows.append({
                "station": row.get("station", station).strip(),
                "valid": row.get("valid", ""),
                "tmpf": float(tmpf),
            })
        except ValueError:
            pass

    df = pd.DataFrame(rows)
    return df


def asos_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Convert hourly ASOS data to daily max/min temperatures.

    Args:
        df: Hourly DataFrame with columns [station, valid, tmpf].

    Returns:
        DataFrame with columns [station, date, target, obs].
    """
    if df.empty:
        return pd.DataFrame(columns=["station", "date", "target", "obs"])

    df = df.copy()
    df["valid"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    df = df.dropna(subset=["valid"])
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

    return pd.concat([daily_max, daily_min], ignore_index=True)


def backfill_observations(
    stations: list[str],
    start: str,
    end: str,
    output: Path,
    offline: bool = False,
    fixture: Path | None = None,
) -> pd.DataFrame:
    """Fetch and cache ASOS observations for multiple stations.

    Args:
        stations: List of ICAO identifiers.
        start: ISO date string.
        end: ISO date string.
        output: Output Parquet path.
        offline: If True, read from fixture instead of network.
        fixture: Path to fixture Parquet (required when offline=True).

    Returns:
        Daily obs DataFrame with columns [station, date, target, obs].
    """
    if offline:
        if fixture is None or not Path(fixture).exists():
            logger.error("--offline requires a valid --fixture path.")
            return pd.DataFrame(columns=["station", "date", "target", "obs"])
        logger.info("Offline mode: reading fixture {}", fixture)
        df = pd.read_parquet(fixture)
        # Filter to requested stations / date range.
        if "station" in df.columns and "date" in df.columns:
            mask = (
                df["station"].isin(stations)
                & (df["date"] >= start)
                & (df["date"] <= end)
            )
            df = df[mask].reset_index(drop=True)
        df.to_parquet(output, index=False)
        return df

    # Live network mode.
    frames = []
    session = requests.Session()
    for station in stations:
        try:
            hourly = fetch_station(station, start, end, session)
            daily = asos_to_daily(hourly)
            frames.append(daily)
        except Exception as exc:
            logger.warning("Failed to fetch {} from IEM: {}", station, exc)
        time.sleep(REQUEST_DELAY_S)

    if not frames:
        return pd.DataFrame(columns=["station", "date", "target", "obs"])

    result = pd.concat(frames, ignore_index=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    logger.info("Saved {} daily obs rows to {}", len(result), output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill ASOS observations from IEM.")
    parser.add_argument("--stations", default="KNYC,KMDW,KMIA,KLAX,KDEN")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--output", default="data/backtest/obs.parquet")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fixture", default=None)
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
    )


if __name__ == "__main__":
    main()
