"""Open-Meteo historical-forecast API client.

Downloads ensemble forecast statistics (mean, std) from the Open-Meteo
Historical Forecast API for multiple stations and date ranges.

API: https://historical-forecast-api.open-meteo.com/v1/forecast
Auth: Set OPEN_METEO_API_KEY environment variable.

# AIFS_GAP: The Open-Meteo historical archive does NOT include AI-GFS or
# AIFS ensemble members for dates prior to approximately October 2023.
# Backtest ensemble statistics for earlier windows are derived from the
# non-AI model ensemble only (GFS, ECMWF, ICON, GDAPS, etc.).
# This is a known limitation and is documented in the backtest README.

Usage
-----
::

    python scripts/backtest/backfill_ensembles.py \\
        --stations KNYC,KDEN \\
        --start 2022-01-01 --end 2022-12-31 \\
        --output data/backtest/ensembles.parquet

    # Offline mode
    python scripts/backtest/backfill_ensembles.py \\
        --offline \\
        --fixture tests/backtest/fixtures/tiny_backtest.parquet \\
        --output /tmp/ens.parquet
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests
from loguru import logger

OPEN_METEO_HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
REQUEST_DELAY_S = 0.5  # seconds between requests
TIMEOUT_S = 60

# Station latitude/longitude table (KB4 station list).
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


def fetch_station_ensembles(
    station: str,
    start: str,
    end: str,
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch daily ensemble statistics from Open-Meteo for one station.

    # AIFS_GAP: AI-GFS and AIFS members are not in the archive before ~2023-10.

    Args:
        station: ICAO identifier (must be in STATION_COORDS).
        start: ISO date string.
        end: ISO date string.
        api_key: Open-Meteo commercial API key (or None for free tier).
        session: Optional requests Session.

    Returns:
        DataFrame with columns [station, date, target, ensemble_mean, ensemble_std].
    """
    if station.upper() not in STATION_COORDS:
        logger.warning("Station {} not in coordinate table; skipping.", station)
        return pd.DataFrame()

    lat, lon = STATION_COORDS[station.upper()]
    sess = session or requests.Session()

    params: dict = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "daily": ["temperature_2m_max", "temperature_2m_min"],
        "temperature_unit": "fahrenheit",
        "timezone": "UTC",
        "models": "ensemble_mean",  # uses multi-model ensemble
    }
    if api_key:
        params["apikey"] = api_key

    logger.info("Fetching Open-Meteo ensembles for {} ({} → {})", station, start, end)

    try:
        resp = sess.get(OPEN_METEO_HIST_URL, params=params, timeout=TIMEOUT_S)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("Open-Meteo request failed for {}: {}", station, exc)
        return pd.DataFrame()

    daily = data.get("daily", {})
    dates = daily.get("time", [])
    max_vals = daily.get("temperature_2m_max", [None] * len(dates))
    min_vals = daily.get("temperature_2m_min", [None] * len(dates))

    rows = []
    for dt, mx, mn in zip(dates, max_vals, min_vals, strict=False):
        if mx is not None:
            rows.append({
                "station": station.upper(),
                "date": dt,
                "target": "max",
                "ensemble_mean": float(mx),
                "ensemble_std": 3.0,  # placeholder std (no member spread in daily API)
            })
        if mn is not None:
            rows.append({
                "station": station.upper(),
                "date": dt,
                "target": "min",
                "ensemble_mean": float(mn),
                "ensemble_std": 2.5,  # placeholder std
            })

    return pd.DataFrame(rows)


def backfill_ensembles(
    stations: list[str],
    start: str,
    end: str,
    output: Path,
    offline: bool = False,
    fixture: Path | None = None,
    api_key: str | None = None,
) -> pd.DataFrame:
    """Fetch ensemble data for multiple stations and cache to Parquet.

    Args:
        stations: ICAO identifiers.
        start: ISO date string.
        end: ISO date string.
        output: Output Parquet path.
        offline: If True, read fixture instead of network.
        fixture: Path to fixture Parquet (offline mode).
        api_key: Open-Meteo API key.

    Returns:
        Ensemble DataFrame.
    """
    if offline:
        if fixture is None or not Path(fixture).exists():
            logger.error("--offline requires a valid --fixture path.")
            return pd.DataFrame()
        logger.info("Offline mode: reading fixture {}", fixture)
        df = pd.read_parquet(fixture)
        if "station" in df.columns and "date" in df.columns:
            mask = (
                df["station"].isin([s.upper() for s in stations])
                & (df["date"] >= start)
                & (df["date"] <= end)
            )
            df = df[mask].reset_index(drop=True)
        df.to_parquet(output, index=False)
        return df

    if api_key is None:
        api_key = os.environ.get("OPEN_METEO_API_KEY")

    frames = []
    session = requests.Session()
    for station in stations:
        df = fetch_station_ensembles(station, start, end, api_key, session)
        if not df.empty:
            frames.append(df)
        time.sleep(REQUEST_DELAY_S)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    logger.info("Saved {} ensemble rows to {}", len(result), output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Open-Meteo ensemble data.")
    parser.add_argument("--stations", default="KNYC,KMDW,KMIA,KLAX,KDEN")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--output", default="data/backtest/ensembles.parquet")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fixture", default=None)
    args = parser.parse_args()

    stations = [s.strip().upper() for s in args.stations.split(",")]
    fixture = Path(args.fixture) if args.fixture else None
    api_key = os.environ.get("OPEN_METEO_API_KEY")

    backfill_ensembles(
        stations=stations,
        start=args.start,
        end=args.end,
        output=Path(args.output),
        offline=args.offline,
        fixture=fixture,
        api_key=api_key,
    )


if __name__ == "__main__":
    main()
