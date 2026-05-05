"""Open-Meteo microclimate covariate backfill for Stage 2 EMOS.

Downloads hourly Open-Meteo variables required by each overlap-city feature
module (KNYC / KMDW / KMIA / KLAX / KDEN), aggregates them to **daily**
per-station values in the station's local timezone, and writes a partitioned
parquet tree consumed by ``scripts/backtest/run_backtest.py`` at Stage 2.

Data source
-----------
The ``historical-forecast`` Open-Meteo API
(``customer-historical-forecast-api.open-meteo.com/v1/forecast``) — the
same provider used by ``backfill_ensembles.py --provider historical-forecast``
(PR #30 / a3c832c). Pro-tier auth via ``apikey=${OPEN_METEO_API_KEY}``; host
selection is routed through ``kalshibot4.shared.ingestion.openmeteo_hosts``.

Model defaults to ``gfs_seamless`` because it exposes every pressure-level
variable KLAX / KDEN need (850/700/925 hPa winds, RH, temperature) and is
covered by the Pro subscription at no extra cost.

Aggregation policy (documented per variable)
--------------------------------------------
Obs are daily tmax / tmin in the station's **local** tz, so features must be
daily aggregates in that tz (Open-Meteo's ``timezone=auto`` yields local time
in ``hourly.time`` directly). Policy per variable family:

* **Temperature** (``temperature_2m``, ``temperature_850hpa``,
  ``temperature_700hpa``, ``dew_point_2m``, ``soil_temperature_0cm``)
  → **daily mean**. Captures the day's thermal regime; predicting either
  tmax or tmin wants the background state, not an extremum.
* **Wind speed** (``wind_speed_10m``, ``wind_speed_850hpa``,
  ``wind_speed_925hpa``, ``wind_speed_700hpa``) → **daily mean**.
* **Wind direction** (``wind_direction_*``) → **circular mean** via
  ``atan2(<sin θ>, <cos θ>)``, mapped back to [0, 360).
* **Relative humidity** (``relative_humidity_2m``,
  ``relative_humidity_850hpa``) → **daily mean**.
* **Cloud cover** (``cloud_cover``, ``cloud_cover_low``) → **daily mean**.
* **Shortwave radiation** (``shortwave_radiation``) → **daily mean**.
* **CAPE** (``cape``) → **daily max** (CAPE is a peak-of-day convective
  instability metric; the mean would wash out triggering potential).
* **Precipitation** (``precipitation``) → **daily sum** (mm over 24 h).
* **Boundary-layer height** (``boundary_layer_height``) → **daily max**
  (the mid-afternoon peak mixing height is what matters for KDEN lapse).

Output layout
-------------
``data/backtest/full_1yr/microclimate/station={ICAO}/year={YYYY}/month={MM}/data.parquet``
one row per local calendar day. Columns: ``date`` (YYYY-MM-DD, local tz),
``station``, ``source`` (``OPEN_METEO_HISTORICAL_FORECAST_<model>``), and one
column per raw Open-Meteo variable (named exactly as in the station
feature module's ``FEATURES`` list — downstream consumers look them up by
those keys).

Usage
-----
::

    python scripts/backtest/backfill_microclimate.py \\
        --stations KNYC,KMIA \\
        --start 2024-08-01 --end 2024-08-03 \\
        --output-root data/backtest/full_1yr/microclimate

    # Offline / fixture-driven (no network)
    python scripts/backtest/backfill_microclimate.py \\
        --offline --fixture tests/backtest/fixtures/microclimate/tiny.json \\
        --stations KNYC --start 2024-08-01 --end 2024-08-02 \\
        --output-root /tmp/mc

Notes
-----
* Per-station variable lists are sourced from the feature modules' ``FEATURES``
  list so this script stays in sync with ``src/kalshibot4/shared/calibration/
  v2/features/`` without duplicating the catalogue.
* The actual backfill run is deferred to the main agent; this module only
  ships the code + tests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests  # type: ignore[import-untyped]
from loguru import logger

try:
    import dotenv

    _ENV_PATH = Path(".env.local")
    if _ENV_PATH.exists():
        dotenv.load_dotenv(_ENV_PATH)
except Exception:  # pragma: no cover
    pass

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from kalshibot4.shared.calibration.v2.features import (  # noqa: E402
    OVERLAP_CITIES,
    get_open_meteo_variables,
)
from kalshibot4.shared.ingestion.openmeteo_hosts import (  # noqa: E402
    get_openmeteo_host,
)
from scripts.backtest.backfill_ensembles import STATION_COORDS  # noqa: E402

DEFAULT_MODEL = "gfs_seamless"
REQUEST_DELAY_S = 0.5
TIMEOUT_S = 60
RETRY_BACKOFFS_S: tuple[int, ...] = (10, 30, 60, 120, 240)
MAX_ATTEMPTS = 5

# ---------------------------------------------------------------------------
# FIX-STAGE2-MICRO-V2 (2026-05-04): per-station UTC hour slices
# ---------------------------------------------------------------------------
#
# The previous schema persisted only daily means/circular-means/etc. — that
# loses the time-of-day signal that gates microclimate features (e.g. KMDW
# lake-breeze fires only at 18–21 UTC). We now ALSO emit ``{var}_h{HH}``
# columns sampled at the listed UTC hours for each station, alongside the
# original daily aggregates (which stay for backwards compat).
#
# Hour selection:
#   * h19 — mid-afternoon UTC (~1–3 PM local for US continental cities);
#     dominant signal for daily-MAX (afternoon peak temperature).
#   * h21 — late afternoon UTC (~2–3 PM Mountain / 1 PM Pacific); preferred
#     for KDEN downslope and KLAX marine-layer state when the afternoon
#     peak is later than 19 UTC.
#   * h09 — pre-dawn UTC (~3–5 AM Eastern, 1–3 AM Pacific); dominant
#     signal for daily-MIN (overnight low). Captures inversion strength
#     and synoptic flow before the boundary layer wakes.
#
# Variables sampled at hours: only those that the feature modules actually
# consume in time-gated derived features. Daily-mean variables (e.g.
# temperature) keep their daily aggregate as the primary signal but ALSO
# get hour slices so the harness can choose either.
_STATION_HOUR_SLICES: dict[str, list[int]] = {
    "KMDW": [9, 19],     # lake breeze fires at 19 UTC; min uses 09
    "KDEN": [9, 21],     # downslope peaks at 21 UTC (~3 PM MDT)
    "KLAX": [9, 21],     # marine layer reads at 21 UTC (~1 PM PDT)
    "KMIA": [9, 19],     # afternoon convection at 19 UTC (~3 PM EDT)
    "KNYC": [9, 19],     # afternoon thermal peak at 19 UTC (~3 PM EDT)
}


# ---------------------------------------------------------------------------
# Aggregation policy
# ---------------------------------------------------------------------------

# Pattern-based dispatch so new variables in the same family aggregate
# correctly without touching this table. See module docstring for rationale.
_AGG_MEAN: tuple[str, ...] = (
    "temperature_2m",
    "temperature_850hpa",
    "temperature_700hpa",
    "temperature_925hpa",
    "dew_point_2m",
    "soil_temperature_0cm",
    "wind_speed_10m",
    "wind_speed_850hpa",
    "wind_speed_700hpa",
    "wind_speed_925hpa",
    "relative_humidity_2m",
    "relative_humidity_850hpa",
    "cloud_cover",
    "cloud_cover_low",
    "shortwave_radiation",
)
_AGG_CIRC_MEAN: tuple[str, ...] = (
    "wind_direction_10m",
    "wind_direction_850hpa",
    "wind_direction_700hpa",
    "wind_direction_925hpa",
)
_AGG_SUM: tuple[str, ...] = ("precipitation",)
_AGG_MAX: tuple[str, ...] = ("cape", "boundary_layer_height")


def aggregation_policy(variable: str) -> str:
    """Return one of ``mean``, ``circular_mean``, ``sum``, ``max`` for a var.

    Unknown variables default to ``mean`` with a warning — safe for additional
    thermodynamic / dimensionless quantities but may be wrong for a direction
    or rate. Add explicit entries above when new variables are introduced.
    """
    if variable in _AGG_MEAN:
        return "mean"
    if variable in _AGG_CIRC_MEAN:
        return "circular_mean"
    if variable in _AGG_SUM:
        return "sum"
    if variable in _AGG_MAX:
        return "max"
    logger.warning(
        "No aggregation policy for {!r}; defaulting to daily mean.", variable
    )
    return "mean"


def circular_mean_deg(values: np.ndarray) -> float:
    """Circular mean of wind directions in degrees, in [0, 360).

    Returns ``NaN`` if every value is NaN. Uses atan2 of the mean sine and
    mean cosine (Fisher 1993, §2.2).
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan")
    theta = np.deg2rad(arr)
    sin_mean = float(np.mean(np.sin(theta)))
    cos_mean = float(np.mean(np.cos(theta)))
    angle = float(np.degrees(np.arctan2(sin_mean, cos_mean)))
    return angle % 360.0


def aggregate_hourly_to_daily(
    hourly_df: pd.DataFrame,
    variables: list[str],
) -> pd.DataFrame:
    """Reduce a local-tz hourly frame to one row per calendar day.

    Args:
        hourly_df: DataFrame indexed by local-tz hourly timestamps with one
            column per Open-Meteo variable.
        variables: Subset of columns to aggregate (policies looked up by name).

    Returns:
        DataFrame indexed by date (``pd.Timestamp`` at midnight, naive local
        tz) with one column per variable.
    """
    if hourly_df.empty:
        return pd.DataFrame(columns=variables)

    out: dict[str, pd.Series] = {}
    for var in variables:
        if var not in hourly_df.columns:
            logger.warning("Variable {} missing from payload; skipping.", var)
            continue
        policy = aggregation_policy(var)
        col = hourly_df[var]
        if policy == "mean":
            out[var] = col.resample("D").mean()
        elif policy == "sum":
            out[var] = col.resample("D").sum(min_count=1)
        elif policy == "max":
            out[var] = col.resample("D").max()
        elif policy == "circular_mean":
            out[var] = col.resample("D").apply(
                lambda s: circular_mean_deg(s.to_numpy())
            )
        else:
            raise ValueError(f"Unknown aggregation policy {policy!r}")
    daily = pd.DataFrame(out)
    daily.index.name = "date"
    return daily


# ---------------------------------------------------------------------------
# HTTP plumbing (mirrors backfill_ensembles patterns but for non-ensemble vars)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Open-Meteo pressure-level name casing
# ---------------------------------------------------------------------------

# Our feature modules use lowercase ``hpa`` suffixes (``wind_speed_850hpa``)
# as the canonical internal name. The Open-Meteo Historical-Forecast API
# rejects those with HTTP 400 and requires the capitalised ``hPa`` form
# (``wind_speed_850hPa``). We translate on the wire and translate back on
# response parsing so parquet columns match the internal convention.


# Some canonical internal variable names do not exist verbatim in the
# Open-Meteo Historical-Forecast API for the ``gfs_seamless`` model. For those
# we alias to the closest populated API variable. The translation happens ONLY
# in the backfill script; internal canonical names (used by feature modules)
# are unchanged.
#
# Example: our canonical ``soil_temperature_0cm`` returns 200 OK with all
# nulls from GFS-seamless, whereas ``soil_temperature_0_to_10cm`` returns
# populated values. We request the populated variant and rename the response
# column back to the canonical name.
_OPEN_METEO_ALIASES: dict[str, str] = {
    "soil_temperature_0cm": "soil_temperature_0_to_10cm",
}
_OPEN_METEO_ALIASES_INVERSE: dict[str, str] = {
    v: k for k, v in _OPEN_METEO_ALIASES.items()
}


def _to_open_meteo_name(variable: str) -> str:
    """Translate internal names to Open-Meteo request names.

    Applies two transforms in order:

    1. Explicit aliases for variables whose canonical name differs from the
       populated API variable (e.g. ``soil_temperature_0cm`` →
       ``soil_temperature_0_to_10cm``).
    2. ``*_<level>hpa`` → ``*_<level>hPa`` casing fix for pressure-level vars.
    """
    aliased = _OPEN_METEO_ALIASES.get(variable, variable)
    if "hpa" in aliased and "hPa" not in aliased:
        return aliased.replace("hpa", "hPa")
    return aliased


def _from_open_meteo_name(variable: str) -> str:
    """Inverse of :func:`_to_open_meteo_name` for response parsing."""
    if "hPa" in variable:
        variable = variable.replace("hPa", "hpa")
    return _OPEN_METEO_ALIASES_INVERSE.get(variable, variable)


def build_request_params(
    lat: float,
    lon: float,
    start: str,
    end: str,
    model: str,
    variables: list[str],
    api_key: str | None = None,
) -> dict[str, Any]:
    """Build Open-Meteo Historical-Forecast request params for microclimate.

    Internal pressure-level variable names (``*_850hpa``) are translated to
    the Open-Meteo required casing (``*_850hPa``) on the wire.
    """
    api_variables = [_to_open_meteo_name(v) for v in variables]
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(api_variables),
        "models": model,
        "start_date": start,
        "end_date": end,
        "timezone": "auto",
        "windspeed_unit": "ms",
        "precipitation_unit": "mm",
        "temperature_unit": "celsius",
    }
    if api_key:
        params["apikey"] = api_key
    return params


def fetch_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    timeout: int = TIMEOUT_S,
    max_attempts: int = MAX_ATTEMPTS,
    backoffs_s: tuple[int, ...] = RETRY_BACKOFFS_S,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any] | None:
    """GET ``url`` with retries on 429 / 5xx. Returns parsed JSON or None."""
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            logger.warning("Open-Meteo request error (attempt {}): {}", attempt, exc)
            if attempt >= max_attempts:
                return None
            sleep_fn(backoffs_s[min(attempt - 1, len(backoffs_s) - 1)])
            continue

        if resp.status_code == 200:
            try:
                parsed = resp.json()
            except ValueError as exc:
                logger.warning("Open-Meteo JSON decode failed: {}", exc)
                return None
            return parsed if isinstance(parsed, dict) else None
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            if attempt >= max_attempts:
                logger.warning(
                    "Giving up after {} attempts (last status {}).",
                    attempt,
                    resp.status_code,
                )
                return None
            sleep_fn(backoffs_s[min(attempt - 1, len(backoffs_s) - 1)])
            continue
        logger.warning(
            "Open-Meteo non-retriable status {}: {}",
            resp.status_code,
            resp.text[:200],
        )
        return None
    return None


def payload_to_hourly_frame(payload: dict[str, Any], variables: list[str]) -> pd.DataFrame:
    """Extract an hourly DataFrame with a DatetimeIndex from a payload.

    The Historical Forecast API returns ``hourly.time`` as ISO strings in the
    station's local tz (because we requested ``timezone=auto``). We parse them
    as naive timestamps so resample("D") groups on **local** calendar days.

    FIX-STAGE2-MICRO-V2 (2026-05-04): also stamp the frame's ``attrs`` with
    ``utc_offset_seconds`` from the payload so callers can derive a UTC
    timestamp without re-parsing the response. We deliberately keep the
    DataFrame's index in **local naive** time (existing daily aggregation
    relies on ``resample("D")`` matching the station's local calendar day)
    and let downstream code shift to UTC for hour slicing.
    """
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame(columns=variables)
    idx = pd.to_datetime(times)
    # Open-Meteo echoes the requested casing (``*_850hPa``). Look up each
    # internal name under both spellings so old fixtures using the lowercase
    # form keep working in tests.
    cols = {}
    for var in variables:
        api_name = _to_open_meteo_name(var)
        values = hourly.get(api_name)
        if values is None:
            values = hourly.get(var)
        if values is None:
            values = [np.nan] * len(times)
        cols[var] = values
    df = pd.DataFrame(cols, index=idx)
    df.index.name = "valid_time_local"
    # FIX-STAGE2-MICRO-V2: persist tz offset for UTC hour slicing.
    df.attrs["utc_offset_seconds"] = int(payload.get("utc_offset_seconds") or 0)
    return df


def extract_hour_slices(
    hourly_local_df: pd.DataFrame,
    variables: list[str],
    hours_utc: list[int],
) -> pd.DataFrame:
    """Extract hour-of-day slices from an hourly local-tz frame.

    FIX-STAGE2-MICRO-V2 (2026-05-04). Returns one row per local calendar
    day with columns ``{var}_h{HH}`` for each (variable, UTC hour) pair.
    The output index is the local calendar date (matching the daily
    aggregate index from ``aggregate_hourly_to_daily``) so the two
    frames can be joined directly.

    Args:
        hourly_local_df: Local-tz hourly frame from ``payload_to_hourly_frame``
            (its ``attrs["utc_offset_seconds"]`` is required).
        variables: Internal canonical variable names to slice.
        hours_utc: UTC hours (0–23) at which to sample.

    Returns:
        DataFrame indexed by ``date`` (naive midnight local) with one
        column per (variable, hour) pair, named ``{var}_h{HH}``. Empty
        if the input frame is empty or attrs are missing.
    """
    if hourly_local_df.empty or not hours_utc or not variables:
        return pd.DataFrame()
    offset_s = int(hourly_local_df.attrs.get("utc_offset_seconds", 0))
    # local_naive + (-offset_s) = UTC. Build a UTC-indexed view.
    utc_idx = hourly_local_df.index - pd.to_timedelta(offset_s, unit="s")
    utc_view = hourly_local_df.copy()
    utc_view.index = utc_idx
    utc_view.index.name = "valid_time_utc"

    out_frames: list[pd.DataFrame] = []
    for hour in hours_utc:
        # Pick rows whose UTC hour matches; the local calendar day each one
        # falls into is what we want as the join key.
        mask = utc_view.index.hour == int(hour)
        if not mask.any():
            continue
        sub = utc_view.loc[mask, [v for v in variables if v in utc_view.columns]]
        # Recover the local calendar day for each selected UTC timestamp.
        local_days = (sub.index + pd.to_timedelta(offset_s, unit="s")).normalize()
        sub = sub.copy()
        sub.index = local_days
        sub.index.name = "date"
        # Some local days may have multiple matches if DST shifts; take first.
        sub = sub[~sub.index.duplicated(keep="first")]
        sub = sub.rename(columns={v: f"{v}_h{int(hour):02d}" for v in sub.columns})
        out_frames.append(sub)

    if not out_frames:
        return pd.DataFrame()
    joined = out_frames[0]
    for nxt in out_frames[1:]:
        joined = joined.join(nxt, how="outer")
    return joined


# ---------------------------------------------------------------------------
# Station-level fetch + write
# ---------------------------------------------------------------------------


def fetch_station_microclimate(
    station: str,
    start: str,
    end: str,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch daily-aggregated microclimate variables for one station.

    Returns a DataFrame with columns [``date``, ``station``, ``source``,
    <variables...>]. Empty DataFrame if the station has no feature module or
    the fetch fails.
    """
    variables = get_open_meteo_variables(station)
    if not variables:
        logger.info(
            "Station {} has no feature module (seasonal-only); skipping.",
            station,
        )
        return pd.DataFrame()

    if station.upper() not in STATION_COORDS:
        logger.warning("Station {} not in coordinate table; skipping.", station)
        return pd.DataFrame()

    lat, lon = STATION_COORDS[station.upper()]
    sess = session or requests.Session()
    base_url, _ = get_openmeteo_host("historical_forecast", api_key=api_key)
    params = build_request_params(lat, lon, start, end, model, variables, api_key)

    logger.info(
        "Fetching Open-Meteo historical-forecast microclimate for {} "
        "({} → {}, model={}, vars={})",
        station,
        start,
        end,
        model,
        len(variables),
    )
    payload = fetch_with_retry(sess, base_url, params)
    if payload is None:
        logger.warning("No payload returned for {}; empty frame.", station)
        return pd.DataFrame()

    hourly = payload_to_hourly_frame(payload, variables)
    daily = aggregate_hourly_to_daily(hourly, variables)
    if daily.empty:
        return pd.DataFrame()

    # FIX-STAGE2-MICRO-V2 (2026-05-04): join per-station UTC hour slices.
    hour_slices = _STATION_HOUR_SLICES.get(station.upper(), [])
    hour_cols: list[str] = []
    if hour_slices:
        sliced = extract_hour_slices(hourly, variables, hour_slices)
        if not sliced.empty:
            daily = daily.join(sliced, how="left")
            hour_cols = list(sliced.columns)

    daily = daily.reset_index()
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    daily["station"] = station.upper()
    daily["source"] = f"OPEN_METEO_HISTORICAL_FORECAST_{model}"
    ordered_cols = ["date", "station", "source", *variables, *hour_cols]
    return daily[ordered_cols]


def write_partitioned(df: pd.DataFrame, output_root: Path) -> list[Path]:
    """Write rows partitioned by station / year / month. Returns written paths."""
    if df.empty:
        return []
    parsed_dates = pd.to_datetime(df["date"])
    df = df.assign(
        _year=parsed_dates.dt.year.astype(int),
        _month=parsed_dates.dt.month.astype(int),
    )
    written: list[Path] = []
    for (station, year, month), group in df.groupby(
        ["station", "_year", "_month"], sort=True
    ):
        out_dir = (
            output_root
            / f"station={station}"
            / f"year={int(year):04d}"
            / f"month={int(month):02d}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "data.parquet"
        group.drop(columns=["_year", "_month"]).to_parquet(out_path, index=False)
        written.append(out_path)
    return written


# ---------------------------------------------------------------------------
# Offline fixture loader (test-only path; no network)
# ---------------------------------------------------------------------------


def load_fixture(fixture_path: Path) -> dict[str, dict[str, Any]]:
    """Load a JSON fixture mapping ``station -> open_meteo_payload_dict``.

    Used in tests to exercise the aggregation + write path without network I/O.
    """
    with fixture_path.open() as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Fixture {fixture_path} must be a JSON object")
    return data


# ---------------------------------------------------------------------------
# Orchestration / CLI
# ---------------------------------------------------------------------------


def backfill_microclimate(
    stations: list[str],
    start: str,
    end: str,
    output_root: Path,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    fixture_payloads: dict[str, dict[str, Any]] | None = None,
    session: requests.Session | None = None,
    sleep_fn: Any = time.sleep,
) -> dict[str, pd.DataFrame]:
    """Backfill microclimate covariates for the given stations.

    Returns a dict mapping ``station -> daily frame`` for inspection in tests.
    """
    results: dict[str, pd.DataFrame] = {}
    for station in stations:
        icao = station.upper()
        if icao.lower() not in OVERLAP_CITIES:
            logger.info(
                "{} not in OVERLAP_CITIES ({}); skipping.",
                icao,
                ",".join(OVERLAP_CITIES),
            )
            continue

        if fixture_payloads is not None:
            payload = fixture_payloads.get(icao) or fixture_payloads.get(station)
            if payload is None:
                logger.warning("No fixture payload for {}; skipping.", icao)
                continue
            variables = get_open_meteo_variables(icao)
            hourly = payload_to_hourly_frame(payload, variables)
            daily = aggregate_hourly_to_daily(hourly, variables)
            if daily.empty:
                continue
            # FIX-STAGE2-MICRO-V2: join hour slices in the fixture path too
            # so unit tests exercise the same schema as live fetches.
            hour_slices = _STATION_HOUR_SLICES.get(icao, [])
            hour_cols: list[str] = []
            if hour_slices:
                sliced = extract_hour_slices(hourly, variables, hour_slices)
                if not sliced.empty:
                    daily = daily.join(sliced, how="left")
                    hour_cols = list(sliced.columns)
            daily = daily.reset_index()
            daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
            daily["station"] = icao
            daily["source"] = f"OPEN_METEO_HISTORICAL_FORECAST_{model}_FIXTURE"
            ordered_cols = ["date", "station", "source", *variables, *hour_cols]
            daily = daily[ordered_cols]
        else:
            daily = fetch_station_microclimate(
                icao, start, end, model=model, api_key=api_key, session=session
            )
            sleep_fn(REQUEST_DELAY_S)

        if daily.empty:
            continue
        write_partitioned(daily, output_root)
        results[icao] = daily
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill daily Open-Meteo microclimate covariates for Stage 2 "
            "EMOS (overlap cities KNYC/KMDW/KMIA/KLAX/KDEN)."
        )
    )
    parser.add_argument(
        "--stations",
        default=",".join(s.upper() for s in OVERLAP_CITIES),
        help="Comma-separated ICAO ids (default: all overlap cities).",
    )
    parser.add_argument("--start", required=True, help="Inclusive start date YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="Inclusive end date YYYY-MM-DD")
    parser.add_argument(
        "--output-root",
        default="data/backtest/full_1yr/microclimate",
        help="Root directory for the partitioned parquet tree.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--fixture",
        default=None,
        help="JSON fixture {station: open_meteo_payload}; --offline only.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    fixture_payloads: dict[str, dict[str, Any]] | None = None
    if args.offline:
        if not args.fixture:
            parser.error("--offline requires --fixture")
        fixture_payloads = load_fixture(Path(args.fixture))

    api_key = os.environ.get("OPEN_METEO_API_KEY") or None
    backfill_microclimate(
        stations=stations,
        start=args.start,
        end=args.end,
        output_root=output_root,
        model=args.model,
        api_key=api_key,
        fixture_payloads=fixture_payloads,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
