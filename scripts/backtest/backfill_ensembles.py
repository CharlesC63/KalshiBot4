"""Open-Meteo ensemble API client.

Downloads per-member hourly 2-m temperature from the Open-Meteo
**Ensemble API** (https://ensemble-api.open-meteo.com/v1/ensemble)
and reduces member series client-side into daily (station, target)
``ensemble_mean`` / ``ensemble_std`` rows consumed by
``scripts/backtest/run_backtest.py``.

Why client-side reduction?
--------------------------
Open-Meteo does **not** accept ``ensemble_mean`` as a model id — every
such request returns HTTP 400. The only way to obtain an "ensemble
mean" is to request a real model (e.g. ``gfs_seamless``) which yields
``temperature_2m_memberNN`` columns, then reduce across members in the
client. See issue #30.

API: https://ensemble-api.open-meteo.com/v1/ensemble
Auth: Set OPEN_METEO_API_KEY (commercial tier; the free tier does not
require it). The literal value is loaded from ``.env.local`` and must
never be logged or committed.

# AIFS_GAP: The Open-Meteo archive does NOT include AI-GFS or AIFS
# members for dates prior to approximately October 2023. Backtest
# ensemble statistics for earlier windows are derived from classical
# NWP ensembles only (GFS, ECMWF, ICON, GEM, BOM ACCESS). Documented
# in the backtest README.

Usage
-----
::

    # Live (default model gfs_seamless, 31 members)
    python scripts/backtest/backfill_ensembles.py \\
        --stations KNYC,KDEN \\
        --start 2024-08-01 --end 2024-08-02 \\
        --output data/backtest/ensembles.parquet

    # Multiple models, concatenated before reduction
    python scripts/backtest/backfill_ensembles.py \\
        --stations KNYC \\
        --models gfs_seamless,icon_seamless \\
        --start 2024-08-01 --end 2024-08-02 \\
        --output /tmp/ens.parquet

    # Offline (reads pre-built fixture, no network)
    python scripts/backtest/backfill_ensembles.py \\
        --offline \\
        --fixture tests/backtest/fixtures/ensembles/tiny_response.json \\
        --stations KNYC \\
        --start 2024-08-01 --end 2024-08-02 \\
        --output /tmp/ens.parquet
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

# Load .env.local if present (never log values).
try:
    import dotenv

    _ENV_PATH = Path(".env.local")
    if _ENV_PATH.exists():
        dotenv.load_dotenv(_ENV_PATH)
except Exception:  # pragma: no cover — dotenv is a soft dep for live runs only
    pass


# Routed through the shared host-selector module so that when
# ``OPEN_METEO_API_KEY`` is set, the Pro per-API subdomain
# (``customer-ensemble-api.open-meteo.com``) is used instead of the free
# host. See PR #40 catalog §1.4 / §5.1 and
# ``src/kalshibot4/shared/ingestion/openmeteo_hosts.py``.
#
# We keep the module-level ``OPEN_METEO_ENSEMBLE_URL`` constant bound to
# the *free* host for backward compatibility with existing imports
# (tests/backtest/test_backfill_ensembles.py) and to preserve its
# historical meaning: "the default endpoint when no key is set". The
# actual URL used at request time is resolved via ``get_openmeteo_host``.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from kalshibot4.shared.ingestion.openmeteo_hosts import (  # noqa: E402
    get_openmeteo_host,
)

OPEN_METEO_ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
REQUEST_DELAY_S = 0.5  # seconds between requests
TIMEOUT_S = 60
DEFAULT_MODEL = "gfs_seamless"

# Retry policy for 429 / 5xx.
RETRY_BACKOFFS_S: tuple[int, ...] = (10, 30, 60, 120, 240)
MAX_ATTEMPTS = 5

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


# ---------------------------------------------------------------------------
# URL / request construction
# ---------------------------------------------------------------------------


def build_request_params(
    lat: float,
    lon: float,
    start: str,
    end: str,
    model: str,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Build Open-Meteo ensemble request parameters for one model.

    Returns a dict (not a URL) so ``requests`` can encode safely and the
    api key never appears in log strings.
    """
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m",
        "models": model,
        "start_date": start,
        "end_date": end,
        "timezone": "auto",
        "temperature_unit": "fahrenheit",
    }
    if api_key:
        params["apikey"] = api_key
    return params


# ---------------------------------------------------------------------------
# Member extraction + reduction
# ---------------------------------------------------------------------------


def extract_member_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Return a DataFrame with index=time and one column per member.

    The Open-Meteo ensemble API returns ``hourly.temperature_2m`` for the
    control run plus ``hourly.temperature_2m_memberNN`` for each
    perturbed member. We treat them all as members.

    An empty DataFrame is returned if the payload is missing the expected
    hourly block.
    """
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame()

    member_cols = {
        k: v
        for k, v in hourly.items()
        if k == "temperature_2m" or k.startswith("temperature_2m_member")
    }
    if not member_cols:
        return pd.DataFrame()

    df = pd.DataFrame(member_cols, index=pd.to_datetime(times))
    df.index.name = "valid_time"
    return df


def reduce_members_to_daily(
    members_by_station: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Reduce per-member hourly frames into daily (station, target) rows.

    For each station we compute, for every local calendar day, each
    member's daily max and daily min of ``temperature_2m``. The ensemble
    statistics are the mean and sample standard deviation across
    members of those per-member daily extrema.

    Output schema (matches ``run_backtest.py`` expectations):
    ``station, date, target, ensemble_mean, ensemble_std``.
    """
    rows: list[dict[str, Any]] = []
    for station, frame in members_by_station.items():
        if frame.empty:
            continue
        # Per-member daily max and daily min: one row per (date, member).
        daily_max = frame.resample("D").max()
        daily_min = frame.resample("D").min()
        for target, daily in (("max", daily_max), ("min", daily_min)):
            for ts, member_row in daily.iterrows():
                arr = np.asarray(member_row.values, dtype=np.float64)
                arr = arr[~np.isnan(arr)]
                if arr.size == 0:
                    continue
                mean = float(np.mean(arr))
                # Sample std (ddof=1) when we have ≥2 members; else 0.0.
                std = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
                rows.append({
                    "station": station,
                    "date": pd.Timestamp(ts).strftime("%Y-%m-%d"),
                    "target": target,
                    "ensemble_mean": mean,
                    "ensemble_std": std,
                })
    return pd.DataFrame(
        rows,
        columns=["station", "date", "target", "ensemble_mean", "ensemble_std"],
    )


# ---------------------------------------------------------------------------
# HTTP with retry
# ---------------------------------------------------------------------------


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
    last_status: int | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            logger.warning("Open-Meteo request error (attempt {}): {}", attempt, exc)
            if attempt >= max_attempts:
                return None
            sleep_fn(backoffs_s[min(attempt - 1, len(backoffs_s) - 1)])
            continue

        last_status = resp.status_code
        if resp.status_code == 200:
            try:
                parsed = resp.json()
            except ValueError as exc:
                logger.warning("Open-Meteo JSON decode failed: {}", exc)
                return None
            return parsed if isinstance(parsed, dict) else None
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            if attempt >= max_attempts:
                logger.warning("Giving up after {} attempts (last status {}).", attempt, last_status)
                return None
            sleep_fn(backoffs_s[min(attempt - 1, len(backoffs_s) - 1)])
            continue
        # 4xx other than 429 is not retriable.
        logger.warning("Open-Meteo non-retriable status {}: {}", resp.status_code, resp.text[:200])
        return None
    return None


# ---------------------------------------------------------------------------
# Station-level fetch
# ---------------------------------------------------------------------------


def fetch_station_members(
    station: str,
    start: str,
    end: str,
    models: list[str],
    api_key: str | None = None,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch hourly per-member temperatures for one station, across models.

    Returns a DataFrame with one column per member (across all requested
    models, concatenated horizontally with unique names). Empty frame if
    every request failed.
    """
    if station.upper() not in STATION_COORDS:
        logger.warning("Station {} not in coordinate table; skipping.", station)
        return pd.DataFrame()

    lat, lon = STATION_COORDS[station.upper()]
    sess = session or requests.Session()

    # Resolve the Open-Meteo host + auth params from the env/api_key.
    # When ``api_key`` is non-empty this yields the Pro per-API subdomain
    # (customer-ensemble-api.open-meteo.com) and ``{'apikey': key}``;
    # otherwise the free host and an empty params dict.
    ensemble_url, _ensemble_auth = get_openmeteo_host("ensemble", api_key=api_key)

    per_model_frames: list[pd.DataFrame] = []
    for model in models:
        params = build_request_params(lat, lon, start, end, model, api_key)
        logger.info(
            "Fetching Open-Meteo ensemble for {} ({} → {}, model={})",
            station,
            start,
            end,
            model,
        )
        payload = fetch_with_retry(sess, ensemble_url, params)
        if payload is None:
            continue
        frame = extract_member_frame(payload)
        if frame.empty:
            continue
        # Prefix member columns with model id to keep names unique across models.
        frame = frame.rename(columns={c: f"{model}__{c}" for c in frame.columns})
        per_model_frames.append(frame)

    if not per_model_frames:
        return pd.DataFrame()
    # Align on time index; outer join so a short-response model still contributes.
    combined = pd.concat(per_model_frames, axis=1, join="outer")
    return combined


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def checkpoint_path(output_dir: Path, station: str, start: str, end: str) -> Path:
    """Return a per-(station, window) sentinel path inside ``output_dir``."""
    return output_dir / f".checkpoint_{station.upper()}_{start}_{end}.done"


def checkpoint_exists(output_dir: Path, station: str, start: str, end: str) -> bool:
    return checkpoint_path(output_dir, station, start, end).exists()


def write_checkpoint(output_dir: Path, station: str, start: str, end: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path(output_dir, station, start, end).touch()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _load_fixture(fixture: Path, stations: list[str]) -> dict[str, pd.DataFrame]:
    """Load an offline fixture for the requested stations.

    Two fixture shapes are supported:

    1. JSON: ``{station: open_meteo_payload_dict, ...}`` — the preferred
       shape for exercising the member-reduction path.
    2. Parquet: legacy row-level fixture (``station, date, target,
       ensemble_mean, ensemble_std``); returned as-is via a pseudo
       "already reduced" frame (handled by caller).
    """
    suffix = fixture.suffix.lower()
    if suffix == ".json":
        raw = json.loads(fixture.read_text())
        out: dict[str, pd.DataFrame] = {}
        wanted = {s.upper() for s in stations}
        for station, payload in raw.items():
            if station.upper() not in wanted:
                continue
            out[station.upper()] = extract_member_frame(payload)
        return out
    raise ValueError(f"Unsupported fixture suffix {suffix!r}; use .json")


def backfill_ensembles(
    stations: list[str],
    start: str,
    end: str,
    output: Path,
    models: list[str] | None = None,
    offline: bool = False,
    fixture: Path | None = None,
    api_key: str | None = None,
    use_checkpoint: bool = True,
) -> pd.DataFrame:
    """Fetch ensemble data for multiple stations and cache to Parquet.

    Output schema: ``station, date, target, ensemble_mean, ensemble_std``.
    """
    models = models or [DEFAULT_MODEL]

    if offline:
        if fixture is None or not Path(fixture).exists():
            logger.error("--offline requires a valid --fixture path.")
            return pd.DataFrame()
        # Legacy parquet row-fixture: pass through, filtered.
        if Path(fixture).suffix.lower() == ".parquet":
            logger.info("Offline mode (legacy parquet): reading fixture {}", fixture)
            df = pd.read_parquet(fixture)
            if "station" in df.columns and "date" in df.columns:
                mask = (
                    df["station"].isin([s.upper() for s in stations])
                    & (df["date"] >= start)
                    & (df["date"] <= end)
                )
                df = df[mask].reset_index(drop=True)
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(output, index=False)
            return df
        logger.info("Offline mode: reading fixture {}", fixture)
        members_by_station = _load_fixture(Path(fixture), stations)
        result = reduce_members_to_daily(members_by_station)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(output, index=False)
        logger.info("Saved {} ensemble rows to {} (offline)", len(result), output)
        return result

    if api_key is None:
        api_key = os.environ.get("OPEN_METEO_API_KEY")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output.parent

    session = requests.Session()
    live_members_by_station: dict[str, pd.DataFrame] = {}
    for station in stations:
        if use_checkpoint and checkpoint_exists(ckpt_dir, station, start, end):
            logger.info("Checkpoint present for {} {}→{}; skipping.", station, start, end)
            continue
        frame = fetch_station_members(station, start, end, models, api_key, session)
        if not frame.empty:
            live_members_by_station[station.upper()] = frame
            if use_checkpoint:
                write_checkpoint(ckpt_dir, station, start, end)
        time.sleep(REQUEST_DELAY_S)

    if not live_members_by_station:
        return pd.DataFrame()

    result = reduce_members_to_daily(live_members_by_station)
    result.to_parquet(output, index=False)
    logger.info("Saved {} ensemble rows to {}", len(result), output)
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backfill Open-Meteo ensemble data.")
    parser.add_argument("--stations", default="KNYC,KMDW,KMIA,KLAX,KDEN")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument(
        "--models",
        default=DEFAULT_MODEL,
        help=(
            "Comma-separated Open-Meteo ensemble model ids "
            "(e.g. gfs_seamless,icon_seamless,ecmwf_ifs025). "
            f"Default: {DEFAULT_MODEL}."
        ),
    )
    parser.add_argument("--output", default="data/backtest/ensembles.parquet")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fixture", default=None)
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable per-(station, window) checkpoint skip.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    stations = [s.strip().upper() for s in args.stations.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    fixture = Path(args.fixture) if args.fixture else None
    api_key = os.environ.get("OPEN_METEO_API_KEY")

    backfill_ensembles(
        stations=stations,
        start=args.start,
        end=args.end,
        output=Path(args.output),
        models=models,
        offline=args.offline,
        fixture=fixture,
        api_key=api_key,
        use_checkpoint=not args.no_checkpoint,
    )


if __name__ == "__main__":
    main()
