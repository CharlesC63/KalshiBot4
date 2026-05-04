"""Agent 1 — ensemble fetching orchestrator.

For every configured station this module:
  1. Fetches the Open-Meteo Pro grand ensemble (GFS + IFS + AIFS + HRRR + NBM).
  2. Computes the grand-ensemble PDF for both `max` and `min` per forecast day.
  3. Returns a `dict[(station, target, valid_date), EnsemblePercentiles]`.

`fetch_ensemble` from `shared.ingestion.ensemble` is sync (the Open-Meteo SDK
is blocking). We parallelize per-station in a thread pool so the 15-station
cycle finishes inside `INGESTION_INTERVAL_SEC=300`. Per-model failures inside
`fetch_ensemble` are already caught there — we also tolerate whole-station
failures here (log + skip).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
from loguru import logger

from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.ingestion.ensemble import (
    EnsembleData,
    GrandEnsemblePDF,
    compute_grand_ensemble_pdf,
    fetch_ensemble,
)
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_FETCH_TOTAL,
    record_error,
)
from kalshibot4.shared.models import EnsemblePercentiles

TARGETS: tuple[str, ...] = ("max", "min")


@dataclass(frozen=True)
class EnsembleKey:
    """Tuple-like key with explicit field names."""

    station: str
    target: str  # "max" | "min"
    valid_date: str  # ISO date


def _station_coords(station_icao: str) -> tuple[float, float] | None:
    stations = load_stations()
    entry = stations.get(station_icao)
    if not entry:
        return None
    return float(entry["lat"]), float(entry["lon"])


def _pdf_is_valid(pdf: GrandEnsemblePDF) -> bool:
    """True iff the PDF carries at least one finite member value."""
    members = pdf.member_values
    if members is None or members.size == 0:
        return False
    return bool(np.isfinite(members).any())


def _pdf_to_percentiles(
    station: str,
    target: str,
    valid_date: date,
    pdf: GrandEnsemblePDF,
    ensemble_data: EnsembleData | None = None,
) -> EnsemblePercentiles:
    """Project a GrandEnsemblePDF down to the Redis-transport shape.

    v4.1: also project per-source means/stds (GFS, ECMWF) and the NBM
    deterministic value when ``ensemble_data`` is supplied. NBM is keyed
    by ``valid_date`` on ``ensemble_data.nbm_max`` / ``nbm_min`` and may
    be missing for any single day (logged upstream — we tolerate that).
    """
    gfs_mean: float | None = None
    gfs_std: float | None = None
    ecmwf_mean: float | None = None
    ecmwf_std: float | None = None
    if "gfs" in pdf.model_slices and len(pdf.model_slices["gfs"]) > 0:
        gfs_slice = pdf.model_slices["gfs"]
        gfs_mean = float(np.nanmean(gfs_slice))
        gfs_std = float(np.nanstd(gfs_slice))
    if "ifs" in pdf.model_slices and len(pdf.model_slices["ifs"]) > 0:
        ifs_slice = pdf.model_slices["ifs"]
        ecmwf_mean = float(np.nanmean(ifs_slice))
        ecmwf_std = float(np.nanstd(ifs_slice))

    nbm_mean: float | None = None
    if ensemble_data is not None:
        series = ensemble_data.nbm_max if target == "max" else ensemble_data.nbm_min
        if series is not None and not series.empty and valid_date in series.index:
            val = series.loc[valid_date]
            if np.isfinite(val):
                nbm_mean = float(val)

    finite_members = np.isfinite(pdf.member_values).sum()
    return EnsemblePercentiles(
        station=station,
        target=target,
        valid_date=valid_date.isoformat(),
        p10=pdf.p10,
        p25=pdf.p25,
        p50=pdf.p50,
        p75=pdf.p75,
        p90=pdf.p90,
        mean=pdf.mean,
        std=pdf.std,
        n_members=int(finite_members),
        gfs_mean=gfs_mean,
        ecmwf_mean=ecmwf_mean,
        gfs_std=gfs_std,
        ecmwf_std=ecmwf_std,
        nbm_mean=nbm_mean,
    )


def _forecast_days(ensemble_data: EnsembleData) -> list[date]:
    """Return the sorted unique list of valid_dates present in the ensemble."""
    if ensemble_data.max_temps.empty:
        return []
    raw = ensemble_data.max_temps.index.get_level_values("valid_date")
    seen: list[date] = []
    for d in raw:
        if d not in seen:
            seen.append(d)
    seen.sort()
    return seen


def _fetch_one_station_sync(
    station_icao: str,
) -> dict[EnsembleKey, EnsemblePercentiles]:
    """Run the sync Open-Meteo fetch + PDF build for a single station."""
    coords = _station_coords(station_icao)
    if coords is None:
        logger.warning(f"No coords for station {station_icao}; skipping")
        INGESTION_FETCH_TOTAL.labels(source="open_meteo", outcome="empty").inc()
        return {}
    lat, lon = coords

    try:
        ensemble_data = fetch_ensemble(station_icao, lat, lon, forecast_days=7)
    except Exception as exc:
        # Tolerate any upstream SDK issue.
        logger.error(f"Open-Meteo fetch failed for {station_icao}: {exc}")
        INGESTION_FETCH_TOTAL.labels(source="open_meteo", outcome="error").inc()
        record_error(agent="ingestion", source="open_meteo")
        return {}

    out: dict[EnsembleKey, EnsemblePercentiles] = {}
    for valid_date in _forecast_days(ensemble_data):
        for target in TARGETS:
            try:
                pdf = compute_grand_ensemble_pdf(ensemble_data, valid_date, target=target)
            except Exception as exc:
                logger.warning(
                    f"PDF assembly failed for {station_icao}/{target}/{valid_date}: {exc}"
                )
                continue
            if not _pdf_is_valid(pdf):
                continue
            out[EnsembleKey(station_icao, target, valid_date.isoformat())] = (
                _pdf_to_percentiles(
                    station_icao, target, valid_date, pdf, ensemble_data,
                )
            )

    INGESTION_FETCH_TOTAL.labels(source="open_meteo", outcome="ok").inc()
    return out


async def fetch_all_stations(
    stations: list[str] | None = None,
    *,
    max_concurrency: int = 5,
) -> dict[EnsembleKey, EnsemblePercentiles]:
    """Fetch ensembles for every configured station concurrently.

    Sync fetchers are dispatched to a thread pool via `asyncio.to_thread`,
    bounded by `max_concurrency` so we don't overwhelm Open-Meteo's per-IP
    rate limit.
    """
    if stations is None:
        stations = list(load_stations().keys())

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded(station: str) -> dict[EnsembleKey, EnsemblePercentiles]:
        async with semaphore:
            return await asyncio.to_thread(_fetch_one_station_sync, station)

    results = await asyncio.gather(*(_bounded(s) for s in stations))
    merged: dict[EnsembleKey, EnsemblePercentiles] = {}
    for d in results:
        merged.update(d)
    logger.info(
        f"Ensemble fetch cycle complete: {len(merged)} (station,target,date) entries "
        f"across {len(stations)} stations"
    )
    return merged


def utcnow() -> datetime:
    """Wrapped so tests can monkeypatch."""
    return datetime.now(UTC)


def today_utc() -> date:
    return utcnow().date()


def tomorrow_utc() -> date:
    return (utcnow() + timedelta(days=1)).date()


__all__ = [
    "TARGETS",
    "EnsembleKey",
    "fetch_all_stations",
    "today_utc",
    "tomorrow_utc",
    "utcnow",
]
