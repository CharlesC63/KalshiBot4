"""Agent 1 — post-close settlement task.

Daily, after ~06:00 UTC (every US station has rolled past its local day
boundary and the NWS CLI report is available), walk every (station, target)
for the prior day, fetch the realized observation from NWS, read the
existing `TrainingSample` out of S3, patch its `observation` field, and
re-put it.

If S3 has no sample for that (station, target, date) — the ingestion loop
was down during that day — we still write a fresh sample with only the
observation populated, so Agent 3's refit window doesn't gap.

IMPORTANT: `TrainingSample` + `S3Client.{get,put}_training_sample` are
owned by Agent 3's worktree. To stay importable while Agent 3 is still
in flight, we resolve those symbols lazily and degrade gracefully.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any

from loguru import logger

from kalshibot4.shared.config import settings
from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.ingestion.nws import fetch_nws_cli_report
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_FETCH_TOTAL,
    record_error,
)
from kalshibot4.shared.s3.client import S3Client
from kalshibot4.shared.util.dates import local_day

from .ensemble_fetcher import TARGETS

if TYPE_CHECKING:  # pragma: no cover
    pass

# The post-close job is scheduled after ~06:00 UTC (see module docstring). We
# resolve each station's "yesterday" relative to that instant so western
# stations, whose local (LST) day has not yet rolled over at 06:00 UTC, patch
# the most-recently-*completed* local day rather than an incomplete one.
_POST_CLOSE_REFERENCE_HOUR_UTC = 6


def _resolve_valid_date(asof_date: date, station: str, *, use_local_day: bool) -> date:
    """The prior completed local (LST) day to patch for ``station``.

    Flag-off (legacy): ``asof_date - 1`` — a single UTC-derived date shared by
    every station. Flag-on: the LST day immediately before the LST day that
    contains the ~06:00 UTC post-close run instant. Eastern stations resolve to
    ``asof_date - 1`` (unchanged); western stations resolve one day earlier
    because their local day has not completed at 06:00 UTC, so we patch the last
    fully-settled local day instead of one whose CLI report does not exist yet.
    """
    if not use_local_day:
        return asof_date - timedelta(days=1)
    reference = datetime.combine(
        asof_date, time(hour=_POST_CLOSE_REFERENCE_HOUR_UTC), tzinfo=UTC
    )
    return local_day(reference, station) - timedelta(days=1)


def _resolve_training_sample() -> type[Any] | None:
    from kalshibot4.shared import models as _models

    return getattr(_models, "TrainingSample", None)


def _fetch_observation_sync(station: str, target: str, target_date: date) -> float | None:
    """Pull the realized daily max/min from the NWS CLI report."""
    try:
        report = fetch_nws_cli_report(station, target_date)
    except Exception as exc:
        logger.warning(f"NWS CLI fetch failed for {station}/{target_date}: {exc}")
        INGESTION_FETCH_TOTAL.labels(source="nws", outcome="error").inc()
        record_error(agent="ingestion", source="nws")
        return None

    if report is None or not report.parsed_successfully:
        INGESTION_FETCH_TOTAL.labels(source="nws", outcome="empty").inc()
        return None

    INGESTION_FETCH_TOTAL.labels(source="nws", outcome="ok").inc()
    if target == "max":
        return report.max_temp_f
    if target == "min":
        return report.min_temp_f
    return None


def _patch_or_create(
    s3: S3Client,
    station: str,
    target: str,
    valid_date: str,
    observation: float,
) -> Any | None:
    """Read existing sample → patch `observation` → re-put. Creates a fresh
    obs-only sample if nothing is on S3 for that (station, target, date)."""
    cls = _resolve_training_sample()
    if cls is None:
        logger.warning(
            "TrainingSample not available — skipping post-close patch for "
            f"{station}/{target}/{valid_date}"
        )
        return None

    get_fn = getattr(s3, "get_training_sample", None)
    put_fn = getattr(s3, "put_training_sample", None)
    if get_fn is None or put_fn is None:
        logger.warning(
            "S3Client training-sample methods not available — skipping patch for "
            f"{station}/{target}/{valid_date}"
        )
        return None

    existing = get_fn(station, target, valid_date)
    if existing is None:
        logger.warning(
            f"No prior TrainingSample for {station}/{target}/{valid_date} — "
            "writing observation-only sample"
        )
        sample = cls(
            station=station,
            target=target,
            valid_date=valid_date,
            ensemble_mean=0.0,
            ensemble_std=0.0,
            observation=observation,
        )
    else:
        sample = replace(existing, observation=observation)

    put_fn(sample)
    return sample


async def run_post_close(
    s3: S3Client,
    asof_date: date | None = None,
    *,
    stations: list[str] | None = None,
    use_local_day: bool | None = None,
) -> dict[tuple[str, str, str], float | None]:
    """Fetch yesterday's realized obs + patch TrainingSamples.

    Args:
        s3: S3 client wrapper.
        asof_date: The "today" reference. Defaults to UTC today. The day we
            patch is derived per-station from this reference (see below).
        stations: Optional station filter. Defaults to every station
            in `stations.yaml`.
        use_local_day: Override for `settings.USE_STATION_LOCAL_DAY`. When the
            flag is on we patch each station's prior completed **local (LST)**
            day, so western stations correctly lag eastern ones; when off we
            patch `asof_date - 1` for every station (legacy UTC behaviour).

    Returns:
        Mapping `(station, target, valid_date) → observation_f`. Values
        are None where the NWS CLI wasn't available. `valid_date` may differ
        per station when `use_local_day` is on.
    """
    if asof_date is None:
        from .ensemble_fetcher import today_utc  # local to allow test monkeypatching

        asof_date = today_utc()
    if use_local_day is None:
        use_local_day = settings.USE_STATION_LOCAL_DAY

    if stations is None:
        stations = list(load_stations().keys())

    results: dict[tuple[str, str, str], float | None] = {}

    async def _work(station: str, target: str) -> None:
        valid_date = _resolve_valid_date(asof_date, station, use_local_day=use_local_day)
        valid_date_iso = valid_date.isoformat()
        obs = await asyncio.to_thread(_fetch_observation_sync, station, target, valid_date)
        key = (station, target, valid_date_iso)
        results[key] = obs
        if obs is None:
            return
        try:
            await asyncio.to_thread(
                _patch_or_create, s3, station, target, valid_date_iso, obs
            )
        except Exception as exc:
            logger.error(f"S3 patch TrainingSample failed for {key}: {exc}")
            record_error(agent="ingestion", source="s3")

    tasks = [_work(s, t) for s in stations for t in TARGETS]
    await asyncio.gather(*tasks)

    n_obs = sum(1 for v in results.values() if v is not None)
    logger.info(
        f"Post-close cycle complete (asof {asof_date.isoformat()}, "
        f"local_day={'on' if use_local_day else 'off'}): "
        f"{n_obs}/{len(results)} observations patched"
    )
    return results


__all__ = ["run_post_close"]
