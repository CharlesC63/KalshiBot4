"""Agent 1 — training sample archive for Agent 3 (EMOS refit).

On each ingestion cycle we archive a `TrainingSample` row per
(station, target, valid_date) to S3 with `observation=None`. The sibling
`post_close` module fills in realized observations once the NWS CLI has
settled.

Lead-time discipline
--------------------
``ensemble_fetcher`` requests ``forecast_days=7`` from Open-Meteo, so the
per-cycle payload spans d0..d6. If we archived every row, the ``(station,
target, valid_date=D)`` key would be overwritten many times between D-6
and D, and the *final* write would be a same-day d0 nowcast — the
observation patched onto that sample by ``post_close`` would then
represent a near-zero-lead forecast, matching the historical-forecast-api
leakage that the Stage-1 live-source refit was designed to avoid.

We therefore filter to **only d1 lead** (``valid_date == today_utc + 1``)
before writing, so every archived row represents "forecast issued ~24h
before the valid date", matching the live bot's decision-gate lead and
the ``_refit_live_fast.py`` training methodology.

IMPORTANT: `TrainingSample` and `S3Client.put_training_sample` are owned
by Agent 3's worktree. To keep the KB4 tree importable while Agent 3 is
still in flight, we do a lazy import at call time and degrade gracefully
with a log line if the symbols aren't present yet.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from loguru import logger

from kalshibot4.shared.metrics.prometheus import record_error
from kalshibot4.shared.models import EnsemblePercentiles
from kalshibot4.shared.s3.client import S3Client

from .ensemble_fetcher import EnsembleKey, tomorrow_utc

if TYPE_CHECKING:  # pragma: no cover
    # Declared here so type-checkers pick it up once Agent 3 merges.
    pass


def _resolve_training_sample() -> type[Any] | None:
    """Best-effort import of `TrainingSample` from shared.models.

    Returns the class if present (Agent 3 has merged), else None.
    """
    from kalshibot4.shared import models as _models

    return getattr(_models, "TrainingSample", None)


def _build_sample(
    key: EnsembleKey,
    percentiles: EnsemblePercentiles,
) -> Any:
    """Build a `TrainingSample` from the fresh ensemble output."""
    cls = _resolve_training_sample()
    if cls is None:
        raise RuntimeError(
            "TrainingSample not yet available on shared.models — Agent 3 must land first"
        )
    return cls(
        station=key.station,
        target=key.target,
        valid_date=key.valid_date,
        ensemble_mean=percentiles.mean,
        ensemble_std=percentiles.std,
        observation=None,
    )


async def archive_cycle(
    s3: S3Client,
    percentiles_by_key: dict[EnsembleKey, EnsemblePercentiles],
) -> int:
    """Append one `TrainingSample` per (station, target, valid_date) to S3.

    Only archives rows with ``valid_date == tomorrow_utc()`` (d1 lead) to
    avoid the lead-time leak described in the module docstring. Returns
    the number of samples successfully written.
    """
    if _resolve_training_sample() is None:
        logger.warning(
            "TrainingSample not available — skipping training archive cycle "
            "(waiting on Agent 3's shared contract)"
        )
        return 0

    put_fn = getattr(s3, "put_training_sample", None)
    if put_fn is None:
        logger.warning(
            "S3Client.put_training_sample not available — skipping training archive"
        )
        return 0

    # Filter to d1 lead so the archived sample matches the live bot's
    # decision-gate lead (forecast issued ~24h before valid_date).
    d1_iso = tomorrow_utc().isoformat()
    d1_items = {
        k: v for k, v in percentiles_by_key.items() if k.valid_date == d1_iso
    }
    n_total = len(percentiles_by_key)
    n_d1 = len(d1_items)
    if n_total and not n_d1:
        logger.warning(
            f"Training archive: no d1 samples (valid_date={d1_iso}) found in "
            f"{n_total} entries; nothing to archive this cycle"
        )

    written = 0

    async def _put(key: EnsembleKey, percentiles: EnsemblePercentiles) -> None:
        nonlocal written
        try:
            sample = _build_sample(key, percentiles)
        except Exception as exc:
            logger.error(f"TrainingSample build failed for {key}: {exc}")
            return
        try:
            await asyncio.to_thread(put_fn, sample)
        except Exception as exc:
            logger.error(f"S3 put_training_sample failed for {key}: {exc}")
            record_error(agent="ingestion", source="s3")
            return
        written += 1

    await asyncio.gather(*(_put(k, v) for k, v in d1_items.items()))
    logger.info(
        f"Training archive cycle complete: {written}/{n_d1} d1 samples written "
        f"(of {n_total} total keys, d1_iso={d1_iso})"
    )
    return written


__all__ = ["archive_cycle"]
