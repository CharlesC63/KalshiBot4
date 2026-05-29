"""Agent 3 — EMOS Refitter Lambda entrypoint.

Every 6 h (via EventBridge), for each (station, target) pair:

  1. Pull the 30-day training window from S3.
  2. Fit (a, b, c, d) with L-BFGS-B (`agents.emos_refit.fit.fit`).
  3. Persist the new params as a CANDIDATE — Redis
     (`emos_params_candidate:{station}:{target}`, 6.5 h TTL) AND a timestamped
     S3 blob (`emos_params_candidate/<timestamp>/{station}/{target}.json`).
     The calibration-audit Lambda later verifies the candidate (recent-window
     CRPS vs the canonical + a naive climatology baseline) and only then
     promotes it to the canonical `emos_params:` key. This stops a failed fit
     from silently replacing a good one. When `Settings.PROMOTION_GATE_ENABLED` is False, the
     prior behaviour is restored exactly: params are written straight to the
     canonical S3 (`emos_params/{station}/{target}.json`) + Redis keys.
  4. Emit CRPS, fit duration, and last-success timestamp via Prometheus.

Anything below MIN_TRAINING_SAMPLES is skipped with a warning (the Agent 1
fallback will keep using the previous params until enough data accumulates).
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from kalshibot4.agents.emos_refit.fit import MIN_TRAINING_SAMPLES, fit
from kalshibot4.agents.emos_refit.historical_fetcher import fetch_training_arrays
from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.config.settings import settings
from kalshibot4.shared.metrics.prometheus import (
    AGENT_ERRORS_TOTAL,
    EMOS_FIT_CRPS,
    EMOS_FIT_DURATION_SECONDS,
    EMOS_FIT_LAST_SUCCESS_TIMESTAMP,
)
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

AGENT_NAME = "emos_refit"
TARGETS: tuple[str, ...] = ("max", "min")


def _candidate_timestamp() -> str:
    """Sortable, filename-safe UTC tag for the S3 candidate run prefix."""
    return datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")


def _station_target_pairs() -> list[tuple[str, str]]:
    """Enumerate every (station, target) combination we refit."""
    stations = sorted(load_stations().keys())
    return [(station, target) for station in stations for target in TARGETS]


def _refit_one(
    station: str,
    target: str,
    s3: S3Client,
    redis_client: RedisClient,
    candidate_ts: str | None = None,
) -> str:
    """Refit a single (station, target). Returns 'refit' | 'skipped' | 'error'.

    ``candidate_ts`` is the shared per-RUN timestamp for the S3 candidate prefix
    (``handler`` computes it once so every pair in a run lands under one
    ``emos_params_candidate/<ts>/`` prefix — that is what lets an operator
    force-promote a whole run by a single timestamp). When called directly
    without it (tests / ad-hoc), a fresh per-call timestamp is used.
    """
    try:
        means, stds, obs = fetch_training_arrays(s3, station, target)
    except Exception as exc:  # defensive: don't let one bad listing kill the loop
        logger.exception(f"[{station}/{target}] fetch failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="fetch").inc()
        return "error"

    n = len(obs)
    if n < MIN_TRAINING_SAMPLES:
        logger.warning(
            f"[{station}/{target}] only {n} samples (<{MIN_TRAINING_SAMPLES}); skipping refit"
        )
        return "skipped"

    with EMOS_FIT_DURATION_SECONDS.labels(station=station, target=target).time():
        try:
            params = fit(means, stds, obs, station=station, target=target)
        except Exception as exc:
            logger.exception(f"[{station}/{target}] fit failed: {exc}")
            AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="fit").inc()
            return "error"

    try:
        if settings.PROMOTION_GATE_ENABLED:
            # Candidate→verify→promote flow: never touch canonical here. The
            # calibration-audit Lambda promotes after verifying the candidate.
            run_ts = candidate_ts or _candidate_timestamp()
            s3.set_emos_params_candidate(params, run_ts)
            redis_client.set_emos_params_candidate(params)
            persist_target = f"candidate@{run_ts}"
        else:
            # Legacy direct-to-canonical write (PROMOTION_GATE_ENABLED=False) —
            # restores the prior behaviour exactly.
            s3.set_emos_params(params)
            redis_client.set_emos_params(params)
            persist_target = "canonical"
    except Exception as exc:
        logger.exception(f"[{station}/{target}] persist failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="persist").inc()
        return "error"

    EMOS_FIT_CRPS.labels(station=station, target=target).set(params.crps_score)
    EMOS_FIT_LAST_SUCCESS_TIMESTAMP.labels(station=station, target=target).set(time.time())
    logger.info(
        f"[{station}/{target}] refit OK n={n} a={params.a:.3f} b={params.b:.3f} "
        f"c={params.c:.3f} d={params.d:.3f} CRPS={params.crps_score:.4f} "
        f"-> {persist_target}"
    )
    return "refit"


def handler(event: dict, context: Any) -> dict:
    """Lambda entrypoint. Iterates every (station, target) and refits.

    `event` and `context` are the AWS Lambda convention; neither is used by
    this agent (the refit cycle is driven purely by wall-clock schedule).
    """
    _ = (event, context)
    try:
        s3 = S3Client.from_settings()
        redis_client = RedisClient.from_settings()
        pairs = _station_target_pairs()

        # One timestamp for the whole run so every pair's candidate lands under a
        # single emos_params_candidate/<ts>/ prefix — operators can then
        # force-promote the entire run with one timestamp.
        run_ts = _candidate_timestamp()

        counts = {"refit": 0, "skipped": 0, "error": 0}
        for station, target in pairs:
            outcome = _refit_one(station, target, s3, redis_client, candidate_ts=run_ts)
            counts[outcome] += 1

        result = {
            "station_target_refit": counts["refit"],
            "skipped": counts["skipped"],
            "errors": counts["error"],
        }
        logger.info(f"emos_refit done: {result}")
        return result
    except Exception as exc:
        logger.exception(f"emos_refit handler failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="handler").inc()
        raise


def run() -> None:
    """CLI entry (set as `kalshibot4-emos-refit` console script in pyproject)."""
    handler({}, None)


if __name__ == "__main__":
    run()
