"""Agent 3 — EMOS Refitter Lambda entrypoint.

Every 6 h (via EventBridge), for each (station, target) pair:

  1. Pull the d1-lead training window from S3 (Track A filter).
  2. Fit EMOS params — **v2 seasonal NGR** by default (10 coefficients) via
     :func:`kalshibot4.shared.calibration.v2.seasonal.fit_seasonal`, or the
     legacy v1 4-parameter path if ``EMOS_REFIT_TIER=v1_classical``.
  3. Persist the new params to S3 (``emos_params_v2/{station}/{target}.json``)
     AND publish to Redis (``emos_params_v2:{station}:{target}`` with a
     ~6.5 h TTL), with a ``_provenance`` breadcrumb tagging
     ``source="lambda_refit"``, ``fitted_date``, and ``training_n``.
  4. Emit CRPS, fit duration, and last-success timestamp via Prometheus.

Overwrite protection (Track H, Option B)
----------------------------------------
Before writing, the Lambda reads the existing v2 S3 blob (raw, with
``_provenance``). If the current blob was written by a **trusted fit**
(``_provenance.source`` in :data:`PROTECTED_PROVENANCE_SOURCES`) and is
less than :data:`PROVENANCE_MAX_AGE_DAYS` days old, the refit is skipped —
Track F's live-source d1 fits and the manual overlap-station refits must
not be clobbered by this Lambda while the training window is still
bootstrap-sized. Once the blob is >7 days old (or the provenance.source
is unknown / ``lambda_refit``), the Lambda overwrites it with a fresh fit.

Anything below ``MIN_SAMPLES`` is skipped with a warning (the Agent 1
fallback will keep using the previous params until enough data
accumulates).
"""

from __future__ import annotations

import os
import time
from datetime import UTC, date, datetime
from typing import Any

from loguru import logger

from kalshibot4.agents.emos_refit.fit import (
    MIN_TRAINING_SAMPLES,
    BoundPegRejected,  # FIX-EMOS-2
    fit,
)
from kalshibot4.agents.emos_refit.historical_fetcher import (
    fetch_training_arrays,
    fetch_training_arrays_v2,
)
from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal
from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.metrics.prometheus import (
    AGENT_ERRORS_TOTAL,
    EMOS_COEF_BOUND_PEGGED_TOTAL,  # FIX-EMOS-2
    EMOS_COEF_KEPT_TOTAL,  # FIX-EMOS-2
    EMOS_COEF_SWAPPED_TOTAL,  # FIX-EMOS-2
    EMOS_FIT_CRPS,
    EMOS_FIT_DURATION_SECONDS,
    EMOS_FIT_LAST_SUCCESS_TIMESTAMP,
    EMOS_REFIT_SKIPPED_TOTAL,  # FIX-EMOS-2
)
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

AGENT_NAME = "emos_refit"
TARGETS: tuple[str, ...] = ("max", "min")

# FIX-EMOS-2: Hard floor on training-sample count for the v1 4-param fit.
# Defaults to 30 (well clear of the 4 free coefficients). Set
# `KB4_EMOS_MIN_TRAIN_N` smaller (e.g. 5) only for synthetic-data tests.
# This is the master-plan-flagged "footgun during staging backfill" —
# the 2026-05-02 06:05 UTC refit fit on n=8 across all 30 station-targets
# and pegged coefficients to bounds; this floor degrades-safely (skips
# the fit, keeps prior coefficients) instead of writing garbage.
MIN_TRAIN_N: int = int(os.environ.get("KB4_EMOS_MIN_TRAIN_N", "30"))

# Minimum training samples for the v2 seasonal fit. The seasonal fitter's
# own internal guard requires 5 × n_params = 50 for the base 10-coefficient
# spec; we enforce a softer floor here so the Lambda can log + skip
# gracefully rather than raise deep in scipy. Override via env
# ``EMOS_REFIT_MIN_SAMPLES`` if Track F data lands mid-run with a
# smaller-than-expected window.
MIN_SAMPLES: int = int(os.getenv("EMOS_REFIT_MIN_SAMPLES", "30"))

# Training window (days) used when reading samples from S3. The default
# 90d matches what _refit_live_fast.py consumed and comfortably covers
# the seasonal fitter's 5 × n_params = 50 minimum once the ingestion
# backlog has populated. Override via ``EMOS_REFIT_WINDOW_DAYS``.
WINDOW_DAYS: int = int(os.getenv("EMOS_REFIT_WINDOW_DAYS", "90"))

# Tier selector. Defaults to the v2 seasonal path; setting
# ``EMOS_REFIT_TIER=v1_classical`` reverts to the old 4-parameter fit
# (kept behind a flag per Track H #1 and §5.3 of the audit).
EMOS_REFIT_TIER: str = os.getenv("EMOS_REFIT_TIER", "v2_stage1")

# Overwrite protection gate (Track H #2, Option B).
PROTECTED_PROVENANCE_SOURCES: frozenset[str] = frozenset({
    "live_source_d1",
    "stage1_live_source_d1_refit",
    "track_f_backfill",
    "track_f_nonoverlap_backfill",
})
PROVENANCE_MAX_AGE_DAYS: int = 7


def _station_target_pairs() -> list[tuple[str, str]]:
    """Enumerate every (station, target) combination we refit."""
    stations = sorted(load_stations().keys())
    return [(station, target) for station in stations for target in TARGETS]


def _parse_fitted_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except (ValueError, TypeError):
        return None


def _should_skip_due_to_provenance(
    existing: dict[str, Any] | None,
    today: date,
) -> tuple[bool, str]:
    """Decide whether to skip overwriting an existing v2 blob.

    Returns (skip, reason). Skip if:
      - `_provenance.source` is in PROTECTED_PROVENANCE_SOURCES, AND
      - `fitted_date` is within PROVENANCE_MAX_AGE_DAYS of `today`.

    Otherwise refit. If there is no existing blob, no `_provenance` at all,
    or the source is unknown / "lambda_refit", we always refit.
    """
    if not existing:
        return False, "no existing v2 blob"
    provenance = existing.get("_provenance")
    if not isinstance(provenance, dict):
        return False, "no _provenance breadcrumb"
    source = provenance.get("source")
    if source not in PROTECTED_PROVENANCE_SOURCES:
        return False, f"source={source!r} not protected"
    # Fitted date can live either in the provenance dict or at payload root.
    fitted_raw = provenance.get("fitted_date") or existing.get("fitted_date")
    fitted = _parse_fitted_date(fitted_raw)
    if fitted is None:
        # Trusted source but no date — be conservative, skip.
        return True, f"protected source={source!r}, no parseable fitted_date"
    age_days = (today - fitted).days
    if age_days < PROVENANCE_MAX_AGE_DAYS:
        return True, (
            f"protected source={source!r} fitted_date={fitted.isoformat()} "
            f"age={age_days}d < {PROVENANCE_MAX_AGE_DAYS}d"
        )
    return False, (
        f"protected source={source!r} but stale ({age_days}d >= {PROVENANCE_MAX_AGE_DAYS}d)"
    )


def _refit_one_v1(
    station: str,
    target: str,
    s3: S3Client,
    redis_client: RedisClient,
) -> str:
    """Legacy v1 4-parameter refit path (behind `EMOS_REFIT_TIER=v1_classical`)."""
    try:
        means, stds, obs = fetch_training_arrays(
            s3, station, target, window_days=WINDOW_DAYS
        )
    except Exception as exc:
        logger.exception(f"[{station}/{target}] fetch failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="fetch").inc()
        return "error"

    n = len(obs)
    # FIX-EMOS-2: Hard floor (n >= MIN_TRAIN_N). Was MIN_TRAINING_SAMPLES (5).
    # Reject under-trained windows BEFORE we waste the optimizer call.
    # The prior coefficients in S3/Redis remain untouched (degrade-safely).
    if n < MIN_TRAIN_N:
        logger.warning(
            "emos_refit_skipped station={} target={} training_n={} min_required={}",
            station,
            target,
            n,
            MIN_TRAIN_N,
        )
        EMOS_REFIT_SKIPPED_TOTAL.labels(station=station, target=target).inc()
        EMOS_COEF_KEPT_TOTAL.labels(station=station, target=target, reason="undertrained").inc()
        return "skipped"

    with EMOS_FIT_DURATION_SECONDS.labels(station=station, target=target).time():
        try:
            params = fit(means, stds, obs, station=station, target=target)
        except BoundPegRejected as exc:  # FIX-EMOS-2
            # The optimizer parked a coefficient against its bound. Don't
            # persist — keep prior coefficients. The warning was already
            # emitted inside fit(); we just count it and bail.
            EMOS_COEF_BOUND_PEGGED_TOTAL.labels(
                station=station, target=target, param=exc.param
            ).inc()
            EMOS_COEF_KEPT_TOTAL.labels(
                station=station, target=target, reason="bound_peg"
            ).inc()
            return "skipped"
        except Exception as exc:
            logger.exception(f"[{station}/{target}] v1 fit failed: {exc}")
            AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="fit").inc()
            return "error"

    try:
        s3.set_emos_params(params)
        redis_client.set_emos_params(params)
    except Exception as exc:
        logger.exception(f"[{station}/{target}] v1 persist failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="persist").inc()
        return "error"

    EMOS_FIT_CRPS.labels(station=station, target=target).set(params.crps_score)
    EMOS_FIT_LAST_SUCCESS_TIMESTAMP.labels(station=station, target=target).set(time.time())
    # FIX-EMOS-2: Count successful coefficient swaps. Placeholder for FIX-EMOS-3
    # (which will add a CRPS-improvement gate); for now, every successful
    # persist increments this counter.
    EMOS_COEF_SWAPPED_TOTAL.labels(station=station, target=target).inc()
    logger.info(
        f"[{station}/{target}] v1 refit OK n={n} a={params.a:.3f} b={params.b:.3f} "
        f"c={params.c:.3f} d={params.d:.3f} CRPS={params.crps_score:.4f}"
    )
    return "refit"


def _refit_one_v2(
    station: str,
    target: str,
    s3: S3Client,
    redis_client: RedisClient,
    today: date,
) -> str:
    """Fit EMOSParamsV2 (seasonal NGR) and persist to v2 Redis + S3 keys.

    Returns one of: "refit" | "skipped" | "protected" | "error".
    """
    # ---- Overwrite-protection gate ---------------------------------
    try:
        existing = s3.get_emos_params_v2_raw(station, target)
    except Exception as exc:
        logger.exception(f"[{station}/{target}] v2 read-existing failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="fetch").inc()
        return "error"
    skip, reason = _should_skip_due_to_provenance(existing, today)
    if skip:
        logger.info(f"[{station}/{target}] v2 refit SKIPPED (protected): {reason}")
        return "protected"

    # ---- Load training arrays --------------------------------------
    try:
        means, stds, doy, obs = fetch_training_arrays_v2(
            s3, station, target, window_days=WINDOW_DAYS
        )
    except Exception as exc:
        logger.exception(f"[{station}/{target}] v2 fetch failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="fetch").inc()
        return "error"

    n = len(obs)
    if n < MIN_SAMPLES:
        # FIX-EMOS-2: Emit the same emos_refit_skipped counter + structured
        # warning line that the v1 path emits, so downstream alerting (CW
        # log-metric-filter on the "emos_refit_skipped" token) catches
        # under-trained skips regardless of tier.
        logger.warning(
            "emos_refit_skipped station={} target={} training_n={} min_required={}",
            station,
            target,
            n,
            MIN_SAMPLES,
        )
        EMOS_REFIT_SKIPPED_TOTAL.labels(station=station, target=target).inc()
        EMOS_COEF_KEPT_TOTAL.labels(
            station=station, target=target, reason="undertrained"
        ).inc()
        return "skipped"

    # ---- Fit v2 seasonal NGR ---------------------------------------
    fitted_date_iso = today.isoformat()
    with EMOS_FIT_DURATION_SECONDS.labels(station=station, target=target).time():
        try:
            params = fit_seasonal(
                ensemble_mean=means,
                ensemble_std=stds,
                doy=doy,
                observations=obs,
                station=station,
                target=target,
                fitted_date=fitted_date_iso,
            )
        except ValueError as exc:
            # Seasonal fitter's own MIN samples check (5 * n_params = 50 for
            # the default 10-coefficient spec). Skip rather than error.
            logger.warning(
                f"[{station}/{target}] v2 fit insufficient samples: {exc}"
            )
            return "skipped"
        except Exception as exc:
            logger.exception(f"[{station}/{target}] v2 fit failed: {exc}")
            AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="fit").inc()
            return "error"

    # ---- Persist with provenance breadcrumb ------------------------
    provenance = {
        "source": "lambda_refit",
        "fitted_date": fitted_date_iso,
        "training_n": int(n),
        "tier": EMOS_REFIT_TIER,
        "forecast_lead_class": "d1",
        "forecast_source": "ensemble-api.open-meteo.com/v1/ensemble (live)",
        "min_samples_guard": MIN_SAMPLES,
    }
    try:
        s3.set_emos_params_v2_with_provenance(params, provenance)
        redis_client.set_emos_params_v2_with_provenance(params, provenance)
    except Exception as exc:
        logger.exception(f"[{station}/{target}] v2 persist failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="persist").inc()
        return "error"

    EMOS_FIT_CRPS.labels(station=station, target=target).set(params.crps_score)
    EMOS_FIT_LAST_SUCCESS_TIMESTAMP.labels(station=station, target=target).set(time.time())
    logger.info(
        f"[{station}/{target}] v2 refit OK n={n} "
        f"intercept={params.coefficients.get('intercept', 0.0):+.3f} "
        f"mu_slope={params.coefficients.get('mu_slope', 1.0):.3f} "
        f"var_intercept={params.coefficients.get('var_intercept', 1.0):.3f} "
        f"CRPS={params.crps_score:.4f}"
    )
    return "refit"


def _refit_one(
    station: str,
    target: str,
    s3: S3Client,
    redis_client: RedisClient,
    today: date | None = None,
) -> str:
    """Dispatch refit based on EMOS_REFIT_TIER feature flag."""
    today = today or datetime.now(UTC).date()
    if EMOS_REFIT_TIER == "v1_classical":
        return _refit_one_v1(station, target, s3, redis_client)
    return _refit_one_v2(station, target, s3, redis_client, today)


def handler(event: dict, context: Any) -> dict:
    """Lambda entrypoint. Iterates every (station, target) and refits."""
    _ = (event, context)
    try:
        s3 = S3Client.from_settings()
        redis_client = RedisClient.from_settings()
        pairs = _station_target_pairs()
        today = datetime.now(UTC).date()

        counts = {"refit": 0, "skipped": 0, "protected": 0, "error": 0}
        for station, target in pairs:
            outcome = _refit_one(station, target, s3, redis_client, today=today)
            counts[outcome] = counts.get(outcome, 0) + 1

        result = {
            "tier": EMOS_REFIT_TIER,
            "station_target_refit": counts["refit"],
            "skipped": counts["skipped"],
            "protected": counts["protected"],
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
