"""Weekly deep-refit orchestrator (Sunday 03:00 UTC).

Runs a full 60-day window EMOS v2 seasonal refit for every (station,
target) pair and writes the result to a *separate* S3 prefix
(``coefs/v2/weekly_60d/<station>/<target>/<week_id>.json``) so the
hourly-cadence Lambda's live coefs at ``emos_params_v2/`` are never
overwritten. Promotion to live is manual — this orchestrator publishes
research output and an observability metric only.

Pipeline (per pair)
-------------------
1. Pull the last ``WEEKLY_WINDOW_DAYS`` days (default 60) of training
   triplets from S3 via :func:`fetch_training_arrays_v2`.
2. Hold out the most recent ``HOLDOUT_DAYS`` (7) days for the
   FIX-EMOS-3 CRPS gate.
3. Fit EMOS v2 seasonal NGR via
   :func:`kalshibot4.shared.calibration.v2.seasonal.fit_seasonal` on the
   training slice (with adaptive ridge using the current live coefs as
   ``old_coefs``, mirroring the hourly Lambda's approach).
4. Score new and existing coefs on the holdout window. If
   ``crps_holdout_new < HOLDOUT_MIN_IMPROVEMENT_RATIO * crps_holdout_old``
   (default 0.95 → ≥5% relative CRPS improvement), mark the weekly fit
   as "improved" and emit
   ``KB4/Emos/Weekly60dRefitImproved{Station=..., Target=...}=1``.
   Otherwise emit ``=0`` and keep going (we still write the fit to the
   weekly prefix so an analyst can inspect it).
5. Write coefficient JSON to the weekly prefix regardless of holdout
   outcome — the prefix is research data, not the live trading path.

Cron
----
Triggered by EventBridge ``cron(0 3 ? * SUN *)`` (Sundays at 03:00 UTC).
The schedule lives in Terraform alongside the other orchestrator
Lambdas.

Dry-run
-------
Set ``KB4_WEEKLY_DEEP_REFIT_DRY_RUN=1`` to skip the S3 write — the
orchestrator still fits and emits the metric. Useful for the first
deploy where we want to confirm fit success across all 30 pairs before
the prefix accumulates partial blobs.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from loguru import logger

from kalshibot4.agents.emos_refit.fit import (
    HOLDOUT_DAYS,
    HOLDOUT_MIN_IMPROVEMENT_RATIO,
    _coerce_coefficients,
    score_v2_holdout_crps,
)
from kalshibot4.agents.emos_refit.historical_fetcher import fetch_training_arrays_v2
from kalshibot4.shared.aws.cloudwatch import CloudWatchClient
from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal
from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.models import to_jsonable
from kalshibot4.shared.s3.client import S3Client

AGENT_NAME = "weekly_deep_refit"
TARGETS: tuple[str, ...] = ("max", "min")

# Window override via env. Default 60d per Phase C brief — ~2x the
# hourly Lambda's 30d default, giving the seasonal fitter more leverage
# on annual cycles.
WEEKLY_WINDOW_DAYS: int = int(os.environ.get("KB4_WEEKLY_DEEP_REFIT_WINDOW_DAYS", "60"))

# Same lower-bound guard as the hourly Lambda — the seasonal fitter's
# internal MIN check is 5 * n_params = 50, but we add a soft 30-row
# floor so a partial backfill window degrades safely instead of raising
# from inside scipy.
MIN_SAMPLES: int = int(os.environ.get("KB4_WEEKLY_DEEP_REFIT_MIN_SAMPLES", "30"))

DRY_RUN: bool = os.environ.get("KB4_WEEKLY_DEEP_REFIT_DRY_RUN", "0") == "1"

WEEKLY_REFIT_IMPROVED_METRIC = "Weekly60dRefitImproved"


@dataclass
class RefitOutcome:
    station: str
    target: str
    status: str  # "improved" | "no_improvement" | "first_run" | "skipped" | "error"
    crps_train: float | None = None
    crps_holdout_new: float | None = None
    crps_holdout_old: float | None = None
    training_n: int = 0
    holdout_n: int = 0


def _iso_week_id(today: date) -> str:
    """ISO week identifier (e.g. ``2026-W18``).

    Used as the filename suffix so reruns within the same week overwrite
    cleanly and the prefix listing sorts chronologically.
    """
    iso_year, iso_week, _ = today.isocalendar()
    return f"{iso_year:04d}-W{iso_week:02d}"


def _station_target_pairs() -> list[tuple[str, str]]:
    stations = sorted(load_stations().keys())
    return [(s, t) for s in stations for t in TARGETS]


def refit_one(
    station: str,
    target: str,
    s3: S3Client,
    today: date,
    week_id: str,
) -> RefitOutcome:
    """Run the 60-day refit for one (station, target). Pure of side
    effects beyond the S3 write (gated by ``DRY_RUN``)."""
    try:
        means, stds, doy, obs = fetch_training_arrays_v2(
            s3,
            station,
            target,
            window_days=WEEKLY_WINDOW_DAYS,
            now=datetime.combine(today, datetime.min.time(), tzinfo=UTC),
        )
    except Exception as exc:
        logger.exception("[{}/{}] weekly fetch failed: {}", station, target, exc)
        return RefitOutcome(station=station, target=target, status="error")

    n = len(obs)
    if n < HOLDOUT_DAYS + MIN_SAMPLES:
        logger.warning(
            "[{}/{}] weekly skipped: only {} samples — need >= {}",
            station,
            target,
            n,
            HOLDOUT_DAYS + MIN_SAMPLES,
        )
        return RefitOutcome(
            station=station, target=target, status="skipped", training_n=n
        )

    train_slice = slice(0, n - HOLDOUT_DAYS)
    holdout_slice = slice(n - HOLDOUT_DAYS, n)
    means_train, stds_train, doy_train, obs_train = (
        means[train_slice], stds[train_slice], doy[train_slice], obs[train_slice]
    )
    means_hold, stds_hold, doy_hold, obs_hold = (
        means[holdout_slice], stds[holdout_slice], doy[holdout_slice], obs[holdout_slice]
    )
    holdout_n = len(obs_hold)
    training_n = len(obs_train)

    existing_raw = s3.get_emos_params_v2_raw(station, target)
    existing_coefs = _coerce_coefficients(existing_raw)
    fitted_date_iso = today.isoformat()

    try:
        params = fit_seasonal(
            ensemble_mean=means_train,
            ensemble_std=stds_train,
            doy=doy_train,
            observations=obs_train,
            station=station,
            target=target,
            fitted_date=fitted_date_iso,
            old_coefs=existing_coefs,
        )
    except ValueError as exc:
        logger.warning("[{}/{}] weekly fit insufficient samples: {}", station, target, exc)
        return RefitOutcome(
            station=station, target=target, status="skipped", training_n=training_n
        )
    except Exception as exc:
        logger.exception("[{}/{}] weekly fit failed: {}", station, target, exc)
        return RefitOutcome(
            station=station, target=target, status="error", training_n=training_n
        )

    crps_train = float(params.crps_score)

    try:
        crps_holdout_new = score_v2_holdout_crps(
            params.coefficients, means_hold, stds_hold, doy_hold, obs_hold
        )
    except Exception as exc:
        logger.exception(
            "[{}/{}] weekly holdout score (new) failed: {}", station, target, exc
        )
        return RefitOutcome(
            station=station, target=target, status="error", training_n=training_n
        )

    if existing_coefs is None:
        crps_holdout_old: float | None = None
        improved = False  # No baseline → don't claim improvement.
        status = "first_run"
    else:
        try:
            crps_holdout_old_val = score_v2_holdout_crps(
                existing_coefs, means_hold, stds_hold, doy_hold, obs_hold
            )
        except Exception as exc:
            logger.exception(
                "[{}/{}] weekly holdout score (old) failed: {}", station, target, exc
            )
            return RefitOutcome(
                station=station, target=target, status="error", training_n=training_n
            )
        crps_holdout_old = float(crps_holdout_old_val)
        improved = (
            crps_holdout_new < HOLDOUT_MIN_IMPROVEMENT_RATIO * crps_holdout_old_val
        )
        status = "improved" if improved else "no_improvement"

    payload: dict[str, Any] = {
        **(to_jsonable(params) or {}),
        "_provenance": {
            "source": "weekly_deep_refit",
            "fitted_date": fitted_date_iso,
            "training_n": training_n,
            "window_days": WEEKLY_WINDOW_DAYS,
            "holdout_days": HOLDOUT_DAYS,
            "holdout_min_improvement_ratio": HOLDOUT_MIN_IMPROVEMENT_RATIO,
        },
        "crps_train": crps_train,
        "crps_holdout": float(crps_holdout_new),
        "crps_holdout_old": (
            None if crps_holdout_old is None else float(crps_holdout_old)
        ),
        "holdout_n": holdout_n,
        "improved": bool(improved),
    }

    if not DRY_RUN:
        s3.put_weekly_60d_coefs(station, target, week_id, payload)
        logger.info(
            "[{}/{}] weekly write OK week_id={} status={} crps_train={:.4f} "
            "crps_holdout_new={:.4f} holdout_n={}",
            station,
            target,
            week_id,
            status,
            crps_train,
            float(crps_holdout_new),
            holdout_n,
        )
    else:
        logger.info(
            "[{}/{}] weekly DRY_RUN status={} crps_holdout_new={:.4f}",
            station,
            target,
            status,
            float(crps_holdout_new),
        )

    return RefitOutcome(
        station=station,
        target=target,
        status=status,
        crps_train=crps_train,
        crps_holdout_new=float(crps_holdout_new),
        crps_holdout_old=crps_holdout_old,
        training_n=training_n,
        holdout_n=holdout_n,
    )


def handler(event: dict, context: Any) -> dict:
    """Lambda entrypoint."""
    _ = (event, context)
    s3 = S3Client.from_settings()
    cw = CloudWatchClient.from_settings()
    today = datetime.now(UTC).date()
    week_id = _iso_week_id(today)

    pairs = _station_target_pairs()
    counts: dict[str, int] = {
        "improved": 0,
        "no_improvement": 0,
        "first_run": 0,
        "skipped": 0,
        "error": 0,
    }
    started = time.time()
    for station, target in pairs:
        outcome = refit_one(station, target, s3, today, week_id)
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
        # Emit metric per pair so dashboards can break down by station.
        cw.put_metric(
            WEEKLY_REFIT_IMPROVED_METRIC,
            1.0 if outcome.status == "improved" else 0.0,
            dimensions={"Station": station, "Target": target},
        )

    result = {
        "week_id": week_id,
        "improved": counts["improved"],
        "no_improvement": counts["no_improvement"],
        "first_run": counts["first_run"],
        "skipped": counts["skipped"],
        "errors": counts["error"],
        "duration_seconds": round(time.time() - started, 2),
        "dry_run": DRY_RUN,
    }
    logger.info("weekly_deep_refit done: {}", result)
    return result


def run() -> None:
    """CLI entry (`kalshibot4-weekly-deep-refit` console script)."""
    handler({}, None)


if __name__ == "__main__":
    run()
