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
    HOLDOUT_DAYS,  # FIX-EMOS-3
    HOLDOUT_MIN_IMPROVEMENT_RATIO,  # FIX-EMOS-3
    BoundPegRejected,  # FIX-EMOS-2
    _coerce_coefficients,  # FIX-EMOS-3
    fit,
    score_v2_holdout_crps,  # FIX-EMOS-3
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
    EMOS_COEF_KEPT_TOTAL,  # FIX-EMOS-2 / FIX-EMOS-3
    EMOS_COEF_SWAPPED_TOTAL,  # FIX-EMOS-2 / FIX-EMOS-3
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
# own internal guard requires 5 * n_params = 50 for the base 10-coefficient
# spec; we enforce a softer floor here so the Lambda can log + skip
# gracefully rather than raise deep in scipy. Override via env
# ``EMOS_REFIT_MIN_SAMPLES`` if Track F data lands mid-run with a
# smaller-than-expected window.
MIN_SAMPLES: int = int(os.getenv("EMOS_REFIT_MIN_SAMPLES", "30"))

# Training window (days) used when reading samples from S3. The default
# 90d matches what _refit_live_fast.py consumed and comfortably covers
# the seasonal fitter's 5 * n_params = 50 minimum once the ingestion
# backlog has populated. Override via ``EMOS_REFIT_WINDOW_DAYS``.
WINDOW_DAYS: int = int(os.getenv("EMOS_REFIT_WINDOW_DAYS", "90"))

# Tier selector. Defaults to the v2 seasonal path; setting
# ``EMOS_REFIT_TIER=v1_classical`` reverts to the old 4-parameter fit
# (kept behind a flag per Track H #1 and §5.3 of the audit).
EMOS_REFIT_TIER: str = os.getenv("EMOS_REFIT_TIER", "v2_stage1")

# Overwrite protection gate (Track H #2, Option B).
#
# Exact-match list. A v2 blob whose ``_provenance.source`` is in this set
# (and whose ``fitted_date`` is within PROVENANCE_MAX_AGE_DAYS) is
# protected from being overwritten by the lambda_refit fitter.
PROTECTED_PROVENANCE_SOURCES: frozenset[str] = frozenset({
    "live_source_d1",
    "stage1_live_source_d1_refit",
    "track_f_backfill",
    "track_f_nonoverlap_backfill",
})

# Prefix-match list. Any source whose value STARTS WITH one of these
# prefixes is also protected. Used for time-stamped promotion sources
# like ``phase_e_stage2_promotion_2026_05_05`` so future Phase-E runs
# don't need a code change to be protected. Be conservative: only add
# prefixes for sources that are KNOWN to be trustworthy.
PROTECTED_PROVENANCE_SOURCE_PREFIXES: tuple[str, ...] = (
    "phase_e_stage2_promotion_",
    "phase2_stage1_promotion_",
)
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
    is_protected = (
        source in PROTECTED_PROVENANCE_SOURCES
        or (
            isinstance(source, str)
            and any(
                source.startswith(prefix)
                for prefix in PROTECTED_PROVENANCE_SOURCE_PREFIXES
            )
        )
    )
    if not is_protected:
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

    # ---- FIX-EMOS-3: split off the most recent HOLDOUT_DAYS for ----
    # ----            out-of-sample CRPS validation. ----------------
    # Training arrays are sorted ascending by valid_date (see
    # S3Client.list_training_samples), so the holdout window is the
    # tail slice. Require at least HOLDOUT_DAYS+MIN_SAMPLES rows so
    # the train slice still satisfies the seasonal fitter's internal
    # 5*n_params guard.
    if n < HOLDOUT_DAYS + MIN_SAMPLES:
        logger.warning(
            f"[{station}/{target}] v2 path: only {n} samples — need "
            f">= {HOLDOUT_DAYS + MIN_SAMPLES} for holdout gate; skipping refit"
        )
        return "skipped"

    train_slice = slice(0, n - HOLDOUT_DAYS)
    holdout_slice = slice(n - HOLDOUT_DAYS, n)
    means_train, stds_train, doy_train, obs_train = (
        means[train_slice], stds[train_slice], doy[train_slice], obs[train_slice]
    )
    means_hold, stds_hold, doy_hold, obs_hold = (
        means[holdout_slice], stds[holdout_slice], doy[holdout_slice], obs[holdout_slice]
    )
    holdout_n = len(obs_hold)

    # ---- Fit v2 seasonal NGR on the train slice -------------------
    # FIX-V2-PRIORS adaptive ridge: pass previously-saved coefficients
    # (if any) so ``fit_seasonal`` can scale lam_var by old-fit peg
    # count. Coerced from the same ``existing`` payload that the
    # FIX-EMOS-3 holdout gate uses below — single source of truth.
    existing_coefs = _coerce_coefficients(existing)
    fitted_date_iso = today.isoformat()
    with EMOS_FIT_DURATION_SECONDS.labels(station=station, target=target).time():
        try:
            params = fit_seasonal(
                ensemble_mean=means_train,
                ensemble_std=stds_train,
                doy=doy_train,
                observations=obs_train,
                station=station,
                target=target,
                fitted_date=fitted_date_iso,
                old_coefs=existing_coefs,    # FIX-V2-PRIORS adaptive ridge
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

    crps_train = float(params.crps_score)

    # ---- FIX-EMOS-3: out-of-sample CRPS gate ----------------------
    # Score new coefficients on the held-out 7-day window; compare to
    # existing v2 coefficients (if any) on the SAME window. Only swap
    # when the new fit beats the old by >=5% relative CRPS. Otherwise
    # keep the old coefficients on disk and emit a `crps_no_improvement`
    # log line + `emos_coef_kept` counter so this lands in CloudWatch.
    try:
        crps_holdout_new = score_v2_holdout_crps(
            params.coefficients, means_hold, stds_hold, doy_hold, obs_hold
        )
    except Exception as exc:
        logger.exception(
            f"[{station}/{target}] FIX-EMOS-3 holdout score (new) failed: {exc}"
        )
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="holdout").inc()
        return "error"

    # ``existing_coefs`` already coerced above for the FIX-V2-PRIORS
    # adaptive-ridge path; reuse it here for the FIX-EMOS-3 gate.
    first_run = existing_coefs is None
    if first_run:
        crps_holdout_old = float("inf")
        decision = "swap"
        decision_reason = "crps_first_run"
    else:
        try:
            crps_holdout_old = score_v2_holdout_crps(
                existing_coefs or {}, means_hold, stds_hold, doy_hold, obs_hold
            )
        except Exception as exc:
            logger.exception(
                f"[{station}/{target}] FIX-EMOS-3 holdout score (old) failed: {exc}"
            )
            AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="holdout").inc()
            return "error"
        if crps_holdout_new < HOLDOUT_MIN_IMPROVEMENT_RATIO * crps_holdout_old:
            decision = "swap"
            decision_reason = "crps_improved"
        else:
            decision = "keep"
            decision_reason = "crps_no_improvement"

    if decision == "keep":
        # FIX-EMOS-3: holdout gate rejection, surfaced via the same
        # `emos_coef_kept_total{reason=...}` counter as FIX-EMOS-2's
        # undertrained / bound_peg paths.
        EMOS_COEF_KEPT_TOTAL.labels(
            station=station, target=target, reason=decision_reason
        ).inc()
        logger.warning(
            f"[{station}/{target}] FIX-EMOS-3 {decision_reason}: "
            f"crps_old={crps_holdout_old:.4f} crps_new={crps_holdout_new:.4f} "
            f"ratio={crps_holdout_new / crps_holdout_old:.4f} "
            f"(threshold<{HOLDOUT_MIN_IMPROVEMENT_RATIO}) holdout_n={holdout_n} — "
            f"keeping existing coefficients"
        )
        # Do NOT touch S3 / Redis — old coefs stay live. Still bump the
        # last-success timestamp so monitors don't flag a stuck refitter.
        EMOS_FIT_LAST_SUCCESS_TIMESTAMP.labels(station=station, target=target).set(time.time())
        return "kept"

    # decision == "swap" — persist new coefficients
    provenance = {
        "source": "lambda_refit",
        "fitted_date": fitted_date_iso,
        "training_n": n - HOLDOUT_DAYS,
        "tier": EMOS_REFIT_TIER,
        "forecast_lead_class": "d1",
        "forecast_source": "ensemble-api.open-meteo.com/v1/ensemble (live)",
        "min_samples_guard": MIN_SAMPLES,
        # FIX-EMOS-3 breadcrumbs
        "holdout_days": HOLDOUT_DAYS,
        "holdout_min_improvement_ratio": HOLDOUT_MIN_IMPROVEMENT_RATIO,
        "holdout_decision": decision_reason,
    }
    extra_fields = {
        # FIX-EMOS-3: top-level observability keys (per acceptance criteria).
        "crps_train": crps_train,
        "crps_holdout": crps_holdout_new,
        "holdout_n": holdout_n,
    }
    try:
        s3.set_emos_params_v2_with_provenance(
            params, provenance, extra_fields=extra_fields
        )
        redis_client.set_emos_params_v2_with_provenance(params, provenance)
    except Exception as exc:
        logger.exception(f"[{station}/{target}] v2 persist failed: {exc}")
        AGENT_ERRORS_TOTAL.labels(agent=AGENT_NAME, source="persist").inc()
        return "error"

    EMOS_COEF_SWAPPED_TOTAL.labels(station=station, target=target).inc()
    EMOS_FIT_CRPS.labels(station=station, target=target).set(params.crps_score)
    EMOS_FIT_LAST_SUCCESS_TIMESTAMP.labels(station=station, target=target).set(time.time())
    logger.info(
        f"[{station}/{target}] v2 refit OK ({decision_reason}) n_train={n - HOLDOUT_DAYS} "
        f"holdout_n={holdout_n} "
        f"intercept={params.coefficients.get('intercept', 0.0):+.3f} "
        f"mu_slope={params.coefficients.get('mu_slope', 1.0):.3f} "
        f"var_intercept={params.coefficients.get('var_intercept', 1.0):.3f} "
        f"crps_train={crps_train:.4f} crps_holdout_new={crps_holdout_new:.4f} "
        f"crps_holdout_old={crps_holdout_old:.4f}"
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

        # FIX-EMOS-3: "kept" added to outcome set when the holdout gate
        # decides the new fit doesn't beat the existing coefs by >=5%.
        counts = {"refit": 0, "kept": 0, "skipped": 0, "protected": 0, "error": 0}
        for station, target in pairs:
            outcome = _refit_one(station, target, s3, redis_client, today=today)
            counts[outcome] = counts.get(outcome, 0) + 1

        result = {
            "tier": EMOS_REFIT_TIER,
            "station_target_refit": counts["refit"],
            "station_target_kept": counts["kept"],  # FIX-EMOS-3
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
