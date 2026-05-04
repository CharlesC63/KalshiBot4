"""Nightly EMOS coefficient drift detector (Phase C2 self-healing).

Runs once per night (EventBridge cron) and, for every (station, target)
pair, decides whether the currently-deployed v2 coefficients have drifted
relative to the trailing 30-day history of daily snapshots. Two
independent detectors are run side-by-side:

1. **Z-score (classical)** — for each named coefficient compute mean/std
   over the trailing window (excluding today). Flag the pair when ``|z| > 3``
   on at least 3 distinct coefficients. Cheap, interpretable, no model fit.

2. **Isolation Forest (ML)** — sklearn ``IsolationForest`` with
   ``n_estimators=100`` and ``contamination=0.05`` fit on the (n_days, n_coefs)
   rolling matrix. Today's coefficient vector is scored via
   ``score_samples``; a score below ``-0.5`` (more negative = more
   anomalous) flags drift.

Both detectors emit per-station CloudWatch metrics
(``ZScoreDrift{station}`` / ``MLDriftScore{station}``) and Slack is paged
when *either* fires. The agent never modifies live coefficients — that
is the rollback agent's job (see PR-C1).

Design notes:
  - Snapshots are written by *this* agent at the start of each run, so
    bootstrapping is automatic: by day 30 the rolling window is full.
  - We persist the snapshot before evaluating, so the daily archive is
    durable even if drift evaluation later raises.
  - Pairs with ``< MIN_HISTORY_DAYS`` snapshots are skipped — the
    detectors need a baseline to compare against.
  - Today's vector is *not* part of the training matrix for the Z-score
    detector (would shrink the deviation it is meant to catch). It *is*
    part of the IsolationForest matrix because contamination=0.05 lets
    the model carry one anomaly without bias.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any

from loguru import logger

from kalshibot4.agents.alpha_miner.slack import post_to_slack
from kalshibot4.shared.aws.cloudwatch import CloudWatchClient
from kalshibot4.shared.config import settings
from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.s3.client import S3Client

# 30-day rolling window per the brief.
HISTORY_WINDOW_DAYS = int(os.environ.get("KB4_DRIFT_HISTORY_WINDOW_DAYS", "30"))
# Need at least this many trailing snapshots before drift evaluation runs.
MIN_HISTORY_DAYS = int(os.environ.get("KB4_DRIFT_MIN_HISTORY_DAYS", "10"))
# Z-score threshold and the count of coefficients that must breach it.
Z_THRESHOLD = float(os.environ.get("KB4_DRIFT_Z_THRESHOLD", "3.0"))
Z_MIN_COEF_BREACHES = int(os.environ.get("KB4_DRIFT_Z_MIN_COEF_BREACHES", "3"))
# IsolationForest score threshold (more negative = more anomalous).
ML_DRIFT_THRESHOLD = float(os.environ.get("KB4_DRIFT_ML_THRESHOLD", "-0.5"))
# IsolationForest hyperparameters (per the brief).
ML_N_ESTIMATORS = int(os.environ.get("KB4_DRIFT_ML_N_ESTIMATORS", "100"))
ML_CONTAMINATION = float(os.environ.get("KB4_DRIFT_ML_CONTAMINATION", "0.05"))

TARGETS: tuple[str, ...] = ("max", "min")

Z_SCORE_METRIC = "ZScoreDrift"
ML_DRIFT_METRIC = "MLDriftScore"


@dataclass
class DriftReport:
    """Per-pair drift evaluation outcome."""

    station: str
    target: str
    status: str  # "skipped_no_history" | "evaluated"
    z_breached_coefs: list[str] = field(default_factory=list)
    z_drift_flagged: bool = False
    ml_score: float | None = None
    ml_drift_flagged: bool = False
    history_days: int = 0


# ---------------------------------------------------------------------- #
# Snapshot helpers                                                       #
# ---------------------------------------------------------------------- #


def _today_iso(now: datetime | None = None) -> str:
    n = now or datetime.now(tz=UTC)
    return n.date().isoformat()


def _archive_today(
    s3: S3Client,
    station: str,
    target: str,
    today: str,
) -> dict[str, Any] | None:
    """Read live v2 coefs and persist them under today's history key.

    Returns the archived payload (with the canonical ``coefficients``
    dict) or None if no live coefs exist yet for the pair.
    """
    raw = s3.get_emos_params_v2_raw(station, target)
    if raw is None:
        return None
    s3.archive_daily_coef_snapshot(station, target, today, raw)
    return raw


# ---------------------------------------------------------------------- #
# Feature-matrix assembly                                                #
# ---------------------------------------------------------------------- #


def _coef_keys_in_order(snapshots: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Return the union of coefficient names sorted, preserving stable order.

    Snapshots may have slightly different feature_specs over time (e.g.
    if Stage 2 fell back to Stage 1 on a given day). We take the union
    and fill missing keys with 0.0 — a coefficient that wasn't fitted
    that day is mathematically equivalent to "no contribution".
    """
    keys: set[str] = set()
    for _, payload in snapshots:
        coefs = payload.get("coefficients") or {}
        if isinstance(coefs, dict):
            keys.update(coefs.keys())
    return sorted(keys)


def _build_matrix(
    snapshots: list[tuple[str, dict[str, Any]]],
    keys: list[str],
) -> list[list[float]]:
    matrix: list[list[float]] = []
    for _, payload in snapshots:
        coefs = payload.get("coefficients") or {}
        row = [float(coefs.get(k, 0.0)) for k in keys]
        matrix.append(row)
    return matrix


# ---------------------------------------------------------------------- #
# Z-score detector                                                       #
# ---------------------------------------------------------------------- #


def _zscore_breaches(
    historical: list[list[float]],
    today_vec: list[float],
    keys: list[str],
) -> list[str]:
    """Return the names of coefficients whose today |z| > Z_THRESHOLD.

    `historical` is the (n_history, n_coefs) matrix excluding today.
    """
    if not historical:
        return []
    n = len(historical)
    n_coefs = len(keys)
    breaches: list[str] = []
    for j in range(n_coefs):
        col = [row[j] for row in historical]
        mean = sum(col) / n
        var = sum((v - mean) ** 2 for v in col) / n if n > 1 else 0.0
        std = var ** 0.5
        if std == 0.0:
            # Constant coefficient over the window — only a non-equal value today
            # is "drift". Use a tiny epsilon so we don't get a div-by-zero.
            if today_vec[j] != mean:
                breaches.append(keys[j])
            continue
        z = (today_vec[j] - mean) / std
        if abs(z) > Z_THRESHOLD:
            breaches.append(keys[j])
    return breaches


# ---------------------------------------------------------------------- #
# IsolationForest detector                                               #
# ---------------------------------------------------------------------- #


def _ml_drift_score(matrix: list[list[float]], today_vec: list[float]) -> float | None:
    """Fit an IsolationForest and return the anomaly score for today.

    Returns None if sklearn cannot fit (e.g. degenerate constant matrix
    where every sample has score == 0). More negative = more anomalous.
    """
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:  # pragma: no cover - sklearn is a hard dep
        logger.warning("sklearn unavailable; skipping ML drift detection")
        return None

    if not matrix:
        return None
    try:
        model = IsolationForest(
            n_estimators=ML_N_ESTIMATORS,
            contamination=ML_CONTAMINATION,
            random_state=0,
        )
        model.fit(matrix)
        return float(model.score_samples([today_vec])[0])
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"IsolationForest fit/score failed: {exc}")
        return None


# ---------------------------------------------------------------------- #
# Per-pair evaluation                                                    #
# ---------------------------------------------------------------------- #


def evaluate_pair(
    s3: S3Client,
    station: str,
    target: str,
    today: str,
) -> DriftReport:
    """Archive today's coef snapshot and evaluate drift for one pair."""
    today_payload = _archive_today(s3, station, target, today)
    if today_payload is None:
        logger.info(f"[{station}/{target}] no live v2 coefs; skipping drift eval")
        return DriftReport(station=station, target=target, status="skipped_no_history")

    today_dt = date.fromisoformat(today)
    since = (today_dt - timedelta(days=HISTORY_WINDOW_DAYS)).isoformat()
    snapshots = s3.list_daily_coef_snapshots(
        station, target, since_date=since, until_date=today
    )

    history = [s for s in snapshots if s[0] != today]
    if len(history) < MIN_HISTORY_DAYS:
        logger.info(
            f"[{station}/{target}] only {len(history)} prior snapshots "
            f"(< {MIN_HISTORY_DAYS}); skipping drift eval"
        )
        return DriftReport(
            station=station,
            target=target,
            status="skipped_no_history",
            history_days=len(history),
        )

    keys = _coef_keys_in_order(snapshots)
    today_coefs = today_payload.get("coefficients") or {}
    today_vec = [float(today_coefs.get(k, 0.0)) for k in keys]
    history_matrix = _build_matrix(history, keys)

    breaches = _zscore_breaches(history_matrix, today_vec, keys)
    z_flagged = len(breaches) >= Z_MIN_COEF_BREACHES

    full_matrix = [*history_matrix, today_vec]
    ml_score = _ml_drift_score(full_matrix, today_vec)
    ml_flagged = ml_score is not None and ml_score < ML_DRIFT_THRESHOLD

    return DriftReport(
        station=station,
        target=target,
        status="evaluated",
        z_breached_coefs=breaches,
        z_drift_flagged=z_flagged,
        ml_score=ml_score,
        ml_drift_flagged=ml_flagged,
        history_days=len(history),
    )


# ---------------------------------------------------------------------- #
# Slack alerting                                                         #
# ---------------------------------------------------------------------- #


def _format_slack_alert(reports: list[DriftReport]) -> str:
    flagged = [r for r in reports if r.z_drift_flagged or r.ml_drift_flagged]
    lines = [
        f"*EMOS coefficient drift detected — {len(flagged)} pair(s)*",
        "",
        "| Station | Target | Z-breach coefs | ML score |",
        "|---------|--------|----------------|----------|",
    ]
    for r in flagged:
        flags = []
        if r.z_drift_flagged:
            flags.append(f"Z[{','.join(r.z_breached_coefs)}]")
        else:
            flags.append("Z[ok]")
        ml_repr = f"{r.ml_score:.3f}" if r.ml_score is not None else "n/a"
        if r.ml_drift_flagged:
            ml_repr = f"*{ml_repr}*"
        lines.append(f"| {r.station} | {r.target} | {flags[0]} | {ml_repr} |")
    return "\n".join(lines)


def _post_slack_alert(reports: list[DriftReport]) -> None:
    flagged = [r for r in reports if r.z_drift_flagged or r.ml_drift_flagged]
    if not flagged:
        return
    body = _format_slack_alert(reports)
    try:
        post_to_slack(settings.SLACK_WEBHOOK, body)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(f"Slack post failed for drift detector: {exc}")


# ---------------------------------------------------------------------- #
# Lambda entry point                                                     #
# ---------------------------------------------------------------------- #


def handler(event: dict[str, Any] | None = None, context: Any = None) -> dict[str, Any]:
    """EventBridge handler. ``event``/``context`` are unused."""
    s3 = S3Client.from_settings()
    cw = CloudWatchClient.from_settings()
    today = _today_iso()

    stations = sorted(load_stations().keys())
    reports: list[DriftReport] = []
    for station in stations:
        for target in TARGETS:
            try:
                report = evaluate_pair(s3, station, target, today)
            except Exception as exc:
                logger.exception(f"[{station}/{target}] drift evaluation failed: {exc}")
                continue
            reports.append(report)

            if report.status != "evaluated":
                continue

            cw.put_metric(
                Z_SCORE_METRIC,
                value=1.0 if report.z_drift_flagged else 0.0,
                dimensions={"Station": station, "Target": target},
            )
            if report.ml_score is not None:
                cw.put_metric(
                    ML_DRIFT_METRIC,
                    value=report.ml_score,
                    dimensions={"Station": station, "Target": target},
                )

    _post_slack_alert(reports)

    flagged_count = sum(
        1 for r in reports if r.z_drift_flagged or r.ml_drift_flagged
    )
    logger.info(
        f"coef-drift-detector finished: evaluated={len(reports)} flagged={flagged_count}"
    )
    return {
        "evaluated": len([r for r in reports if r.status == "evaluated"]),
        "flagged": flagged_count,
        "skipped": len([r for r in reports if r.status != "evaluated"]),
    }


def run() -> None:
    """Console-script entry point."""
    handler(None, None)
