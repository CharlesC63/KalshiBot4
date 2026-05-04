"""Aggregate auto-rollback for the EMOS refit pipeline.

Hourly Lambda. Compares 24-hour rolling station-level CRPS against the
7-day baseline pulled from CloudWatch metric ``KB4/Emos/StationCRPS``.
If aggregate degradation exceeds ``DEGRADATION_THRESHOLD`` (default 15%)
across at least ``MIN_AFFECTED_STATIONS`` stations (default 5), we:

1. Emit ``KB4/Emos/AggregateRollbackTriggered`` with the affected count.
2. Post a Slack alert.
3. Roll the live ``emos_params_v2/<station>/<target>.json`` for every
   affected station back to the previous snapshot under the
   ``emos_params_v2_history/`` prefix (Phase C 1: S3-versioned rollback,
   implemented as a re-upload of the prior history snapshot to the live
   key — we don't rely on bucket-level S3 object versioning).

Trigger thresholds (env-overridable)
------------------------------------
* ``KB4_AGG_ROLLBACK_DEGRADATION_THRESHOLD`` — fractional CRPS rise vs
  baseline, default ``0.15`` (15%). Higher recent CRPS == worse forecast,
  so we trigger when ``recent / baseline - 1 >= threshold``.
* ``KB4_AGG_ROLLBACK_MIN_STATIONS`` — minimum count of affected
  stations, default ``5``. Below this, we log but don't roll back
  (single-station noise should be handled by the per-station fit gate,
  not by the cross-cutting orchestrator).
* ``KB4_AGG_ROLLBACK_DRY_RUN`` — when ``"1"``, evaluates and alerts but
  skips the S3 rollback step. Defaults to ``"0"``.

Manual override path
--------------------
Setting ``KB4_AGG_ROLLBACK_DRY_RUN=1`` in the Lambda env disables the
S3 mutation. To restore a specific (station, target) by hand, copy the
desired ``emos_params_v2_history/<station>/<target>/<ts>.json`` blob
over the live ``emos_params_v2/<station>/<target>.json`` key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from loguru import logger

from kalshibot4.shared.aws.cloudwatch import CloudWatchClient
from kalshibot4.shared.config import settings
from kalshibot4.shared.config.loaders import load_stations
from kalshibot4.shared.s3.client import S3Client
from kalshibot4.shared.secrets import resolve_secret_value

AGENT_NAME = "aggregate_rollback"
TARGETS: tuple[str, ...] = ("max", "min")

DEGRADATION_THRESHOLD: float = float(
    os.environ.get("KB4_AGG_ROLLBACK_DEGRADATION_THRESHOLD", "0.15")
)
MIN_AFFECTED_STATIONS: int = int(os.environ.get("KB4_AGG_ROLLBACK_MIN_STATIONS", "5"))
DRY_RUN: bool = os.environ.get("KB4_AGG_ROLLBACK_DRY_RUN", "0") == "1"

RECENT_WINDOW_HOURS: int = 24
BASELINE_WINDOW_HOURS: int = 24 * 7

CRPS_METRIC_NAME = "StationCRPS"
ROLLBACK_TRIGGERED_METRIC = "AggregateRollbackTriggered"


@dataclass
class StationDegradation:
    station: str
    target: str
    recent_crps: float
    baseline_crps: float

    @property
    def relative_degradation(self) -> float:
        if self.baseline_crps <= 0.0:
            return 0.0
        return self.recent_crps / self.baseline_crps - 1.0


def _fetch_station_crps(
    cw: CloudWatchClient,
    station: str,
    target: str,
    end_time: datetime,
) -> tuple[float | None, float | None]:
    """Return (recent_24h_avg, baseline_7d_avg) for one (station, target).

    Either side may be ``None`` if CloudWatch has no datapoints in that
    window. Callers skip pairs that lack a baseline.
    """
    dims = {"Station": station, "Target": target}
    recent = cw.get_metric_average(
        CRPS_METRIC_NAME,
        dims,
        window_hours=RECENT_WINDOW_HOURS,
        end_time=end_time,
    )
    # Baseline ends where the recent window starts so the two windows
    # are disjoint — otherwise the recent datapoints would contaminate
    # the baseline average and shrink the apparent degradation.
    baseline_end = end_time - timedelta(hours=RECENT_WINDOW_HOURS)
    baseline = cw.get_metric_average(
        CRPS_METRIC_NAME,
        dims,
        window_hours=BASELINE_WINDOW_HOURS - RECENT_WINDOW_HOURS,
        end_time=baseline_end,
    )
    return recent, baseline


def evaluate_degradations(
    cw: CloudWatchClient,
    pairs: list[tuple[str, str]],
    threshold: float = DEGRADATION_THRESHOLD,
    end_time: datetime | None = None,
) -> list[StationDegradation]:
    """Return the (station, target) pairs whose recent CRPS exceeds the
    baseline by more than ``threshold`` (fractional)."""
    end = end_time or datetime.now(UTC)
    affected: list[StationDegradation] = []
    for station, target in pairs:
        recent, baseline = _fetch_station_crps(cw, station, target, end)
        if recent is None or baseline is None:
            logger.debug(
                "aggregate_rollback skip station={} target={} reason=missing_metric "
                "(recent={} baseline={})",
                station,
                target,
                recent,
                baseline,
            )
            continue
        deg = StationDegradation(
            station=station,
            target=target,
            recent_crps=float(recent),
            baseline_crps=float(baseline),
        )
        if deg.relative_degradation >= threshold:
            affected.append(deg)
    return affected


def _post_slack_alert(
    webhook_url: str,
    affected: list[StationDegradation],
    rolled_back: bool,
) -> bool:
    """Fire a Slack alert summarising the affected stations.

    ``webhook_url`` may be a literal URL or a Secrets Manager ARN.
    Returns True on HTTP 2xx, False otherwise (or when the webhook is
    unset). Never raises.
    """
    webhook_url = resolve_secret_value(webhook_url)
    if not webhook_url:
        logger.warning("aggregate_rollback: Slack webhook unset; skipping alert")
        return False

    header = (
        ":rotating_light: *EMOS aggregate rollback "
        f"{'TRIGGERED' if rolled_back else 'EVAL ONLY (dry-run)'}*"
    )
    rows = "\n".join(
        f"• `{d.station}/{d.target}` — recent CRPS `{d.recent_crps:.4f}` "
        f"vs baseline `{d.baseline_crps:.4f}` "
        f"(+{100 * d.relative_degradation:.1f}%)"
        for d in affected
    )
    text = f"{header}\nAffected ({len(affected)}):\n{rows}"
    try:
        resp = httpx.post(webhook_url, json={"text": text}, timeout=5.0)
    except httpx.HTTPError as exc:
        logger.warning("aggregate_rollback: Slack post failed: {}", exc)
        return False
    if resp.status_code >= 300:
        logger.warning(
            "aggregate_rollback: Slack returned {} body={}",
            resp.status_code,
            resp.text[:200],
        )
        return False
    return True


def rollback_one(s3: S3Client, station: str, target: str) -> bool:
    """Revert the live v2 blob to the most recent prior history snapshot.

    Returns True if a rollback happened, False if there was no history
    snapshot to fall back to (caller logs and moves on).
    """
    snapshots = s3.list_v2_snapshots(station, target)
    if not snapshots:
        logger.warning(
            "aggregate_rollback: no history snapshot for {}/{}; cannot revert",
            station,
            target,
        )
        return False
    # Most-recent snapshot in history is the *currently-live* coefs (the
    # refit lambda archives BEFORE overwriting the live key, so the
    # newest history blob == the live blob). The one we want is the
    # second-newest. If only one exists, there's nothing earlier to
    # revert to.
    if len(snapshots) < 2:
        logger.warning(
            "aggregate_rollback: only one history snapshot for {}/{}; "
            "no prior coef set to revert to",
            station,
            target,
        )
        return False
    prior_key = snapshots[-2]
    payload = s3.get_v2_snapshot_by_key(prior_key)
    if payload is None:
        logger.warning(
            "aggregate_rollback: failed to read prior snapshot {} for {}/{}",
            prior_key,
            station,
            target,
        )
        return False
    # Tag the rollback in provenance so downstream observers can see
    # this payload was reverted, not freshly fit.
    provenance = payload.get("_provenance") or {}
    if not isinstance(provenance, dict):
        provenance = {}
    provenance = dict(provenance)
    provenance["rolled_back_from"] = prior_key
    provenance["rolled_back_at"] = datetime.now(UTC).isoformat()
    payload["_provenance"] = provenance

    # Write to the live key directly via _put_bytes (bypassing the typed
    # setter which would re-encode and drop fields like _provenance).
    import json as _json

    from kalshibot4.shared.s3 import paths as _P

    live_key = _P.emos_params_v2(station, target)
    s3._put_bytes(
        live_key,
        _json.dumps(payload, separators=(",", ":")).encode(),
        "application/json",
    )
    logger.info(
        "aggregate_rollback: reverted {}/{} live to {}",
        station,
        target,
        prior_key,
    )
    return True


def _station_target_pairs() -> list[tuple[str, str]]:
    stations = sorted(load_stations().keys())
    return [(s, t) for s in stations for t in TARGETS]


def handler(event: dict, context: Any) -> dict:
    """Lambda entrypoint."""
    _ = (event, context)
    s3 = S3Client.from_settings()
    cw = CloudWatchClient.from_settings()

    pairs = _station_target_pairs()
    affected = evaluate_degradations(cw, pairs)

    affected_station_count = len({d.station for d in affected})
    triggered = affected_station_count >= MIN_AFFECTED_STATIONS

    cw.put_metric(
        ROLLBACK_TRIGGERED_METRIC,
        1.0 if triggered else 0.0,
        dimensions={"AffectedStations": str(affected_station_count)},
    )

    if not triggered:
        logger.info(
            "aggregate_rollback: no trigger affected_stations={} "
            "min_required={} affected_pairs={}",
            affected_station_count,
            MIN_AFFECTED_STATIONS,
            len(affected),
        )
        return {
            "triggered": False,
            "affected_stations": affected_station_count,
            "affected_pairs": len(affected),
            "rolled_back_pairs": 0,
            "dry_run": DRY_RUN,
        }

    logger.warning(
        "aggregate_rollback: TRIGGERED affected_stations={} affected_pairs={} dry_run={}",
        affected_station_count,
        len(affected),
        DRY_RUN,
    )

    rolled_back = 0
    if not DRY_RUN:
        for deg in affected:
            if rollback_one(s3, deg.station, deg.target):
                rolled_back += 1

    _post_slack_alert(settings.SLACK_WEBHOOK, affected, rolled_back > 0)

    return {
        "triggered": True,
        "affected_stations": affected_station_count,
        "affected_pairs": len(affected),
        "rolled_back_pairs": rolled_back,
        "dry_run": DRY_RUN,
    }


def run() -> None:
    """CLI entry (`kalshibot4-aggregate-rollback` console script)."""
    handler({}, None)


if __name__ == "__main__":
    run()
