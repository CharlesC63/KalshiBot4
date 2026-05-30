"""Tests for the aggregate auto-rollback orchestrator.

Covers:

* Degradation evaluation against CloudWatch baselines.
* Trigger gate (≥ N affected stations crosses threshold).
* S3 rollback that swaps the live v2 blob with the prior history snapshot.
* Dry-run mode that evaluates but skips S3 mutation.
* Slack post is suppressed when webhook is empty (never raises).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import boto3
import pytest
from moto import mock_aws

from kalshibot4.agents.orchestrator import aggregate_rollback as ar
from kalshibot4.shared.aws.cloudwatch import KB4_METRIC_NAMESPACE, CloudWatchClient
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

# The v2 S3 snapshot methods these tests (and the orchestrator source itself)
# rely on — S3Client.archive_v2_snapshot / list_v2_snapshots /
# get_emos_params_v2_raw — were reverted out of src (9787dcd). This is dormant v2
# machinery, not live; the modules collect but fail at runtime. Parked (not
# deleted) pending Phase-2; strict=False auto-flags once the path is restored.
pytestmark = pytest.mark.xfail(
    reason="v2 snapshot/coef orchestrator machinery reverted (9787dcd) pending Phase-2 — see #133",
    strict=False,
)

BUCKET = "kb4-aggregate-rollback-test"


@pytest.fixture
def aws_clients() -> Iterator[tuple[S3Client, CloudWatchClient]]:
    with mock_aws():
        s3_conn = boto3.client("s3", region_name="us-east-1")
        s3_conn.create_bucket(Bucket=BUCKET)
        s3 = S3Client(conn=s3_conn, bucket=BUCKET)

        cw_conn = boto3.client("cloudwatch", region_name="us-east-1")
        cw = CloudWatchClient(conn=cw_conn, namespace=KB4_METRIC_NAMESPACE)
        yield s3, cw


def _seed_crps(
    cw: CloudWatchClient,
    station: str,
    target: str,
    *,
    recent_value: float,
    baseline_value: float,
    end: datetime,
) -> None:
    """Seed one datapoint inside the recent window and one inside the
    baseline-but-not-recent window."""
    # Recent: 2 hours ago (inside the 24h window).
    cw.put_metric(
        ar.CRPS_METRIC_NAME,
        recent_value,
        dimensions={"Station": station, "Target": target},
        timestamp=end - timedelta(hours=2),
    )
    # Baseline: 5 days ago (inside the 7d window, outside the 24h window).
    cw.put_metric(
        ar.CRPS_METRIC_NAME,
        baseline_value,
        dimensions={"Station": station, "Target": target},
        timestamp=end - timedelta(days=5),
    )


def test_evaluate_degradations_flags_only_above_threshold(
    aws_clients: tuple[S3Client, CloudWatchClient],
) -> None:
    _, cw = aws_clients
    end = datetime.now(UTC).replace(microsecond=0)
    # KNYC: recent 1.30, baseline 1.00 → +30% (above 15% threshold).
    _seed_crps(cw, "KNYC", "max", recent_value=1.30, baseline_value=1.00, end=end)
    # KSEA: recent 1.05, baseline 1.00 → +5% (below threshold).
    _seed_crps(cw, "KSEA", "max", recent_value=1.05, baseline_value=1.00, end=end)

    pairs = [("KNYC", "max"), ("KSEA", "max")]
    affected = ar.evaluate_degradations(cw, pairs, threshold=0.15, end_time=end)

    stations = {d.station for d in affected}
    assert stations == {"KNYC"}


def test_handler_does_not_trigger_below_min_stations(
    aws_clients: tuple[S3Client, CloudWatchClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3, cw = aws_clients
    end = datetime.now(UTC).replace(microsecond=0)

    stations = ["KNYC", "KSEA", "KORD"]
    for st in stations:
        # All three exceed threshold individually but only 3 < min 5.
        _seed_crps(cw, st, "max", recent_value=1.30, baseline_value=1.00, end=end)

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))
    monkeypatch.setattr(CloudWatchClient, "from_settings", classmethod(lambda cls, namespace=KB4_METRIC_NAMESPACE: cw))
    monkeypatch.setattr(ar, "load_stations", lambda: {s: {} for s in stations})
    monkeypatch.setattr(ar, "TARGETS", ("max",))
    monkeypatch.setattr(ar, "MIN_AFFECTED_STATIONS", 5)

    result = ar.handler({}, None)
    assert result["triggered"] is False
    assert result["affected_stations"] == 3
    assert result["rolled_back_pairs"] == 0


def _seed_history_snapshots(s3: S3Client, station: str, target: str) -> tuple[str, str]:
    """Seed two history snapshots and one matching live blob; return
    (older_key, newer_key)."""
    older_payload = {
        "schema_version": 2,
        "station": station,
        "target": target,
        "marker": "OLDER",
    }
    newer_payload = {
        "schema_version": 2,
        "station": station,
        "target": target,
        "marker": "NEWER",
    }
    older_ts = "20260501T000000Z"
    newer_ts = "20260504T000000Z"
    s3.archive_v2_snapshot(station, target, older_payload, older_ts)
    s3.archive_v2_snapshot(station, target, newer_payload, newer_ts)
    # Live blob == newer snapshot (matches the refit lambda's
    # archive-then-overwrite ordering).
    s3._put_bytes(
        P.emos_params_v2(station, target),
        json.dumps(newer_payload, separators=(",", ":")).encode(),
        "application/json",
    )
    return (
        P.emos_params_v2_history(station, target, older_ts),
        P.emos_params_v2_history(station, target, newer_ts),
    )


def test_rollback_one_reverts_to_prior_snapshot(
    aws_clients: tuple[S3Client, CloudWatchClient],
) -> None:
    s3, _ = aws_clients
    older_key, _newer_key = _seed_history_snapshots(s3, "KNYC", "max")

    assert ar.rollback_one(s3, "KNYC", "max") is True

    live = s3.get_emos_params_v2_raw("KNYC", "max")
    assert live is not None
    assert live["marker"] == "OLDER"
    assert live["_provenance"]["rolled_back_from"] == older_key


def test_rollback_one_no_history(
    aws_clients: tuple[S3Client, CloudWatchClient],
) -> None:
    s3, _ = aws_clients
    assert ar.rollback_one(s3, "KMIA", "min") is False


def test_rollback_one_only_one_snapshot(
    aws_clients: tuple[S3Client, CloudWatchClient],
) -> None:
    s3, _ = aws_clients
    s3.archive_v2_snapshot(
        "KMIA",
        "min",
        {"schema_version": 2, "marker": "ONLY"},
        "20260504T000000Z",
    )
    # Single snapshot: nothing to revert to.
    assert ar.rollback_one(s3, "KMIA", "min") is False


def test_handler_triggers_and_rolls_back(
    aws_clients: tuple[S3Client, CloudWatchClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3, cw = aws_clients
    end = datetime.now(UTC).replace(microsecond=0)

    stations = ["KNYC", "KSEA", "KORD", "KMIA", "KLAX"]
    for st in stations:
        _seed_crps(cw, st, "max", recent_value=1.50, baseline_value=1.00, end=end)
        _seed_history_snapshots(s3, st, "max")

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))
    monkeypatch.setattr(CloudWatchClient, "from_settings", classmethod(lambda cls, namespace=KB4_METRIC_NAMESPACE: cw))
    monkeypatch.setattr(ar, "load_stations", lambda: {s: {} for s in stations})
    monkeypatch.setattr(ar, "TARGETS", ("max",))
    monkeypatch.setattr(ar, "MIN_AFFECTED_STATIONS", 5)
    monkeypatch.setattr(ar, "DRY_RUN", False)

    result = ar.handler({}, None)
    assert result["triggered"] is True
    assert result["affected_stations"] == 5
    assert result["rolled_back_pairs"] == 5

    # Every live blob now reflects the older marker.
    for st in stations:
        live = s3.get_emos_params_v2_raw(st, "max")
        assert live is not None
        assert live["marker"] == "OLDER"


def test_handler_dry_run_skips_s3_mutation(
    aws_clients: tuple[S3Client, CloudWatchClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3, cw = aws_clients
    end = datetime.now(UTC).replace(microsecond=0)

    stations = ["KNYC", "KSEA", "KORD", "KMIA", "KLAX"]
    for st in stations:
        _seed_crps(cw, st, "max", recent_value=1.50, baseline_value=1.00, end=end)
        _seed_history_snapshots(s3, st, "max")

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))
    monkeypatch.setattr(CloudWatchClient, "from_settings", classmethod(lambda cls, namespace=KB4_METRIC_NAMESPACE: cw))
    monkeypatch.setattr(ar, "load_stations", lambda: {s: {} for s in stations})
    monkeypatch.setattr(ar, "TARGETS", ("max",))
    monkeypatch.setattr(ar, "MIN_AFFECTED_STATIONS", 5)
    monkeypatch.setattr(ar, "DRY_RUN", True)

    result = ar.handler({}, None)
    assert result["triggered"] is True
    assert result["dry_run"] is True
    assert result["rolled_back_pairs"] == 0

    # Live blobs stay on the newer marker.
    for st in stations:
        live = s3.get_emos_params_v2_raw(st, "max")
        assert live is not None
        assert live["marker"] == "NEWER"


def test_post_slack_alert_returns_false_when_unset() -> None:
    affected = [
        ar.StationDegradation(
            station="KNYC", target="max", recent_crps=1.5, baseline_crps=1.0
        )
    ]
    assert ar._post_slack_alert("", affected, rolled_back=True) is False
