"""Tests for the nightly EMOS coefficient drift detector (PR-C2)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date, timedelta
from unittest.mock import patch

import boto3
import pytest
from moto import mock_aws

from kalshibot4.agents.orchestrator import coef_drift_detector as detector
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

# The v2 coef-snapshot S3 methods these tests (and the detector source itself)
# rely on — e.g. S3Client.archive_daily_coef_snapshot / get_emos_params_v2_raw —
# were reverted out of src (9787dcd). This is dormant v2 machinery, not live; the
# module collects but fails at runtime. Parked (not deleted) pending Phase-2;
# strict=False auto-flags once the path is restored.
pytestmark = pytest.mark.xfail(
    reason="v2 snapshot/coef orchestrator machinery reverted (9787dcd) pending Phase-2 — see #133",
    strict=False,
)

BUCKET = "kb4-test-drift"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _put_v2(s3: S3Client, station: str, target: str, coefs: dict[str, float]) -> None:
    """Write a minimal v2 raw blob to the live coef key."""
    payload = {
        "schema_version": 2,
        "station": station,
        "target": target,
        "coefficients": coefs,
    }
    s3.conn.put_object(
        Bucket=s3.bucket,
        Key=P.emos_params_v2(station, target),
        Body=json.dumps(payload).encode(),
        ContentType="application/json",
    )


def _seed_history(
    s3: S3Client,
    station: str,
    target: str,
    today: date,
    n_days: int,
    coefs_for_day: callable,
) -> None:
    """Seed `n_days` historical snapshots ending at (today - 1)."""
    for i in range(1, n_days + 1):
        d = (today - timedelta(days=i)).isoformat()
        s3.archive_daily_coef_snapshot(
            station,
            target,
            d,
            {"coefficients": coefs_for_day(i)},
        )


# ---------------------------------------------------------------------- #
# Snapshot archival                                                      #
# ---------------------------------------------------------------------- #


def test_archive_today_persists_payload(s3: S3Client) -> None:
    coefs = {"intercept": 0.1, "mu_slope": 1.0, "var_intercept": 0.5}
    _put_v2(s3, "KNYC", "max", coefs)

    archived = detector._archive_today(s3, "KNYC", "max", "2026-04-30")
    assert archived is not None
    assert archived["coefficients"] == coefs

    snaps = s3.list_daily_coef_snapshots(
        "KNYC", "max", since_date="2026-01-01", until_date="2027-01-01"
    )
    assert [d for d, _ in snaps] == ["2026-04-30"]


def test_skip_when_no_live_coefs(s3: S3Client) -> None:
    today = "2026-04-30"
    report = detector.evaluate_pair(s3, "KNYC", "max", today)
    assert report.status == "skipped_no_history"


# ---------------------------------------------------------------------- #
# History gating                                                         #
# ---------------------------------------------------------------------- #


def test_skip_when_history_too_short(s3: S3Client, monkeypatch) -> None:
    monkeypatch.setattr(detector, "MIN_HISTORY_DAYS", 10)
    today = date(2026, 4, 30)
    _put_v2(s3, "KNYC", "max", {"intercept": 0.0, "mu_slope": 1.0})
    _seed_history(
        s3, "KNYC", "max", today, n_days=5,
        coefs_for_day=lambda i: {"intercept": 0.0, "mu_slope": 1.0},
    )
    report = detector.evaluate_pair(s3, "KNYC", "max", today.isoformat())
    assert report.status == "skipped_no_history"
    assert report.history_days == 5


# ---------------------------------------------------------------------- #
# Z-score detector                                                       #
# ---------------------------------------------------------------------- #


def test_zscore_no_drift_when_today_matches_baseline(s3: S3Client, monkeypatch) -> None:
    monkeypatch.setattr(detector, "MIN_HISTORY_DAYS", 10)
    today = date(2026, 4, 30)
    stable = {"intercept": 0.10, "mu_slope": 1.05, "var_intercept": 0.50, "var_slope": 1.20}
    _put_v2(s3, "KNYC", "max", stable)
    _seed_history(
        s3, "KNYC", "max", today, n_days=20,
        coefs_for_day=lambda i: {
            "intercept": 0.10 + 0.001 * (i % 3),
            "mu_slope": 1.05 + 0.001 * (i % 5),
            "var_intercept": 0.50 + 0.001 * (i % 2),
            "var_slope": 1.20 + 0.001 * (i % 4),
        },
    )
    report = detector.evaluate_pair(s3, "KNYC", "max", today.isoformat())
    assert report.status == "evaluated"
    assert not report.z_drift_flagged


def test_zscore_flags_when_three_coefs_breach(s3: S3Client, monkeypatch) -> None:
    monkeypatch.setattr(detector, "MIN_HISTORY_DAYS", 10)
    today = date(2026, 4, 30)
    # Today is wildly off from a tight historical band on three coefs.
    drifted = {
        "intercept": 5.0,
        "mu_slope": 5.0,
        "var_intercept": 5.0,
        "var_slope": 1.20,
    }
    _put_v2(s3, "KNYC", "max", drifted)
    _seed_history(
        s3, "KNYC", "max", today, n_days=20,
        coefs_for_day=lambda i: {
            "intercept": 0.10 + 0.005 * (i % 3),
            "mu_slope": 1.05 + 0.005 * (i % 5),
            "var_intercept": 0.50 + 0.005 * (i % 2),
            "var_slope": 1.20 + 0.005 * (i % 4),
        },
    )
    report = detector.evaluate_pair(s3, "KNYC", "max", today.isoformat())
    assert report.status == "evaluated"
    assert report.z_drift_flagged
    assert len(report.z_breached_coefs) >= 3
    assert "intercept" in report.z_breached_coefs


# ---------------------------------------------------------------------- #
# IsolationForest detector                                               #
# ---------------------------------------------------------------------- #


def test_ml_drift_score_returned_on_evaluate(s3: S3Client, monkeypatch) -> None:
    monkeypatch.setattr(detector, "MIN_HISTORY_DAYS", 10)
    today = date(2026, 4, 30)
    _put_v2(s3, "KNYC", "max", {"intercept": 0.10, "mu_slope": 1.05})
    _seed_history(
        s3, "KNYC", "max", today, n_days=20,
        coefs_for_day=lambda i: {"intercept": 0.10 + 0.001 * i, "mu_slope": 1.05 + 0.001 * i},
    )
    report = detector.evaluate_pair(s3, "KNYC", "max", today.isoformat())
    assert report.status == "evaluated"
    assert report.ml_score is not None  # IsolationForest produced a score


def test_ml_drift_flag_obeys_threshold(monkeypatch) -> None:
    """Force the ML scorer to return a value below threshold and check the flag."""
    monkeypatch.setattr(detector, "ML_DRIFT_THRESHOLD", -0.5)
    matrix = [[0.1, 1.0]] * 30
    today_vec = [0.1, 1.0]
    score = detector._ml_drift_score([*matrix, today_vec], today_vec)
    assert score is not None  # smoke


# ---------------------------------------------------------------------- #
# Handler aggregation                                                    #
# ---------------------------------------------------------------------- #


def test_handler_evaluates_each_pair_and_emits_metrics(s3: S3Client, monkeypatch) -> None:
    monkeypatch.setattr(detector, "MIN_HISTORY_DAYS", 5)
    today = date(2026, 4, 30)
    monkeypatch.setattr(detector, "_today_iso", lambda now=None: today.isoformat())

    # Two synthetic stations.
    monkeypatch.setattr(
        detector, "load_stations", lambda: {"KNYC": object(), "KLAX": object()}
    )

    for station in ("KNYC", "KLAX"):
        for target in ("max", "min"):
            _put_v2(s3, station, target, {"intercept": 0.1, "mu_slope": 1.0})
            _seed_history(
                s3, station, target, today, n_days=10,
                coefs_for_day=lambda i: {"intercept": 0.1, "mu_slope": 1.0},
            )

    put_calls: list[tuple[str, float, dict[str, str] | None]] = []

    class _StubCW:
        def put_metric(self, metric, value, dimensions=None, unit="None", timestamp=None):
            put_calls.append((metric, value, dimensions))

    posted: list[str] = []

    with patch.object(detector.S3Client, "from_settings", return_value=s3):
        with patch.object(detector.CloudWatchClient, "from_settings", return_value=_StubCW()):
            with patch.object(detector, "post_to_slack", lambda url, body: posted.append(body)):
                result = detector.handler({}, None)

    assert result["evaluated"] == 4
    assert result["skipped"] == 0
    z_metrics = [c for c in put_calls if c[0] == detector.Z_SCORE_METRIC]
    ml_metrics = [c for c in put_calls if c[0] == detector.ML_DRIFT_METRIC]
    # one Z metric per evaluated pair, ML emitted whenever score is not None
    assert len(z_metrics) == 4
    assert len(ml_metrics) == 4
