"""Tests for the weekly 60-day EMOS deep-refit orchestrator.

Covers:

* ISO week-id formatting (`_iso_week_id`).
* Skip-on-undertrained: when fewer than ``HOLDOUT_DAYS + MIN_SAMPLES``
  training rows exist, ``refit_one`` returns ``status="skipped"`` and
  doesn't write anything to S3.
* First-run: with no prior live coefs, refit_one writes to the weekly
  prefix and returns ``status="first_run"`` (we never claim
  "improvement" without a baseline).
* Improved holdout: when synthetic data makes the new fit beat the old
  by ≥5%, status is ``"improved"`` and the metric is emitted as 1.0.
* Dry-run mode skips the S3 write but still returns the outcome.
* Handler aggregates per-pair outcomes into the result dict.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import boto3
import numpy as np
import pytest
from moto import mock_aws

from kalshibot4.agents.orchestrator import weekly_deep_refit as wdr
from kalshibot4.shared.aws.cloudwatch import KB4_METRIC_NAMESPACE, CloudWatchClient
from kalshibot4.shared.models import TrainingSample
from kalshibot4.shared.s3.client import S3Client

# The v2 weekly-coef S3 methods these tests (and the orchestrator source itself)
# rely on — e.g. S3Client.get_weekly_60d_coefs — were reverted out of src
# (9787dcd). This is dormant v2 machinery, not live; the module collects but fails
# at runtime. Parked (not deleted) pending Phase-2; strict=False auto-flags once
# the path is restored.
pytestmark = pytest.mark.xfail(
    reason="v2 snapshot/coef orchestrator machinery reverted (9787dcd) pending Phase-2 — see #133",
    strict=False,
)

BUCKET = "kb4-weekly-deep-refit-test"


@pytest.fixture
def aws_clients() -> Iterator[tuple[S3Client, CloudWatchClient]]:
    with mock_aws():
        s3_conn = boto3.client("s3", region_name="us-east-1")
        s3_conn.create_bucket(Bucket=BUCKET)
        s3 = S3Client(conn=s3_conn, bucket=BUCKET)

        cw_conn = boto3.client("cloudwatch", region_name="us-east-1")
        cw = CloudWatchClient(conn=cw_conn, namespace=KB4_METRIC_NAMESPACE)
        yield s3, cw


def _seed_training_window(
    s3: S3Client,
    station: str,
    target: str,
    *,
    days: int,
    today: date,
    seed: int = 0,
) -> None:
    """Seed `days` consecutive TrainingSamples ending on `today`.

    Synthetic seasonal data so the v2 fitter has signal to lock onto.
    """
    rng = np.random.default_rng(seed)
    for i in range(days):
        day = today - timedelta(days=days - 1 - i)
        rad = 2 * np.pi * day.timetuple().tm_yday / 365
        mean_val = 75.0 + 4.0 * np.sin(rad) + rng.normal(0, 5)
        std_val = float(np.sqrt(max(0.5, 4.0 + 2.0 * np.cos(rad))))
        true_mu = 75.0 + 4.0 * np.sin(rad)
        obs = float(rng.normal(true_mu, std_val))
        s3.put_training_sample(
            TrainingSample(
                station=station,
                target=target,
                valid_date=day.isoformat(),
                ensemble_mean=float(mean_val),
                ensemble_std=std_val,
                observation=obs,
            )
        )


def test_iso_week_id_format() -> None:
    # 2026-05-04 is a Monday → ISO week 19 of 2026.
    assert wdr._iso_week_id(date(2026, 5, 4)) == "2026-W19"


def test_refit_one_skipped_when_undertrained(
    aws_clients: tuple[S3Client, CloudWatchClient],
) -> None:
    s3, _ = aws_clients
    today = date(2026, 5, 4)
    # Seed only 5 days — well under HOLDOUT_DAYS(7) + MIN_SAMPLES(30).
    _seed_training_window(s3, "KNYC", "max", days=5, today=today)

    outcome = wdr.refit_one(
        station="KNYC",
        target="max",
        s3=s3,
        today=today,
        week_id="2026-W19",
    )
    assert outcome.status == "skipped"
    # Nothing written to the weekly prefix.
    assert s3.get_weekly_60d_coefs("KNYC", "max", "2026-W19") is None


def test_refit_one_first_run_writes_weekly_prefix(
    aws_clients: tuple[S3Client, CloudWatchClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3, _ = aws_clients
    today = date(2026, 5, 4)
    # 60-day window — ample for HOLDOUT_DAYS(7) + seasonal-fitter MIN(50).
    _seed_training_window(s3, "KNYC", "max", days=60, today=today, seed=1)
    monkeypatch.setattr(wdr, "DRY_RUN", False)

    outcome = wdr.refit_one(
        station="KNYC",
        target="max",
        s3=s3,
        today=today,
        week_id="2026-W19",
    )
    assert outcome.status == "first_run"
    assert outcome.training_n > 0

    payload = s3.get_weekly_60d_coefs("KNYC", "max", "2026-W19")
    assert payload is not None
    assert payload["_provenance"]["source"] == "weekly_deep_refit"
    assert payload["_provenance"]["window_days"] == wdr.WEEKLY_WINDOW_DAYS
    assert payload["holdout_n"] == 7
    assert payload["improved"] is False  # first-run never claims improvement


def test_refit_one_dry_run_skips_s3_write(
    aws_clients: tuple[S3Client, CloudWatchClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3, _ = aws_clients
    today = date(2026, 5, 4)
    _seed_training_window(s3, "KSEA", "min", days=60, today=today, seed=2)
    monkeypatch.setattr(wdr, "DRY_RUN", True)

    outcome = wdr.refit_one(
        station="KSEA",
        target="min",
        s3=s3,
        today=today,
        week_id="2026-W19",
    )
    assert outcome.status == "first_run"
    # Dry run: nothing in the weekly prefix.
    assert s3.get_weekly_60d_coefs("KSEA", "min", "2026-W19") is None


def test_refit_one_improvement_against_planted_baseline(
    aws_clients: tuple[S3Client, CloudWatchClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If we plant a deliberately bad baseline (zero coefficients), the
    new fit will beat it by >>5% on the holdout window."""
    import json as _json

    from kalshibot4.shared.s3 import paths as P

    s3, _ = aws_clients
    today = date(2026, 5, 4)
    _seed_training_window(s3, "KORD", "max", days=60, today=today, seed=3)
    monkeypatch.setattr(wdr, "DRY_RUN", False)

    # Plant a baseline at the live v2 key so refit_one's _coerce_coefficients
    # picks it up. All-zero coefficients give crps_holdout_old → very large,
    # which the new fit will trivially beat by >5%.
    bad_baseline = {
        "schema_version": 2,
        "station": "KORD",
        "target": "max",
        "coefficients": {
            "intercept": 0.0,
            "mu_slope": 0.0,
            "var_intercept": 1.0,
        },
        "_provenance": {"source": "test_planted"},
    }
    s3._put_bytes(
        P.emos_params_v2("KORD", "max"),
        _json.dumps(bad_baseline).encode(),
        "application/json",
    )

    outcome = wdr.refit_one(
        station="KORD",
        target="max",
        s3=s3,
        today=today,
        week_id="2026-W19",
    )
    assert outcome.status == "improved"
    assert outcome.crps_holdout_old is not None
    assert outcome.crps_holdout_new is not None
    assert outcome.crps_holdout_new < outcome.crps_holdout_old


def test_handler_aggregates_outcomes(
    aws_clients: tuple[S3Client, CloudWatchClient],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s3, cw = aws_clients
    # Monkey-patch today via datetime override.
    today = date(2026, 5, 4)
    today_dt = datetime.combine(today, datetime.min.time(), tzinfo=UTC)

    # Two stations x two targets. Seed only one pair; the rest skip.
    _seed_training_window(s3, "KNYC", "max", days=60, today=today, seed=4)

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))
    monkeypatch.setattr(
        CloudWatchClient,
        "from_settings",
        classmethod(lambda cls, namespace=KB4_METRIC_NAMESPACE: cw),
    )
    monkeypatch.setattr(
        wdr, "load_stations", lambda: {"KNYC": {}, "KSEA": {}}
    )

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return today_dt

    monkeypatch.setattr(wdr, "datetime", _FrozenDatetime)
    monkeypatch.setattr(wdr, "DRY_RUN", False)

    result = wdr.handler({}, None)
    assert result["week_id"] == "2026-W19"
    assert result["first_run"] == 1  # only KNYC/max has data
    assert result["skipped"] == 3  # KNYC/min, KSEA/max, KSEA/min
    assert result["dry_run"] is False
