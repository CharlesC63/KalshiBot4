"""FIX-EMOS-9: emos_refit `_refit_one` writes a CANDIDATE under the promotion
gate (default) and falls back to a direct canonical write when the gate is off.

Independent of ``test_handler.py`` (which targets a different, v2-dispatcher
``main.py`` API not present in this checkout). Uses moto S3 + fakeredis and
monkeypatches the fetch/fit so no real training data or optimiser is needed.
"""

from __future__ import annotations

import boto3
import fakeredis
import numpy as np
from moto import mock_aws

from kalshibot4.agents.emos_refit import main
from kalshibot4.shared.config.settings import settings as kb4_settings
from kalshibot4.shared.models import EMOSParams
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client


def _s3client() -> S3Client:
    conn = boto3.client("s3", region_name="us-east-1")
    conn.create_bucket(Bucket="test-bucket")
    return S3Client(conn=conn, bucket="test-bucket")


def _redis() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


def _patch_fit(monkeypatch) -> None:
    """Skip the real S3 fetch + L-BFGS-B fit; return fixed arrays + params."""
    n = main.MIN_TRAINING_SAMPLES + 3
    means = np.full(n, 70.0)
    stds = np.full(n, 2.0)
    obs = np.full(n, 70.5)
    monkeypatch.setattr(main, "fetch_training_arrays", lambda s3, st, tg: (means, stds, obs))
    monkeypatch.setattr(
        main,
        "fit",
        lambda means, stds, obs, station, target: EMOSParams(
            a=0.2, b=0.98, c=1.0, d=1.0, station=station, target=target,
            training_n=len(obs), crps_score=1.0,
        ),
    )


@mock_aws
def test_refit_writes_candidate_when_gate_enabled(monkeypatch) -> None:
    monkeypatch.setattr(kb4_settings, "PROMOTION_GATE_ENABLED", True)
    _patch_fit(monkeypatch)
    s3, rc = _s3client(), _redis()

    out = main._refit_one("KNYC", "max", s3, rc)

    assert out == "refit"
    # Candidate written; canonical untouched (Redis).
    assert rc.get_emos_params_candidate("KNYC", "max") is not None
    assert rc.get_emos_params("KNYC", "max") is None
    # Canonical untouched (S3); a timestamped candidate blob exists.
    assert s3.get_emos_params("KNYC", "max") is None
    listing = s3.conn.list_objects_v2(Bucket="test-bucket", Prefix="emos_params_candidate/")
    assert listing.get("KeyCount", 0) >= 1


@mock_aws
def test_refit_writes_canonical_when_gate_disabled(monkeypatch) -> None:
    monkeypatch.setattr(kb4_settings, "PROMOTION_GATE_ENABLED", False)
    _patch_fit(monkeypatch)
    s3, rc = _s3client(), _redis()

    out = main._refit_one("KNYC", "max", s3, rc)

    assert out == "refit"
    # Legacy behaviour: canonical written, no candidate anywhere.
    assert rc.get_emos_params("KNYC", "max") is not None
    assert rc.get_emos_params_candidate("KNYC", "max") is None
    assert s3.get_emos_params("KNYC", "max") is not None
    listing = s3.conn.list_objects_v2(Bucket="test-bucket", Prefix="emos_params_candidate/")
    assert listing.get("KeyCount", 0) == 0


@mock_aws
def test_refit_one_uses_shared_run_timestamp(monkeypatch) -> None:
    # handler() threads ONE run timestamp into every _refit_one; both pairs of a
    # run must land under the single emos_params_candidate/<ts>/ prefix so one
    # --force-timestamp recovers the whole run.
    monkeypatch.setattr(kb4_settings, "PROMOTION_GATE_ENABLED", True)
    _patch_fit(monkeypatch)
    s3, rc = _s3client(), _redis()
    ts = "20260529T120000Z"

    main._refit_one("KNYC", "max", s3, rc, candidate_ts=ts)
    main._refit_one("KNYC", "min", s3, rc, candidate_ts=ts)

    assert s3.get_emos_params_candidate(ts, "KNYC", "max") is not None
    assert s3.get_emos_params_candidate(ts, "KNYC", "min") is not None
    listing = s3.conn.list_objects_v2(
        Bucket="test-bucket", Prefix=f"emos_params_candidate/{ts}/"
    )
    assert listing.get("KeyCount", 0) == 2


def test_candidate_redis_roundtrip() -> None:
    rc = _redis()
    p = EMOSParams(a=0.1, b=0.9, c=1.0, d=1.0, station="KDEN", target="min",
                   training_n=200, crps_score=2.0)
    assert rc.get_emos_params_candidate("KDEN", "min") is None
    rc.set_emos_params_candidate(p)
    got = rc.get_emos_params_candidate("KDEN", "min")
    assert got is not None
    assert got.a == 0.1 and got.training_n == 200
    # Candidate write must NOT populate the canonical key.
    assert rc.get_emos_params("KDEN", "min") is None


@mock_aws
def test_candidate_s3_roundtrip() -> None:
    s3 = _s3client()
    p = EMOSParams(a=0.1, b=0.9, c=1.0, d=1.0, station="KDEN", target="min",
                   training_n=200, crps_score=2.0)
    ts = "20260529T120000Z"
    assert s3.get_emos_params_candidate(ts, "KDEN", "min") is None
    s3.set_emos_params_candidate(p, ts)
    got = s3.get_emos_params_candidate(ts, "KDEN", "min")
    assert got is not None and got.a == 0.1
    assert s3.get_emos_params("KDEN", "min") is None  # canonical untouched
