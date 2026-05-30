"""FIX-EMOS-3 — out-of-sample CRPS holdout gate (Lambda refit).

Covers the four documented branches of the gate:

    1. ``swap_when_better``  — old crps 2.0, new 1.5 → persist new (>5% lift)
    2. ``keep_when_marginal`` — old crps 2.0, new 1.95 → keep old (2.5% lift)
    3. ``keep_when_worse``   — old crps 2.0, new 2.5 → keep old
    4. ``first_run``         — no existing v2 blob → swap with `crps_first_run`

The tests deliberately monkey-patch :func:`fit_seasonal` and
:func:`score_v2_holdout_crps` so the gate logic itself is exercised in
isolation from the L-BFGS-B optimiser (which is well-covered elsewhere).
This keeps the assertions deterministic and lets us pin the exact
``crps_old`` / ``crps_new`` numbers called for in the FIX-EMOS-3 plan.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import boto3
import fakeredis
import pytest
from moto import mock_aws

from kalshibot4.agents.emos_refit import main as handler_mod
from kalshibot4.shared.models import EMOSParamsV2, TrainingSample
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

# v2 refit dispatcher (EMOS_REFIT_TIER) was reverted out of src under the v1-only
# decision; the autouse fixture below pins that now-missing flag, so every test here
# fails at setup. Parked (not deleted) pending Phase-2 rebuild.
# strict=False so these auto-flag (xpass) the moment the v2 path is restored. See #133.
pytestmark = pytest.mark.xfail(
    reason="v2 refit dispatcher (EMOS_REFIT_TIER) shelved pending Phase-2 — see #133",
    strict=False,
)

BUCKET = "kb4-fix-emos-3-test"


# --------------------------------------------------------------------- #
# Fixtures                                                              #
# --------------------------------------------------------------------- #


@pytest.fixture
def s3_client() -> Iterator[S3Client]:
    with mock_aws():
        conn = boto3.client("s3", region_name="us-east-1")
        conn.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=conn, bucket=BUCKET)


@pytest.fixture
def redis_client() -> RedisClient:
    handle = fakeredis.FakeRedis(decode_responses=True)
    return RedisClient(conn=handle)


@pytest.fixture(autouse=True)
def _force_v2_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handler_mod, "EMOS_REFIT_TIER", "v2_stage1")
    monkeypatch.setattr(handler_mod, "MIN_SAMPLES", 30)


def _seed_window(s3: S3Client, station: str, target: str, *, days: int = 60) -> None:
    """Seed `days` consecutive TrainingSample rows ending today."""
    reference = datetime.now(UTC)
    for i in range(days):
        day = (reference.date() - timedelta(days=i)).isoformat()
        s3.put_training_sample(
            TrainingSample(
                station=station,
                target=target,
                valid_date=day,
                ensemble_mean=70.0 + 0.1 * i,
                ensemble_std=2.0,
                observation=72.0 + 0.1 * i,
            )
        )


def _seed_existing_v2_blob(
    s3: S3Client,
    redis_client: RedisClient,
    station: str,
    target: str,
    *,
    intercept: float = 0.5,
) -> None:
    """Write an existing v2 payload (lambda_refit source so the provenance
    gate doesn't short-circuit before FIX-EMOS-3 runs)."""
    today = datetime.now(UTC).date().isoformat()
    payload = {
        "schema_version": "2",
        "coefficients": {
            "intercept": intercept,
            "mu_slope": 1.0,
            "sin_doy": 0.0,
            "cos_doy": 0.0,
            "sin_doy2": 0.0,
            "cos_doy2": 0.0,
            "var_intercept": 1.0,
            "var_slope": 1.0,
            "var_sin_doy": 0.0,
            "var_cos_doy": 0.0,
        },
        "feature_spec": [
            "intercept", "mu_slope", "sin_doy", "cos_doy",
            "sin_doy2", "cos_doy2", "var_intercept", "var_slope",
            "var_sin_doy", "var_cos_doy",
        ],
        "regime": None,
        "distribution_family": "gaussian",
        "station": station,
        "target": target,
        "fitted_date": today,
        "training_n": 53,
        "crps_score": 1.234,
        "fallback_from": None,
        "_provenance": {
            "source": "lambda_refit",
            "fitted_date": today,
            "forecast_lead_class": "d1",
        },
    }
    body = json.dumps(payload).encode()
    s3.conn.put_object(
        Bucket=s3.bucket,
        Key=P.emos_params_v2(station, target),
        Body=body,
        ContentType="application/json",
    )


def _patch_clients(
    monkeypatch: pytest.MonkeyPatch,
    s3: S3Client,
    redis_client: RedisClient,
) -> None:
    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))
    monkeypatch.setattr(RedisClient, "from_settings", classmethod(lambda cls: redis_client))
    monkeypatch.setattr(
        handler_mod, "load_stations", lambda: {"KNYC": {"city": "KNYC"}}
    )


def _stub_fit_seasonal(monkeypatch: pytest.MonkeyPatch, *, train_crps: float) -> None:
    """Replace `fit_seasonal` so it returns deterministic params and
    the seasonal-fitter optimiser is bypassed entirely."""

    def _fake_fit(*, ensemble_mean, ensemble_std, doy, observations,
                  station="", target="", fitted_date="",
                  config=None, extra_mu_features=None, extra_var_features=None,
                  old_coefs=None):  # FIX-V2-PRIORS adaptive ridge
        return EMOSParamsV2(
            coefficients={
                "intercept": 99.0,  # distinct from the seeded 0.5 so we can
                "mu_slope": 1.0,    # tell new vs old apart in the JSON.
                "sin_doy": 0.0, "cos_doy": 0.0,
                "sin_doy2": 0.0, "cos_doy2": 0.0,
                "var_intercept": 1.0, "var_slope": 1.0,
                "var_sin_doy": 0.0, "var_cos_doy": 0.0,
            },
            feature_spec=[
                "intercept", "mu_slope", "sin_doy", "cos_doy",
                "sin_doy2", "cos_doy2", "var_intercept", "var_slope",
                "var_sin_doy", "var_cos_doy",
            ],
            station=station,
            target=target,
            fitted_date=fitted_date,
            training_n=len(observations),
            crps_score=float(train_crps),
        )

    monkeypatch.setattr(handler_mod, "fit_seasonal", _fake_fit)


def _stub_score_holdout(
    monkeypatch: pytest.MonkeyPatch,
    *,
    new_crps: float,
    old_crps: float,
) -> None:
    """Replace `score_v2_holdout_crps` so it returns the test-pinned
    pair {new, old} based on whether the input coefficients carry the
    sentinel intercept value (99.0 → fresh fit, 0.5 → seeded existing)."""

    def _fake_score(coefficients, ens_mean, ens_std, doy, obs):
        intercept = float(coefficients.get("intercept", 0.0))
        # Sentinel: the stub `_fake_fit` writes intercept=99.0 for the new
        # coefficients; seeded existing carries intercept=0.5.
        if abs(intercept - 99.0) < 1e-6:
            return float(new_crps)
        return float(old_crps)

    monkeypatch.setattr(handler_mod, "score_v2_holdout_crps", _fake_score)


# --------------------------------------------------------------------- #
# 1. Swap when new fit beats old by >5%                                 #
# --------------------------------------------------------------------- #
def test_holdout_gate_swap_when_better(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _seed_window(s3_client, "KNYC", "max", days=60)
    _seed_existing_v2_blob(s3_client, redis_client, "KNYC", "max", intercept=0.5)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _stub_fit_seasonal(monkeypatch, train_crps=1.4)
    _stub_score_holdout(monkeypatch, new_crps=1.5, old_crps=2.0)

    monkeypatch.setattr(handler_mod, "TARGETS", ("max",))
    result = handler_mod.handler({}, None)

    assert result["station_target_refit"] == 1
    assert result["station_target_kept"] == 0
    raw = s3_client.get_emos_params_v2_raw("KNYC", "max")
    assert raw is not None
    # Swap means the new (sentinel) coefficients land on disk.
    assert raw["coefficients"]["intercept"] == pytest.approx(99.0)
    # FIX-EMOS-3 observability fields persisted.
    assert raw["crps_train"] == pytest.approx(1.4)
    assert raw["crps_holdout"] == pytest.approx(1.5)
    assert raw["holdout_n"] == 7
    assert raw["_provenance"]["holdout_decision"] == "crps_improved"


# --------------------------------------------------------------------- #
# 2. Keep when new fit only marginally improves (<5%)                   #
# --------------------------------------------------------------------- #
def test_holdout_gate_keep_when_marginal(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _seed_window(s3_client, "KNYC", "max", days=60)
    _seed_existing_v2_blob(s3_client, redis_client, "KNYC", "max", intercept=0.5)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _stub_fit_seasonal(monkeypatch, train_crps=1.8)
    # 2.0 → 1.95 = 2.5% improvement, below the 5% gate.
    _stub_score_holdout(monkeypatch, new_crps=1.95, old_crps=2.0)
    monkeypatch.setattr(handler_mod, "TARGETS", ("max",))

    # Capture loguru output via a sink so we can assert the marker line.
    from loguru import logger as _logger
    sink_messages: list[str] = []
    sink_id = _logger.add(lambda msg: sink_messages.append(str(msg)), level="WARNING")
    try:
        result = handler_mod.handler({}, None)
    finally:
        _logger.remove(sink_id)

    assert result["station_target_refit"] == 0
    assert result["station_target_kept"] == 1
    # Old coefficients still on disk (intercept stayed at 0.5 sentinel).
    raw = s3_client.get_emos_params_v2_raw("KNYC", "max")
    assert raw is not None
    assert raw["coefficients"]["intercept"] == pytest.approx(0.5)
    # No FIX-EMOS-3 observability fields written on a `kept` outcome —
    # we deliberately avoid touching the live blob.
    assert "crps_holdout" not in raw or raw.get("crps_holdout") is None
    # Decision was logged with a `crps_no_improvement` marker.
    assert any("crps_no_improvement" in msg for msg in sink_messages), (
        f"expected `crps_no_improvement` log line, got: {sink_messages}"
    )


# --------------------------------------------------------------------- #
# 3. Keep when new fit is strictly worse                                #
# --------------------------------------------------------------------- #
def test_holdout_gate_keep_when_worse(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_window(s3_client, "KNYC", "max", days=60)
    _seed_existing_v2_blob(s3_client, redis_client, "KNYC", "max", intercept=0.5)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _stub_fit_seasonal(monkeypatch, train_crps=2.4)
    _stub_score_holdout(monkeypatch, new_crps=2.5, old_crps=2.0)
    monkeypatch.setattr(handler_mod, "TARGETS", ("max",))

    result = handler_mod.handler({}, None)

    assert result["station_target_refit"] == 0
    assert result["station_target_kept"] == 1
    raw = s3_client.get_emos_params_v2_raw("KNYC", "max")
    assert raw is not None
    # Old coefs preserved.
    assert raw["coefficients"]["intercept"] == pytest.approx(0.5)


# --------------------------------------------------------------------- #
# 4. First-run cold start — no existing v2 blob                         #
# --------------------------------------------------------------------- #
def test_holdout_gate_first_run(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_window(s3_client, "KNYC", "max", days=60)
    # NB: deliberately do NOT seed an existing v2 blob — first-run path.
    _patch_clients(monkeypatch, s3_client, redis_client)
    _stub_fit_seasonal(monkeypatch, train_crps=1.8)
    # `old_crps` value is irrelevant on the first-run branch (it's never
    # consulted because `existing_coefs is None`); pin a sentinel anyway.
    _stub_score_holdout(monkeypatch, new_crps=1.7, old_crps=999.0)
    monkeypatch.setattr(handler_mod, "TARGETS", ("max",))

    from loguru import logger as _logger
    sink_messages: list[str] = []
    sink_id = _logger.add(lambda msg: sink_messages.append(str(msg)), level="INFO")
    try:
        result = handler_mod.handler({}, None)
    finally:
        _logger.remove(sink_id)

    assert result["station_target_refit"] == 1
    assert result["station_target_kept"] == 0
    raw = s3_client.get_emos_params_v2_raw("KNYC", "max")
    assert raw is not None
    # Cold-start swap means the new (sentinel) intercept lands.
    assert raw["coefficients"]["intercept"] == pytest.approx(99.0)
    # `crps_first_run` decision is recorded both in provenance and logs.
    assert raw["_provenance"]["holdout_decision"] == "crps_first_run"
    assert any("crps_first_run" in msg for msg in sink_messages), (
        f"expected `crps_first_run` log line, got: {sink_messages[-3:]}"
    )
    # Observability fields still persisted on cold-start swap.
    assert raw["crps_train"] == pytest.approx(1.8)
    assert raw["crps_holdout"] == pytest.approx(1.7)
    assert raw["holdout_n"] == 7
