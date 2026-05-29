"""Tests for the EMOS candidate->verify->promote flow (FIX-EMOS-9).

The promotion logic lives in ``scripts/lambda/calibration_audit/lambda_function.py``.
That directory name (``lambda``) is a Python keyword, so the module cannot be
imported via a dotted path — we load it by file path with importlib (the same
pattern used by ``tests/scripts/backfill/``).

The orchestrators take injected ``S3Client`` + ``RedisClient`` so we exercise the
real CRPS / climatology-baseline reuse against moto + fakeredis — no AWS calls,
no prod Redis/S3 writes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import boto3
import fakeredis
import numpy as np
from moto import mock_aws

REPO_ROOT = Path(__file__).resolve().parents[2]
# The promotion code lazily imports ``scripts.backtest.baselines``; ensure the
# repo root is importable so that resolves regardless of test ordering.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kalshibot4.shared.models import EMOSParams  # noqa: E402
from kalshibot4.shared.redis.client import RedisClient  # noqa: E402
from kalshibot4.shared.s3.client import S3Client  # noqa: E402

_LAMBDA_PATH = REPO_ROOT / "scripts" / "lambda" / "calibration_audit" / "lambda_function.py"
_spec = importlib.util.spec_from_file_location("calibration_audit_lambda", str(_LAMBDA_PATH))
laf = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(laf)


# --------------------------------------------------------------------------- #
# Pure decision — the three acceptance cases + edges                          #
# --------------------------------------------------------------------------- #


def test_decide_worse_crps_not_promoted() -> None:
    promote, reason = laf._decide_promotion(
        candidate_crps=2.0, canonical_crps=1.0, baseline_crps=3.0,
        gate_enabled=True, force=False,
    )
    assert promote is False
    assert reason == "not_better_than_canonical"


def test_decide_better_and_beats_baseline_promoted() -> None:
    promote, reason = laf._decide_promotion(
        candidate_crps=0.8, canonical_crps=1.0, baseline_crps=1.5,
        gate_enabled=True, force=False,
    )
    assert promote is True
    assert reason == "passed"


def test_decide_force_override_promotes_despite_worse_crps() -> None:
    promote, reason = laf._decide_promotion(
        candidate_crps=9.0, canonical_crps=1.0, baseline_crps=1.0,
        gate_enabled=True, force=True,
    )
    assert promote is True
    assert reason == "force_override"


def test_decide_fails_baseline_not_promoted() -> None:
    # Beats canonical (1.2 < 2.0) but NOT the naive baseline (1.2 !< 1.0).
    promote, reason = laf._decide_promotion(
        candidate_crps=1.2, canonical_crps=2.0, baseline_crps=1.0,
        gate_enabled=True, force=False,
    )
    assert promote is False
    assert reason == "fails_baseline"


def test_decide_gate_disabled_not_promoted() -> None:
    promote, reason = laf._decide_promotion(
        candidate_crps=0.1, canonical_crps=1.0, baseline_crps=1.0,
        gate_enabled=False, force=False,
    )
    assert promote is False
    assert reason == "gate_disabled"


def test_decide_first_fit_no_canonical_promotes_if_beats_baseline() -> None:
    promote, reason = laf._decide_promotion(
        candidate_crps=0.5, canonical_crps=None, baseline_crps=1.0,
        gate_enabled=True, force=False,
    )
    assert promote is True
    assert reason == "passed"


# --------------------------------------------------------------------------- #
# Integration — promote_one with injected holdout, moto S3 + fakeredis         #
# --------------------------------------------------------------------------- #

# Holdout where the observation tracks the ensemble mean: an (a=0, b=1) EMOS fit
# is near-perfect, a constant (b=0, mu=50) fit is badly biased.
_MEANS = np.array([70.0, 72.0, 68.0, 75.0, 71.0, 69.0])
_STDS = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
_OBS = np.array([70.0, 72.0, 68.0, 75.0, 71.0, 69.0])
# Training obs centred far from the holdout (~50 vs ~70) so the climatology
# baseline is badly biased — any competent fit beats it.
_TRAIN_OBS = np.array([48.0, 52.0, 49.0, 51.0, 50.0, 50.0])


def _s3client() -> S3Client:
    conn = boto3.client("s3", region_name="us-east-1")
    conn.create_bucket(Bucket="test-bucket")
    return S3Client(conn=conn, bucket="test-bucket")


def _redis() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


def _good(station: str = "KNYC", target: str = "max") -> EMOSParams:
    """mu = ensemble_mean (tracks obs) -> low CRPS."""
    return EMOSParams(a=0.0, b=1.0, c=1.0, d=1.0, station=station, target=target,
                      training_n=300, crps_score=0.5)


def _slightly_off(station: str = "KNYC", target: str = "max") -> EMOSParams:
    """mu = ensemble_mean + 5 -> beats the biased baseline but not a perfect fit."""
    return EMOSParams(a=5.0, b=1.0, c=1.0, d=1.0, station=station, target=target,
                      training_n=300, crps_score=3.0)


def _bad(station: str = "KNYC", target: str = "max") -> EMOSParams:
    """mu = 50 constant -> badly biased against obs ~70."""
    return EMOSParams(a=50.0, b=0.0, c=1.0, d=1.0, station=station, target=target,
                      training_n=300, crps_score=9.0)


@mock_aws
def test_promote_one_promotes_better_candidate() -> None:
    s3, rc = _s3client(), _redis()
    station, target = "KNYC", "max"
    rc.set_emos_params_candidate(_good(station, target))  # latest candidate (good)
    s3.set_emos_params(_bad(station, target))             # canonical (bad)

    decision = laf.promote_one(
        station, target, s3, rc, holdout=(_MEANS, _STDS, _OBS), train_obs=_TRAIN_OBS
    )

    assert decision["promoted"] is True
    assert decision["reason"] == "passed"
    assert decision["candidate_crps"] < decision["canonical_crps"]
    assert decision["candidate_crps"] < decision["baseline_crps"]
    # Canonical now equals the candidate, in BOTH S3 and Redis.
    assert s3.get_emos_params(station, target).b == 1.0
    assert rc.get_emos_params(station, target).b == 1.0


@mock_aws
def test_promote_one_keeps_canonical_when_candidate_worse() -> None:
    s3, rc = _s3client(), _redis()
    station, target = "KNYC", "max"
    rc.set_emos_params_candidate(_slightly_off(station, target))  # candidate (worse)
    s3.set_emos_params(_good(station, target))                    # canonical (better)

    decision = laf.promote_one(
        station, target, s3, rc, holdout=(_MEANS, _STDS, _OBS), train_obs=_TRAIN_OBS
    )

    assert decision["promoted"] is False
    assert decision["reason"] in ("not_better_than_canonical", "fails_baseline")
    # Canonical is untouched — still the better (b=1, a=0) fit.
    canon = s3.get_emos_params(station, target)
    assert canon.a == 0.0 and canon.b == 1.0


@mock_aws
def test_promote_one_force_override_recovers_stranded_candidate() -> None:
    s3, rc = _s3client(), _redis()
    station, target = "KNYC", "max"
    ts = "20260529T120000Z"
    # A candidate that would FAIL the gate, parked at a specific S3 timestamp.
    s3.set_emos_params_candidate(_bad(station, target), ts)
    s3.set_emos_params(_good(station, target))  # better canonical currently live

    decision = laf.promote_one(
        station, target, s3, rc, candidate_timestamp=ts, force=True
    )

    assert decision["promoted"] is True
    assert decision["reason"] == "force_override"
    # Forced candidate (b=0) is now canonical in S3 + Redis.
    assert s3.get_emos_params(station, target).b == 0.0
    assert rc.get_emos_params(station, target).b == 0.0


@mock_aws
def test_promote_one_no_candidate_is_noop() -> None:
    s3, rc = _s3client(), _redis()
    decision = laf.promote_one("KNYC", "max", s3, rc, holdout=(_MEANS, _STDS, _OBS))
    assert decision["promoted"] is False
    assert decision["reason"] == "no_candidate"
    assert s3.get_emos_params("KNYC", "max") is None


@mock_aws
def test_promote_all_candidates_force_recovers_whole_run() -> None:
    # Whole-run force recovery: candidates for multiple pairs written under ONE
    # shared run timestamp must ALL be promotable by that single --force-timestamp.
    s3, rc = _s3client(), _redis()
    ts = "20260529T120000Z"
    pairs = [("KNYC", "max"), ("KNYC", "min")]
    s3.set_emos_params_candidate(_bad("KNYC", "max"), ts)
    s3.set_emos_params_candidate(_bad("KNYC", "min"), ts)

    summary = laf.promote_all_candidates(
        s3=s3, redis_client=rc, force_timestamp=ts, pairs=pairs
    )

    assert summary["promoted"] == 2  # both pairs recovered by the one timestamp
    assert s3.get_emos_params("KNYC", "max") is not None
    assert s3.get_emos_params("KNYC", "min") is not None


@mock_aws
def test_promote_all_candidates_gate_disabled_is_noop() -> None:
    s3, rc = _s3client(), _redis()
    rc.set_emos_params_candidate(_good())
    summary = laf.promote_all_candidates(
        s3=s3, redis_client=rc, gate_enabled=False, pairs=[("KNYC", "max")]
    )
    assert summary["promoted"] == 0
    assert summary["gate_enabled"] is False
    assert s3.get_emos_params("KNYC", "max") is None  # nothing promoted


# --------------------------------------------------------------------------- #
# P0.7 — promotion-result metric emit (the #131 / kb4-promotion-stalled detector)
# --------------------------------------------------------------------------- #


def _emitted_values(mock_cw):
    """{MetricName: Value} from the single put_metric_data call."""
    kwargs = mock_cw.put_metric_data.call_args.kwargs
    assert kwargs["Namespace"] == laf.METRIC_NAMESPACE
    return {m["MetricName"]: m["Value"] for m in kwargs["MetricData"]}


def test_emit_promotion_metrics_healthy_run(monkeypatch) -> None:
    from unittest.mock import MagicMock

    mock_cw = MagicMock()
    monkeypatch.setattr(laf, "_cw", mock_cw)
    laf._emit_promotion_metrics({"promoted": 3, "skipped": 5, "gate_enabled": True})
    vals = _emitted_values(mock_cw)
    assert vals["EmosPromotionRan"] == 1.0
    assert vals["EmosPromotedCount"] == 3.0


def test_emit_promotion_metrics_errored_run_sets_ran_zero(monkeypatch) -> None:
    """The #131 mode: kalshibot4 not importable -> handler passes {'error': ...}
    -> EmosPromotionRan=0 so the breaching alarm fires."""
    from unittest.mock import MagicMock

    mock_cw = MagicMock()
    monkeypatch.setattr(laf, "_cw", mock_cw)
    laf._emit_promotion_metrics({"error": "cannot import name 'RedisClient'"})
    vals = _emitted_values(mock_cw)
    assert vals["EmosPromotionRan"] == 0.0
    assert vals["EmosPromotedCount"] == 0.0


def test_emit_promotion_metrics_gate_disabled_noop_still_ran(monkeypatch) -> None:
    """A gate-disabled no-op is a healthy (intentional) outcome, not a failure —
    EmosPromotionRan stays 1 (the machinery worked)."""
    from unittest.mock import MagicMock

    mock_cw = MagicMock()
    monkeypatch.setattr(laf, "_cw", mock_cw)
    laf._emit_promotion_metrics({"promoted": 0, "skipped": 0, "gate_enabled": False})
    vals = _emitted_values(mock_cw)
    assert vals["EmosPromotionRan"] == 1.0
    assert vals["EmosPromotedCount"] == 0.0


def test_emit_promotion_metrics_swallows_cloudwatch_error(monkeypatch) -> None:
    """Telemetry must never break the audit — a put_metric_data failure is logged,
    not raised."""
    from unittest.mock import MagicMock

    mock_cw = MagicMock()
    mock_cw.put_metric_data.side_effect = RuntimeError("throttled")
    monkeypatch.setattr(laf, "_cw", mock_cw)
    # Must not raise.
    laf._emit_promotion_metrics({"promoted": 1})
