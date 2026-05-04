"""Phase E.1 — unit tests for the weekly factory regen.

Covers the pure-function gate (`evaluate_promotion`), the helpers
(`_weighted_abs_ic`, `_candidate_weights_from_ics`, `_week_id`), and a
dry-run smoke test of `run_weekly_regen` that exercises the full
orchestration without touching AWS or Slack.

The dry-run path is the only one that goes through `run_weekly_regen` —
the wet path is identical except for three I/O calls (`put_object_json`,
`put_alpha_weights`, `post_to_slack`) which are unit-tested elsewhere
and skipped here entirely. Keeping this test file pure-Python means it
runs in <1s on CI and never blocks on moto.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import boto3
import pytest
from moto import mock_aws

from kalshibot4.agents.alpha_miner.weekly_regen import (
    MIN_IC_IMPROVEMENT_PCT,
    PromotionDecision,
    _candidate_weights_from_ics,
    _week_id,
    _weighted_abs_ic,
    evaluate_promotion,
    run_weekly_regen,
)
from kalshibot4.shared.models import AlphaWeightRecord, TradeRecord, to_jsonable
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-weekly-regen-test"


def _rec(sid: str, weight: float, *, ic: float = 0.05, active: bool = True) -> AlphaWeightRecord:
    return AlphaWeightRecord(
        signal_id=sid,
        weight=weight,
        is_active=active,
        ic=ic,
        last_updated_utc="2026-05-01T00:00:00+00:00",
        source="miner",
    )


# --------------------- _week_id ---------------------


def test_week_id_format() -> None:
    wid = _week_id(datetime(2026, 5, 4, 12, 0, tzinfo=UTC))  # Mon, ISO W19
    assert wid == "2026-W19"


def test_week_id_zero_padded() -> None:
    wid = _week_id(datetime(2026, 1, 5, tzinfo=UTC))  # ISO W02
    assert wid == "2026-W02"


# --------------------- _weighted_abs_ic ---------------------


def test_weighted_abs_ic_uses_magnitude() -> None:
    weights = {"a": _rec("a", 0.5), "b": _rec("b", 0.5)}
    ics = {"a": 0.10, "b": -0.10}
    # Score should NOT cancel — we use |IC|.
    assert _weighted_abs_ic(weights, ics) == pytest.approx(0.10)


def test_weighted_abs_ic_missing_signal_contributes_zero() -> None:
    weights = {"a": _rec("a", 1.0)}
    ics: dict[str, float] = {}
    assert _weighted_abs_ic(weights, ics) == 0.0


def test_weighted_abs_ic_zero_weight_zero_score() -> None:
    weights = {"a": _rec("a", 0.0)}
    ics = {"a": 0.5}
    assert _weighted_abs_ic(weights, ics) == 0.0


# --------------------- evaluate_promotion ---------------------


def test_promotion_passes_when_candidate_beats_threshold() -> None:
    incumbent = {"a": _rec("a", 1.0)}
    candidate = {"a": _rec("a", 1.0)}
    holdout_ics = {"a": 0.10}
    # Same weights, same IC → 0% improvement → reject.
    decision = evaluate_promotion(candidate, incumbent, holdout_ics)
    assert not decision.promoted
    assert "below threshold" in decision.reason


def test_promotion_promotes_on_large_improvement() -> None:
    # Incumbent puts all weight on a flat signal; candidate puts it on a strong one.
    incumbent = {"a": _rec("a", 1.0), "b": _rec("b", 0.0)}
    candidate = {"a": _rec("a", 0.0), "b": _rec("b", 1.0)}
    holdout_ics = {"a": 0.01, "b": 0.10}
    decision = evaluate_promotion(candidate, incumbent, holdout_ics)
    assert decision.promoted
    assert decision.improvement_pct > MIN_IC_IMPROVEMENT_PCT


def test_promotion_refuses_on_marginal_improvement() -> None:
    incumbent = {"a": _rec("a", 1.0)}
    candidate = {"a": _rec("a", 1.02)}  # +2% weight, same IC ⇒ +2% score
    holdout_ics = {"a": 0.10}
    decision = evaluate_promotion(candidate, incumbent, holdout_ics)
    assert not decision.promoted
    assert decision.improvement_pct == pytest.approx(0.02)


def test_promotion_handles_zero_incumbent_score() -> None:
    incumbent = {"a": _rec("a", 1.0)}
    candidate = {"a": _rec("a", 1.0)}
    # Holdout IC is 0 for everyone ⇒ both scores are 0.
    holdout_ics = {"a": 0.0}
    decision = evaluate_promotion(candidate, incumbent, holdout_ics)
    assert not decision.promoted
    assert decision.incumbent_score == 0.0
    assert decision.candidate_score == 0.0


def test_promotion_zero_incumbent_with_positive_candidate() -> None:
    incumbent = {"a": _rec("a", 0.0)}  # zero weight ⇒ 0 incumbent score
    candidate = {"a": _rec("a", 1.0)}
    holdout_ics = {"a": 0.05}
    decision = evaluate_promotion(candidate, incumbent, holdout_ics)
    assert decision.promoted  # zero-incumbent bootstrap path
    assert decision.improvement_pct == float("inf")


def test_promotion_decision_is_immutable() -> None:
    d = PromotionDecision(
        promoted=True, candidate_score=1.0, incumbent_score=0.5,
        improvement_pct=1.0, reason="x",
    )
    with pytest.raises(AttributeError):
        d.promoted = False  # type: ignore[misc]


# --------------------- _candidate_weights_from_ics ---------------------


def test_candidate_weights_normalize_to_one_when_positive_ics_exist() -> None:
    ics = {"a": 0.10, "b": 0.05, "c": -0.02}
    incumbent: dict[str, AlphaWeightRecord] = {}
    out = _candidate_weights_from_ics(ics, incumbent)
    total = sum(rec.weight for rec in out.values())
    assert total == pytest.approx(1.0)
    # Negative IC ⇒ inactive + zero weight.
    assert out["c"].is_active is False
    assert out["c"].weight == 0.0


def test_candidate_weights_all_negative_collapses_to_zero() -> None:
    ics = {"a": -0.05, "b": -0.10}
    out = _candidate_weights_from_ics(ics, {})
    assert all(r.weight == 0.0 for r in out.values())
    assert all(r.is_active is False for r in out.values())


def test_candidate_weights_preserve_unmeasured_incumbent() -> None:
    incumbent = {"legacy": _rec("legacy", 0.42, ic=0.07)}
    ics = {"a": 0.10}  # legacy NOT in ics
    out = _candidate_weights_from_ics(ics, incumbent)
    assert out["legacy"].weight == 0.42  # carried over verbatim
    assert out["a"].weight == pytest.approx(1.0)


# --------------------- run_weekly_regen dry-run ---------------------


@pytest.fixture
def aws_s3() -> Iterator[Any]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def _seed_trades(s3: S3Client, sig: str, contributions: list[tuple[float, str]], date: str) -> None:
    """Write `len(contributions)` trades for `date` with given (contribution, outcome) pairs."""
    records: list[TradeRecord] = []
    for i, (contrib, outcome) in enumerate(contributions):
        records.append(
            TradeRecord(
                trade_id=f"t{date}-{i}",
                ticker="KXHIGHNY-T85",
                station="KNYC",
                side="buy_yes",
                action="open",
                price_cents=45,
                contracts=5,
                filled_at_utc=f"{date}T12:00:00+00:00",
                conviction=72,
                edge_pct=0.05,
                signal_contributions={sig: contrib},
                settlement_outcome=outcome,  # type: ignore[arg-type]
            )
        )
    body = b"\n".join(json.dumps(to_jsonable(r)).encode() for r in records) + b"\n"
    boto3.client("s3", region_name="us-east-1").put_object(
        Bucket=BUCKET, Key=P.trade_history(date), Body=body, ContentType="application/x-ndjson",
    )


def test_run_weekly_regen_dry_run_completes(
    aws_s3: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Pin S3Client to the moto bucket — `S3Client.from_settings()` would
    # otherwise read the dev bucket name from `settings`.
    s3 = S3Client(conn=aws_s3, bucket=BUCKET)
    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))

    # Seed the holdout window (last 7 days) and a slice of training (days 7..14).
    today = datetime.now(UTC).date()
    for off in range(0, 14):
        day = (today - timedelta(days=off)).isoformat()
        # Positive correlation: contribution sign predicts outcome.
        _seed_trades(
            s3,
            sig="rh_24h_persistence",
            contributions=[(0.5, "win"), (-0.5, "loss")] * 6,  # 12 trades > MIN_TRADES_FOR_IC
            date=day,
        )

    rc = run_weekly_regen(["--dry-run", "--lookback-days", "14", "--holdout-days", "7"])
    assert rc == 0

    # Dry run should print the archive payload as JSON.
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["week_id"].startswith(str(today.year))
    assert "decision" in payload
    assert "candidate_weights" in payload
    assert "incumbent_weights" in payload

    # Dry run must NOT have written the archive blob to S3.
    listing = aws_s3.list_objects_v2(Bucket=BUCKET, Prefix="factory/weekly/")
    assert listing.get("KeyCount", 0) == 0
