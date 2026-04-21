"""Integration tests for `shared.s3.client` using moto-mocked S3.

No live AWS required. Each test gets a fresh bucket.
"""

from __future__ import annotations

from collections.abc import Iterator

import boto3
import pytest
from moto import mock_aws

from kalshibot4.shared.models import (
    AlphaWeightRecord,
    EMOSParams,
    EMOSParamsV2,
    RiskStateSnapshot,
    TradeRecord,
    TrainingSample,
)
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client, _dumps

BUCKET = "kb4-test"


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _trade(trade_id: str = "t1", action: str = "open") -> TradeRecord:
    return TradeRecord(
        trade_id=trade_id,
        ticker="KXHIGHNY-T85",
        station="KNYC",
        side="buy_yes",
        action=action,  # type: ignore[arg-type]
        price_cents=45,
        contracts=5,
        filled_at_utc="2026-04-18T12:00:00+00:00",
        conviction=72,
        edge_pct=0.05,
    )


def test_emos_params_roundtrip(s3: S3Client) -> None:
    params = EMOSParams(a=0.1, b=1.05, c=0.5, d=1.2, station="KNYC", target="max", training_n=30)
    s3.set_emos_params(params)
    out = s3.get_emos_params("KNYC", "max")
    assert out is not None
    assert out.b == 1.05
    assert out.training_n == 30


def test_emos_params_missing_returns_none(s3: S3Client) -> None:
    assert s3.get_emos_params("KNYC", "max") is None


def test_emos_params_v2_roundtrip(s3: S3Client) -> None:
    """v2 params with seasonal coefficients round-trip through S3."""
    params = EMOSParamsV2(
        coefficients={
            "intercept": 0.2,
            "mu_slope": 1.02,
            "sin_doy": 0.1,
            "cos_doy": -0.05,
            "sin_doy2": 0.01,
            "cos_doy2": -0.01,
            "var_intercept": 0.4,
            "var_slope": 1.1,
            "var_sin_doy": 0.02,
            "var_cos_doy": -0.02,
        },
        station="KNYC",
        target="max",
        training_n=365,
    )
    s3.set_emos_params_v2(params)
    out = s3.get_emos_params_v2("KNYC", "max")
    assert out is not None
    assert out.coefficients["mu_slope"] == pytest.approx(1.02)
    assert out.coefficients["sin_doy"] == pytest.approx(0.1)
    assert out.training_n == 365
    # v1 and v2 key families are isolated — v2 write must not show up in v1.
    assert s3.get_emos_params("KNYC", "max") is None


def test_emos_params_v2_missing_returns_none(s3: S3Client) -> None:
    assert s3.get_emos_params_v2("KNYC", "max") is None


def test_emos_params_v2_schema_mismatch_skips(s3: S3Client) -> None:
    s3.conn.put_object(
        Bucket=BUCKET,
        Key=P.emos_params_v2("KNYC", "max"),
        Body=b'{"coefficients":{"intercept":0,"mu_slope":1},"station":"KNYC",'
        b'"target":"max","schema_version":"0"}',
        ContentType="application/json",
    )
    assert s3.get_emos_params_v2("KNYC", "max") is None


def test_alpha_weights_roundtrip(s3: S3Client) -> None:
    weights = {
        "gumbel_tail_no": AlphaWeightRecord(signal_id="gumbel_tail_no", weight=0.35, ic=0.12),
        "microstructure": AlphaWeightRecord(signal_id="microstructure", weight=0.15),
    }
    s3.put_alpha_weights(weights)
    out = s3.get_alpha_weights()
    assert set(out.keys()) == {"gumbel_tail_no", "microstructure"}
    assert out["gumbel_tail_no"].weight == 0.35
    assert out["gumbel_tail_no"].ic == 0.12


def test_alpha_weights_missing_returns_empty(s3: S3Client) -> None:
    assert s3.get_alpha_weights() == {}


def test_alpha_report_roundtrip(s3: S3Client) -> None:
    md = "# Alpha Mining Report 2026-04-18\n\nTop signal: `gumbel_tail_no` (IC=0.12)\n"
    s3.put_alpha_report("2026-04-18", md)
    out = s3.get_alpha_report("2026-04-18")
    assert out == md


def test_alpha_report_content_type(s3: S3Client) -> None:
    s3.put_alpha_report("2026-04-18", "# report")
    head = s3.conn.head_object(Bucket=BUCKET, Key=P.alpha_report("2026-04-18"))
    assert head["ContentType"] == "text/markdown"


def test_risk_state_roundtrip(s3: S3Client) -> None:
    snap = RiskStateSnapshot(
        snapshot_utc="2026-04-18T12:00:00+00:00",
        bankroll_cents=12_345,
        daily_pnl_cents=-500,
        weekly_pnl_cents=1_200,
        consecutive_losses=1,
        city_deployed_cents={"NY": 500, "MIA": 300},
        city_date_brackets={"NY:2026-04-18": 2},
    )
    s3.put_risk_state(snap, "2026-04-18")
    out = s3.get_risk_state("2026-04-18")
    assert out is not None
    assert out.bankroll_cents == 12_345
    assert out.city_deployed_cents["NY"] == 500


def test_trade_history_append_and_read(s3: S3Client) -> None:
    s3.append_trade_record(_trade("t1"), "2026-04-18")
    s3.append_trade_record(_trade("t2", action="close"), "2026-04-18")
    s3.append_trade_record(_trade("t3"), "2026-04-18")
    out = s3.read_trade_history("2026-04-18")
    assert [r.trade_id for r in out] == ["t1", "t2", "t3"]
    assert out[1].action == "close"


def test_trade_history_missing_returns_empty(s3: S3Client) -> None:
    assert s3.read_trade_history("2026-04-18") == []


def test_trade_history_jsonl_content_type(s3: S3Client) -> None:
    s3.append_trade_record(_trade(), "2026-04-18")
    head = s3.conn.head_object(Bucket=BUCKET, Key=P.trade_history("2026-04-18"))
    assert head["ContentType"] == "application/x-ndjson"


def test_schema_version_mismatch_skips(s3: S3Client) -> None:
    s3.conn.put_object(
        Bucket=BUCKET,
        Key=P.emos_params("KNYC", "max"),
        Body=b'{"a":0,"b":1,"c":0,"d":1,"station":"KNYC","target":"max","schema_version":"0"}',
        ContentType="application/json",
    )
    assert s3.get_emos_params("KNYC", "max") is None


def test_dumps_helper_carries_schema_version() -> None:
    payload = _dumps(EMOSParams(a=0, b=1, c=0, d=1, station="KNYC", target="max"))
    assert '"schema_version":"1"' in payload


# ---------- Training samples ----------


def _sample(
    date: str,
    *,
    station: str = "KNYC",
    target: str = "max",
    mean: float = 70.0,
    std: float = 2.0,
    obs: float | None = 72.0,
) -> TrainingSample:
    return TrainingSample(
        station=station,
        target=target,
        valid_date=date,
        ensemble_mean=mean,
        ensemble_std=std,
        observation=obs,
    )


def test_training_sample_roundtrip(s3: S3Client) -> None:
    sample = _sample("2026-04-10", mean=71.5, std=1.8, obs=73.0)
    s3.put_training_sample(sample)
    out = s3.get_training_sample("KNYC", "max", "2026-04-10")
    assert out is not None
    assert out.ensemble_mean == 71.5
    assert out.observation == 73.0
    assert out.valid_date == "2026-04-10"


def test_training_sample_missing_returns_none(s3: S3Client) -> None:
    assert s3.get_training_sample("KNYC", "max", "2026-04-10") is None


def test_training_sample_allows_null_observation(s3: S3Client) -> None:
    s3.put_training_sample(_sample("2026-04-11", obs=None))
    out = s3.get_training_sample("KNYC", "max", "2026-04-11")
    assert out is not None
    assert out.observation is None


def test_list_training_samples_filters_by_date_range(s3: S3Client) -> None:
    for d in ["2026-04-01", "2026-04-05", "2026-04-10", "2026-04-15", "2026-04-20"]:
        s3.put_training_sample(_sample(d))
    # Inclusive on both bounds
    out = s3.list_training_samples("KNYC", "max", "2026-04-05", "2026-04-15")
    dates = [s.valid_date for s in out]
    assert dates == ["2026-04-05", "2026-04-10", "2026-04-15"]


def test_list_training_samples_skips_missing_observations(s3: S3Client) -> None:
    s3.put_training_sample(_sample("2026-04-10", obs=72.0))
    s3.put_training_sample(_sample("2026-04-11", obs=None))
    s3.put_training_sample(_sample("2026-04-12", obs=73.5))
    out = s3.list_training_samples("KNYC", "max", "2026-04-01", "2026-04-30")
    dates = [s.valid_date for s in out]
    assert dates == ["2026-04-10", "2026-04-12"]


def test_list_training_samples_respects_station_target_scoping(s3: S3Client) -> None:
    s3.put_training_sample(_sample("2026-04-10", station="KNYC", target="max"))
    s3.put_training_sample(_sample("2026-04-10", station="KNYC", target="min"))
    s3.put_training_sample(_sample("2026-04-10", station="KMIA", target="max"))
    out = s3.list_training_samples("KNYC", "max", "2026-04-01", "2026-04-30")
    assert len(out) == 1
    assert out[0].station == "KNYC"
    assert out[0].target == "max"


def test_list_training_samples_empty_when_nothing_seeded(s3: S3Client) -> None:
    assert s3.list_training_samples("KNYC", "max", "2026-01-01", "2026-12-31") == []
