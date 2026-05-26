"""Cross-agent integration test — validates the Wave 1 data-flow contracts.

Exercises the plan's 6 integration checkpoints against a shared fakeredis +
moto S3 pair, so every agent sees the same hot state that production would.

  1. Agent 3 writes EMOS params to S3 + Redis -> Agent 1 can read them.
  2. Agent 1 writes calibrated forecast + METAR -> Agent 2 reads them.
  3. Agent 4 writes alpha_weights to S3 + Redis -> Agent 2 can read them.
  4. Agent 2 appends TradeRecord to trades_log -> Agent 5 reads them.
  5. Agent 5 adjusts alpha_weight in Redis -> Agent 2 sees the new weight.
  6. Agent 3 writes TrainingSample to S3 -> round-trips through the contract.

Does NOT spin up docker-compose: the checkpoints are contract-level, so
fakeredis + moto is sufficient to catch wiring regressions. Real end-to-end
staging runs belong in Wave 2 (48h DRY_RUN soak).
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import boto3
import fakeredis
import pytest
from moto import mock_aws

from kalshibot4.agents.decay_monitor import ic_computer, weight_adjuster
from kalshibot4.shared.models import (
    AlphaWeightRecord,
    CalibratedForecast,
    EMOSParams,
    MetarObs,
    TradeRecord,
    TrainingSample,
)
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kalshibot4-integration-test"


@pytest.fixture
def aws_s3() -> Iterator[Any]:
    with mock_aws():
        conn = boto3.client("s3", region_name="us-east-1")
        conn.create_bucket(Bucket=BUCKET)
        yield conn


@pytest.fixture
def s3(aws_s3: Any) -> S3Client:
    return S3Client(conn=aws_s3, bucket=BUCKET)


@pytest.fixture
def redis() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


# ---- 1 & 2: Agent 3 -> Agent 1 -> Agent 2 forecast flow ---------------------


def test_emos_params_flow_agent3_to_agent1(s3: S3Client, redis: RedisClient) -> None:
    """Agent 3 publishes EMOSParams; Agent 1 picks them up from Redis (hot)
    and from S3 (fallback when Redis misses)."""
    params = EMOSParams(
        a=0.2, b=1.05, c=0.8, d=1.1,
        station="KNYC", target="max",
        fitted_date="2026-04-18", training_n=30, crps_score=2.4,
    )

    # Agent 3 writes both stores (what its handler does).
    s3.set_emos_params(params)
    redis.set_emos_params(params)

    # Agent 1 hot-read.
    hot = redis.get_emos_params("KNYC", "max")
    assert hot is not None
    assert hot.a == pytest.approx(0.2)
    assert hot.training_n == 30

    # Agent 1 cold fallback (simulate Redis miss).
    redis.conn.flushall()
    cold = s3.get_emos_params("KNYC", "max")
    assert cold is not None
    assert cold.b == pytest.approx(1.05)


def test_forecast_flow_agent1_to_agent2(redis: RedisClient) -> None:
    """Agent 1 publishes CalibratedForecast + METAR; Agent 2 reads both on
    the hot path before every decision."""
    params = EMOSParams(station="KNYC", target="max", fitted_date="2026-04-18")
    forecast = CalibratedForecast(
        mu_cal=72.5, sigma_cal=3.1, params_used=params,
        valid_date="2026-04-19", station="KNYC",
    )
    redis.set_calibrated_forecast(forecast, "max")

    metar = MetarObs(
        station="KNYC",
        obs_time_utc=datetime(2026, 4, 18, 19, 0, tzinfo=UTC),
        temp_f=71.0, dewpoint_f=55.0, raw_metar="KNYC 181900Z ...",
    )
    redis.set_metar_history("KNYC", [metar])

    got = redis.get_calibrated_forecast("KNYC", "max", "2026-04-19")
    assert got is not None
    assert got.mu_cal == pytest.approx(72.5)
    assert got.prob_above(70.0) > 0.7  # downstream method Agent 2 will call

    metars = redis.get_metar("KNYC")
    assert len(metars) == 1
    assert metars[0].temp_f == pytest.approx(71.0)


def test_forecast_flow_per_day_isolation(redis: RedisClient) -> None:
    """Regression test for incident 2026-05-26.

    Write three days of forecasts through the Agent 1 -> Redis writer; assert
    that each day's read returns exactly that day's payload and never
    cross-contaminates. Pre-fix, all three writes collapsed to a single key.
    """
    params = EMOSParams(station="KNYC", target="max", fitted_date="2026-04-18")
    days = {
        "2026-04-18": 70.0,
        "2026-04-19": 80.0,
        "2026-04-20": 90.0,
    }
    for valid_date, mu in days.items():
        redis.set_calibrated_forecast(
            CalibratedForecast(
                mu_cal=mu,
                sigma_cal=2.0,
                params_used=params,
                valid_date=valid_date,
                station="KNYC",
            ),
            "max",
        )

    for valid_date, expected_mu in days.items():
        got = redis.get_calibrated_forecast("KNYC", "max", valid_date)
        assert got is not None, f"no forecast for {valid_date}"
        assert got.mu_cal == pytest.approx(expected_mu)
        assert got.valid_date == valid_date


# ---- 3: Agent 4 -> Agent 2 alpha weights flow --------------------------------


def test_alpha_weights_flow_agent4_to_agent2(s3: S3Client, redis: RedisClient) -> None:
    """Agent 4 writes alpha weights to both Redis (hot) and S3 (boot fallback);
    Agent 2 reads the hot view on every decision."""
    weights = {
        "gumbel_tail_no": AlphaWeightRecord(
            signal_id="gumbel_tail_no", weight=0.35, ic=0.18, source="miner",
        ),
        "intraday_trend": AlphaWeightRecord(
            signal_id="intraday_trend", weight=0.22, ic=0.11, source="miner",
        ),
    }
    s3.put_alpha_weights(weights)
    for rec in weights.values():
        redis.set_alpha_weight(rec)

    hot = redis.get_all_alpha_weights()
    assert set(hot) == {"gumbel_tail_no", "intraday_trend"}
    assert hot["gumbel_tail_no"].weight == pytest.approx(0.35)

    cold = s3.get_alpha_weights()
    assert set(cold) == {"gumbel_tail_no", "intraday_trend"}


# ---- 4 & 5: Agent 2 -> Agent 5 -> Agent 2 decay feedback loop ----------------


def test_decay_feedback_loop(redis: RedisClient) -> None:
    """Agent 2 logs trades; Agent 5 computes live IC and overwrites the
    weight; Agent 2 sees the new weight on its next read.

    We use ic_computer + weight_adjuster directly — they're the pure core of
    Agent 5 (the handler just wires them to Redis). This checks both the
    Redis contract and the IC math in one flow.
    """
    signal_id = "gumbel_tail_no"
    baseline = AlphaWeightRecord(
        signal_id=signal_id, weight=0.40, ic=0.20, is_active=True, source="miner",
    )
    redis.set_alpha_weight(baseline)

    # Agent 2 simulates 12 fills (> MIN_TRADES_FOR_IC=10): signal contribution
    # is inverted vs. the outcome, so live IC will be strongly negative and
    # drive the critical branch.
    t0 = datetime(2026, 4, 18, 0, 0, tzinfo=UTC)
    for i in range(12):
        win = i < 6  # first 6 win, last 6 lose
        contrib = -(i + 1) if win else (i + 1)  # inverted -> negative IC
        record = TradeRecord(
            trade_id=f"trade-{i}",
            ticker="KXHIGHNY-26APR19-T72",
            station="KNYC",
            side="buy_yes",
            action="close",
            price_cents=45,
            contracts=10,
            filled_at_utc=(t0 + timedelta(minutes=i)).isoformat(),
            conviction=75,
            edge_pct=0.05,
            signal_contributions={signal_id: float(contrib)},
            settlement_outcome=("win" if win else "loss"),
            realized_pnl_cents=(550 if win else -450),
        )
        redis.append_trade(record, ts=(t0 + timedelta(minutes=i)).timestamp())

    # Agent 5 reads the ring and computes IC.
    trades = redis.read_trades_log()
    assert len(trades) == 12

    live_ic = ic_computer.compute_live_ic(signal_id, trades)
    assert live_ic is not None
    assert live_ic < -0.8  # strongly inverted

    # Agent 5's compare + adjust decides the new record.
    state = ic_computer.compare_to_baseline(live_ic, baseline.ic)
    assert state == "critical"

    adjusted = weight_adjuster.adjust_weight(baseline, live_ic, state, baseline.weight)
    assert adjusted is not None
    assert adjusted.weight == pytest.approx(0.0)
    assert adjusted.is_active is False
    assert adjusted.source == "decay_monitor"

    redis.set_alpha_weight(adjusted)

    # Agent 2's next read sees the zeroed weight.
    fresh = redis.get_alpha_weight(signal_id)
    assert fresh is not None
    assert fresh.weight == pytest.approx(0.0)
    assert fresh.is_active is False


# ---- 6: Agent 1 + Agent 3 training-sample round trip ------------------------


def test_training_sample_roundtrip(s3: S3Client) -> None:
    """Agent 1 writes a forecast-only TrainingSample at ingestion time;
    post_close patches the observation; Agent 3 reads the completed window
    to refit. `list_training_samples` filters out samples without an
    observation, so only patched days show up."""
    station, target = "KNYC", "max"
    t0 = datetime(2026, 4, 1, tzinfo=UTC)

    # Agent 1 seeds 12 days of forecast-only samples.
    for i in range(12):
        date = (t0 + timedelta(days=i)).date().isoformat()
        s3.put_training_sample(TrainingSample(
            station=station, target=target, valid_date=date,
            ensemble_mean=70.0 + i, ensemble_std=2.5,
        ))

    # Agent 1 post_close patches observations on days 2, 5, 9.
    patched_dates = [
        (t0 + timedelta(days=i)).date().isoformat() for i in (2, 5, 9)
    ]
    for date_str in patched_dates:
        original = s3.get_training_sample(station, target, date_str)
        assert original is not None
        assert original.observation is None  # was forecast-only
        s3.put_training_sample(TrainingSample(
            station=station, target=target, valid_date=date_str,
            ensemble_mean=original.ensemble_mean, ensemble_std=original.ensemble_std,
            observation=original.ensemble_mean + 1.5,
        ))

    # Agent 3 reads the window — it gets only completed triplets.
    since = t0.date().isoformat()
    until = (t0 + timedelta(days=11)).date().isoformat()
    samples = s3.list_training_samples(station, target, since, until)
    got_dates = {s.valid_date for s in samples}
    assert got_dates == set(patched_dates)
    assert all(s.observation is not None for s in samples)
