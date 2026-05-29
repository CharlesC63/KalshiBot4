"""Unit tests for `agents.ingestion.emos_predict`.

The module wires together:
  * Redis get/set_emos_params (fakeredis)
  * S3 get_emos_params (moto)
  * shared.calibration.emos.predict (pure)

We verify:
  * Redis hit → predict → Redis write of CalibratedForecast
  * Redis miss + S3 hit → Redis is warmed + forecast written
  * Both miss → identity-EMOS fallback still produces a valid forecast
"""

from __future__ import annotations

from collections.abc import Iterator

import boto3
import fakeredis
import pytest
from moto import mock_aws

from kalshibot4.agents.ingestion import emos_predict
from kalshibot4.agents.ingestion.ensemble_fetcher import EnsembleKey
from kalshibot4.shared.models import EMOSParams, EMOSParamsV2, EnsemblePercentiles
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-test"


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def s3() -> Iterator[S3Client]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield S3Client(conn=client, bucket=BUCKET)


def _percentile(station: str = "KNYC", target: str = "max") -> EnsemblePercentiles:
    return EnsemblePercentiles(
        station=station,
        target=target,
        valid_date="2026-04-18",
        p10=70.0,
        p25=71.0,
        p50=72.0,
        p75=73.0,
        p90=74.0,
        mean=72.0,
        std=2.0,
        n_members=164,
    )


@pytest.mark.asyncio
async def test_predict_and_publish_with_redis_params(rc: RedisClient) -> None:
    """Redis has params → use them, write forecast."""
    params = EMOSParams(a=1.0, b=1.05, c=0.5, d=1.1, station="KNYC", target="max")
    rc.set_emos_params(params)

    key = EnsembleKey("KNYC", "max", "2026-04-18")
    out = await emos_predict.predict_and_publish(rc, {key: _percentile()})
    assert key in out
    # mu_cal = 1.0 + 1.05 * 72 = 76.6
    assert out[key].mu_cal == pytest.approx(76.6, abs=1e-6)
    # Redis should now carry the forecast under the per-day key.
    loaded = rc.get_calibrated_forecast("KNYC", "max", "2026-04-18")
    assert loaded is not None
    assert loaded.mu_cal == pytest.approx(76.6, abs=1e-6)


@pytest.mark.asyncio
async def test_predict_and_publish_falls_back_to_s3(rc: RedisClient, s3: S3Client) -> None:
    """Redis miss but S3 has params → predict with S3 params and warm Redis."""
    s3_params = EMOSParams(a=0.5, b=1.01, c=0.3, d=1.0, station="KNYC", target="max")
    s3.set_emos_params(s3_params)

    key = EnsembleKey("KNYC", "max", "2026-04-18")
    out = await emos_predict.predict_and_publish(rc, {key: _percentile()}, s3=s3)
    assert key in out
    # mu_cal = 0.5 + 1.01 * 72 = 73.22
    assert out[key].mu_cal == pytest.approx(73.22, abs=1e-6)
    # Redis must now be warmed with the S3 params.
    cached = rc.get_emos_params("KNYC", "max")
    assert cached is not None
    assert cached.b == pytest.approx(1.01)


@pytest.mark.asyncio
async def test_predict_and_publish_identity_fallback(rc: RedisClient, s3: S3Client) -> None:
    """No params anywhere → identity EMOSParams(a=0,b=1,c=1,d=1)."""
    key = EnsembleKey("KNYC", "max", "2026-04-18")
    out = await emos_predict.predict_and_publish(rc, {key: _percentile()}, s3=s3)
    assert key in out
    # mu_cal = 0 + 1 * 72 = 72
    assert out[key].mu_cal == pytest.approx(72.0, abs=1e-6)
    # sigma_cal = sqrt(1 + 1*4) = sqrt(5)
    assert out[key].sigma_cal == pytest.approx(5**0.5, rel=1e-6)


@pytest.mark.asyncio
async def test_predict_and_publish_empty_input(rc: RedisClient) -> None:
    out = await emos_predict.predict_and_publish(rc, {})
    assert out == {}


# ---------- v2 wiring (Stage 1 seasonal EMOS, v0.3 champion) ----------


def _v2_params(
    *,
    station: str = "KNYC",
    target: str = "max",
    intercept: float = 0.0,
    mu_slope: float = 1.0,
    sin_doy: float = 0.0,
) -> EMOSParamsV2:
    return EMOSParamsV2(
        coefficients={
            "intercept": intercept,
            "mu_slope": mu_slope,
            "sin_doy": sin_doy,
            "cos_doy": 0.0,
            "sin_doy2": 0.0,
            "cos_doy2": 0.0,
            "var_intercept": 1.0,
            "var_slope": 1.0,
            "var_sin_doy": 0.0,
            "var_cos_doy": 0.0,
        },
        station=station,
        target=target,
    )


def test_load_params_v2_from_redis_hits_redis(rc: RedisClient, s3: S3Client) -> None:
    """If Redis has v2 params, we return them and never touch S3."""
    rc.set_emos_params_v2(_v2_params(intercept=0.5, mu_slope=1.03))

    # Poison S3 so a leak to the S3 branch would be visible.
    s3.set_emos_params_v2(_v2_params(intercept=99.0, mu_slope=99.0))

    out = emos_predict._load_params_v2(rc, s3, "KNYC", "max")
    assert out is not None
    assert out.coefficients["intercept"] == pytest.approx(0.5)
    assert out.coefficients["mu_slope"] == pytest.approx(1.03)


def test_load_params_v2_miss_falls_back_to_s3(rc: RedisClient, s3: S3Client) -> None:
    """Redis v2 empty → S3 v2 read → Redis warmed."""
    s3.set_emos_params_v2(_v2_params(intercept=0.5, mu_slope=1.03))

    out = emos_predict._load_params_v2(rc, s3, "KNYC", "max")
    assert out is not None
    assert out.coefficients["mu_slope"] == pytest.approx(1.03)
    # Redis must be warmed for next cycle.
    cached = rc.get_emos_params_v2("KNYC", "max")
    assert cached is not None
    assert cached.coefficients["mu_slope"] == pytest.approx(1.03)


@pytest.mark.asyncio
async def test_v2_missing_falls_back_to_v1(rc: RedisClient, s3: S3Client) -> None:
    """No v2 anywhere + v1 params in Redis → v1 predict path is taken."""
    v1 = EMOSParams(a=1.0, b=1.05, c=0.5, d=1.1, station="KNYC", target="max")
    rc.set_emos_params(v1)

    key = EnsembleKey("KNYC", "max", "2026-04-18")
    out = await emos_predict.predict_and_publish(rc, {key: _percentile()}, s3=s3)
    assert key in out
    # v1 identity check: mu_cal = 1.0 + 1.05 * 72 = 76.6
    assert out[key].mu_cal == pytest.approx(76.6, abs=1e-6)


@pytest.mark.asyncio
async def test_predict_and_publish_writes_per_day_keys(rc: RedisClient) -> None:
    """Regression test for incident 2026-05-26.

    Pre-fix, ``predict_and_publish`` for 7 different ``valid_date``s wrote
    to a single ``ensemble:KNYC:max`` Redis key — the last day clobbered
    all previous days. After the fix, each (station, target, valid_date)
    triple must end up at its own key.
    """
    params = EMOSParams(a=1.0, b=1.05, c=0.5, d=1.1, station="KNYC", target="max")
    rc.set_emos_params(params)

    valid_dates = [
        "2026-04-18",
        "2026-04-19",
        "2026-04-20",
        "2026-04-21",
        "2026-04-22",
        "2026-04-23",
        "2026-04-24",
    ]
    payload = {
        EnsembleKey("KNYC", "max", d): EnsemblePercentiles(
            station="KNYC",
            target="max",
            valid_date=d,
            p10=70.0,
            p25=71.0,
            p50=72.0,
            p75=73.0,
            p90=74.0,
            mean=72.0,
            std=2.0,
            n_members=164,
        )
        for d in valid_dates
    }

    out = await emos_predict.predict_and_publish(rc, payload)
    assert len(out) == len(valid_dates)

    # All 7 keys must exist independently under the per-day schema.
    for d in valid_dates:
        assert rc.conn.exists(K.ensemble("KNYC", "max", d)), (
            f"missing per-day key for {d}"
        )
        loaded = rc.get_calibrated_forecast("KNYC", "max", d)
        assert loaded is not None
        assert loaded.valid_date == d

    # And the legacy date-less key must NOT have been written.
    assert not rc.conn.exists("ensemble:KNYC:max"), (
        "legacy date-less key must not be produced under the new schema"
    )


@pytest.mark.asyncio
async def test_v2_present_uses_predict_v2(rc: RedisClient, s3: S3Client) -> None:
    """v2 params in Redis → predict_v2 is used (verified by seasonal effect).

    With ``sin_doy=0`` the v2 Stage-1 seasonal predict collapses to
    ``mu_cal = intercept + mu_slope * ensemble_mean``, matching the v1
    identity ``a + b*x`` numerically. We set identical coefficients here
    so the output exactly matches the closed-form, which confirms we
    went through the v2 code path without needing a mock.
    """
    rc.set_emos_params_v2(_v2_params(intercept=1.0, mu_slope=1.05))

    key = EnsembleKey("KNYC", "max", "2026-04-18")
    out = await emos_predict.predict_and_publish(rc, {key: _percentile()}, s3=s3)
    assert key in out
    # mu_cal = 1.0 + 1.05 * 72 = 76.6
    assert out[key].mu_cal == pytest.approx(76.6, abs=1e-6)
    assert out[key].valid_date == "2026-04-18"
    assert out[key].station == "KNYC"


@pytest.mark.asyncio
async def test_v1_fallback_emits_counter_and_freshness(rc: RedisClient) -> None:
    """P0.7: when no v2 params exist, predict falls back to the v1 path, which
    bumps both the Prometheus counter (Grafana) and the in-process counter the
    ingestion ops flush drains into KB4/Ingestion:EmosV1FallbackCount. The cycle
    also stamps the forecast-freshness clock."""
    from prometheus_client import REGISTRY

    emos_predict.drain_v1_fallback_count()  # reset in-process accumulator
    before = (
        REGISTRY.get_sample_value(
            "kb4_emos_v1_fallback_total", {"station": "KNYC", "target": "max"}
        )
        or 0.0
    )
    # v1 params present, no v2 -> _predict_one takes the v1 branch.
    rc.set_emos_params(EMOSParams(a=1.0, b=1.05, c=0.5, d=1.1, station="KNYC", target="max"))

    key = EnsembleKey("KNYC", "max", "2026-04-18")
    out = await emos_predict.predict_and_publish(rc, {key: _percentile()})

    assert key in out
    after = REGISTRY.get_sample_value(
        "kb4_emos_v1_fallback_total", {"station": "KNYC", "target": "max"}
    )
    assert after == before + 1.0
    # In-process accumulator saw exactly this cycle's one fallback.
    assert emos_predict.drain_v1_fallback_count() == 1
    # Writing >=1 forecast stamped the freshness clock -> age is ~now.
    assert emos_predict.forecast_freshness_age_seconds() < 60.0
