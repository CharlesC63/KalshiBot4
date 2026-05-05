"""Track H — tests for the v2-default Lambda refit flow.

Covers the upgraded `agents.emos_refit.main` behaviour:

    - v2 happy path: fit & write produce a valid EMOSParamsV2 JSON blob
      under `emos_params_v2/{st}/{tg}.json` + Redis `emos_params_v2:...`.
    - Provenance gate (Option B) skips overwrite when the existing key was
      written by a trusted source (`live_source_d1`, `track_f_backfill`)
      and is < 7 days old.
    - Provenance gate ALLOWS overwrite when the existing key is > 7 days
      stale, regardless of trusted source.
    - Low-sample stations (`n < MIN_SAMPLES`) are skipped, not errored.
    - Write targets v2 Redis / S3 key families (not the legacy v1
      `emos_params:` / `emos_params/` paths).
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import boto3
import fakeredis
import numpy as np
import pytest
from moto import mock_aws

from kalshibot4.agents.emos_refit import main as handler_mod
from kalshibot4.shared.models import TrainingSample
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-v2-lambda-test"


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
    """Explicitly pin the tier flag to v2_stage1 (the default) so the test
    suite is insulated from whatever `EMOS_REFIT_TIER` env var happens to
    be exported when pytest starts."""
    monkeypatch.setattr(handler_mod, "EMOS_REFIT_TIER", "v2_stage1")
    # Also lower MIN_SAMPLES to 30 so we can seed a 60-sample window
    # without blowing up into the "production" path length.
    monkeypatch.setattr(handler_mod, "MIN_SAMPLES", 30)


def _seed_window(
    s3: S3Client,
    station: str,
    target: str,
    *,
    days: int,
    mean: float = 70.0,
    std: float = 2.0,
    obs_offset: float = 2.0,
    now: datetime | None = None,
) -> None:
    """Seed `days` consecutive TrainingSample rows ending today."""
    reference = now or datetime.now(UTC)
    for i in range(days):
        day = (reference.date() - timedelta(days=i)).isoformat()
        s3.put_training_sample(
            TrainingSample(
                station=station,
                target=target,
                valid_date=day,
                ensemble_mean=mean + 0.1 * i,
                ensemble_std=std,
                observation=mean + 0.1 * i + obs_offset,
            )
        )


def _patch_clients(
    monkeypatch: pytest.MonkeyPatch,
    s3: S3Client,
    redis_client: RedisClient,
) -> None:
    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: s3))
    monkeypatch.setattr(RedisClient, "from_settings", classmethod(lambda cls: redis_client))


def _patch_stations(monkeypatch: pytest.MonkeyPatch, stations: list[str]) -> None:
    monkeypatch.setattr(
        handler_mod,
        "load_stations",
        lambda: {s: {"city": s} for s in stations},
    )


def _seed_existing_v2_blob(
    s3: S3Client,
    redis_client: RedisClient,
    station: str,
    target: str,
    *,
    source: str,
    fitted_date: str,
) -> None:
    """Write a pre-existing v2 payload with a `_provenance` breadcrumb.

    Mirrors what the live-source refit scripts write (the provenance dict
    is merged into the JSON alongside the dataclass fields)."""
    payload = {
        "schema_version": "2",
        "coefficients": {
            "intercept": 0.1,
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
        "fitted_date": fitted_date,
        "training_n": 189,
        "crps_score": 1.234,
        "fallback_from": None,
        "_provenance": {
            "source": source,
            "fitted_date": fitted_date,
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
    redis_client.conn.set(K.emos_params_v2(station, target), body.decode())


# ---------------------------------------------------------------------------
# 1. v2 happy path: fit & write produces valid EMOSParamsV2 JSON
# ---------------------------------------------------------------------------
def test_v2_refit_writes_valid_emos_params_v2_json(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_window(s3_client, "KNYC", "max", days=60)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _patch_stations(monkeypatch, ["KNYC"])

    result = handler_mod.handler({}, None)

    assert result["tier"] == "v2_stage1"
    assert result["station_target_refit"] == 1   # KNYC/max fit
    assert result["skipped"] == 1                 # KNYC/min had no samples
    assert result["errors"] == 0
    assert result["protected"] == 0

    # Raw JSON contains a fitted coefficient dict + provenance breadcrumb.
    raw = s3_client.get_emos_params_v2_raw("KNYC", "max")
    assert raw is not None
    assert raw["schema_version"] == "2"
    assert raw["station"] == "KNYC"
    assert raw["target"] == "max"
    # FIX-EMOS-3: holdout gate splits 7 most recent rows off; training_n now
    # reflects the train slice (60 - 7 = 53), not the full window.
    assert raw["training_n"] == 53
    assert "coefficients" in raw
    # FIX-EMOS-3: top-level observability keys are persisted alongside coefs.
    assert "crps_train" in raw
    assert "crps_holdout" in raw
    assert raw["holdout_n"] == 7
    assert set(raw["coefficients"].keys()) >= {
        "intercept", "mu_slope", "var_intercept", "var_slope",
        "sin_doy", "cos_doy", "sin_doy2", "cos_doy2",
        "var_sin_doy", "var_cos_doy",
    }
    # Typed getter roundtrips into an EMOSParamsV2 instance.
    typed = s3_client.get_emos_params_v2("KNYC", "max")
    assert typed is not None
    assert typed.training_n == 53  # FIX-EMOS-3: train slice = full window - HOLDOUT_DAYS
    assert typed.station == "KNYC"
    # Provenance breadcrumb is present and tags lambda_refit.
    assert raw["_provenance"]["source"] == "lambda_refit"
    assert raw["_provenance"]["training_n"] == 53  # FIX-EMOS-3
    assert raw["_provenance"]["tier"] == "v2_stage1"
    assert raw["_provenance"]["fitted_date"] == date.today().isoformat()


# ---------------------------------------------------------------------------
# 2. Provenance gate skips `live_source_d1` and `track_f_backfill` sources
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "protected_source",
    ["live_source_d1", "stage1_live_source_d1_refit",
     "track_f_backfill", "track_f_nonoverlap_backfill"],
)
def test_provenance_gate_protects_trusted_sources(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
    protected_source: str,
) -> None:
    today = datetime.now(UTC).date()
    # Seed a PROTECTED existing blob, fitted 2 days ago (< 7-day TTL).
    _seed_existing_v2_blob(
        s3_client, redis_client, "KDEN", "max",
        source=protected_source,
        fitted_date=(today - timedelta(days=2)).isoformat(),
    )
    # Seed enough training data that the fit would otherwise succeed.
    _seed_window(s3_client, "KDEN", "max", days=60)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _patch_stations(monkeypatch, ["KDEN"])

    result = handler_mod.handler({}, None)

    assert result["protected"] == 1
    assert result["station_target_refit"] == 0
    # The existing blob's coefficient is untouched (lambda_refit would have
    # produced a different intercept from the seeded μ+2 offset).
    raw = s3_client.get_emos_params_v2_raw("KDEN", "max")
    assert raw is not None
    assert raw["_provenance"]["source"] == protected_source
    assert raw["training_n"] == 189   # seeded, not overwritten by lambda
    assert raw["coefficients"]["intercept"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# 3. Gate allows overwrite when fitted_date > 7 days old
# ---------------------------------------------------------------------------
def test_provenance_gate_allows_overwrite_if_stale(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    today = datetime.now(UTC).date()
    # Seed a protected blob fitted 10 days ago (> 7-day gate).
    _seed_existing_v2_blob(
        s3_client, redis_client, "KDEN", "max",
        source="track_f_backfill",
        fitted_date=(today - timedelta(days=10)).isoformat(),
    )
    _seed_window(s3_client, "KDEN", "max", days=60)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _patch_stations(monkeypatch, ["KDEN"])

    result = handler_mod.handler({}, None)

    assert result["station_target_refit"] == 1
    assert result["protected"] == 0
    raw = s3_client.get_emos_params_v2_raw("KDEN", "max")
    assert raw is not None
    # Now tagged as lambda_refit (overwritten).
    assert raw["_provenance"]["source"] == "lambda_refit"
    # FIX-EMOS-3: training_n reflects the train slice (60 - 7 = 53),
    # not the seeded 189 nor the full 60.
    assert raw["training_n"] == 53


# ---------------------------------------------------------------------------
# 4. Skip when sample count too low
# ---------------------------------------------------------------------------
def test_skip_when_sample_count_too_low(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 20 samples < MIN_SAMPLES=30 → skip; 70 samples → refit.
    _seed_window(s3_client, "KNYC", "max", days=20)
    _seed_window(s3_client, "KNYC", "min", days=70)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _patch_stations(monkeypatch, ["KNYC"])

    result = handler_mod.handler({}, None)

    assert result["skipped"] == 1
    assert result["station_target_refit"] == 1
    assert result["errors"] == 0
    # max skipped → no blob written
    assert s3_client.get_emos_params_v2_raw("KNYC", "max") is None
    # min fit written
    min_raw = s3_client.get_emos_params_v2_raw("KNYC", "min")
    assert min_raw is not None
    # FIX-EMOS-3: holdout gate splits 7 rows off, train slice = 70 - 7 = 63.
    assert min_raw["training_n"] == 63


# ---------------------------------------------------------------------------
# 5. Write hits the v2 Redis + S3 key families (not v1)
# ---------------------------------------------------------------------------
def test_writes_target_v2_keys_not_v1(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_window(s3_client, "KNYC", "max", days=60)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _patch_stations(monkeypatch, ["KNYC"])

    handler_mod.handler({}, None)

    # --- Redis key check ---
    v2_key = K.emos_params_v2("KNYC", "max")
    v1_key = K.emos_params("KNYC", "max")
    assert redis_client.conn.get(v2_key) is not None
    assert redis_client.conn.get(v1_key) is None

    # Redis payload has _provenance merged in (dataclass dropped it, but
    # set_emos_params_v2_with_provenance preserves it).
    redis_raw = json.loads(redis_client.conn.get(v2_key))
    assert redis_raw["_provenance"]["source"] == "lambda_refit"

    # --- S3 key check ---
    v2_obj = s3_client.conn.list_objects_v2(
        Bucket=BUCKET, Prefix="emos_params_v2/KNYC/"
    )
    v1_obj = s3_client.conn.list_objects_v2(
        Bucket=BUCKET, Prefix="emos_params/KNYC/"
    )
    v2_keys = {o["Key"] for o in (v2_obj.get("Contents") or [])}
    v1_keys = {o["Key"] for o in (v1_obj.get("Contents") or [])}
    assert P.emos_params_v2("KNYC", "max") in v2_keys
    assert P.emos_params("KNYC", "max") not in v1_keys


# ---------------------------------------------------------------------------
# 6. Bonus: v1_classical fallback tier still works (flag respect test)
# ---------------------------------------------------------------------------
def test_v1_classical_tier_still_writes_v1_keys(
    s3_client: S3Client,
    redis_client: RedisClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kalshibot4.shared.models import EMOSParams

    _seed_window(s3_client, "KNYC", "max", days=40)
    _patch_clients(monkeypatch, s3_client, redis_client)
    _patch_stations(monkeypatch, ["KNYC"])
    monkeypatch.setattr(handler_mod, "EMOS_REFIT_TIER", "v1_classical")
    # FIX-EMOS-2: deterministic seed data c-pegs the real fit. This test
    # cares about tier dispatch + v1 key persistence — stub `fit` to a
    # clean inside-bounds return.
    monkeypatch.setattr(
        handler_mod,
        "fit",
        lambda means, stds, obs, station="", target="": EMOSParams(
            a=0.3,
            b=1.04,
            c=0.7,
            d=1.3,
            fitted_date=date.today().isoformat(),
            station=station,
            target=target,
            training_n=len(obs),
            crps_score=0.55,
        ),
    )

    result = handler_mod.handler({}, None)
    assert result["tier"] == "v1_classical"
    assert result["station_target_refit"] == 1
    assert s3_client.get_emos_params("KNYC", "max") is not None
    # v2 path NOT touched in this tier.
    assert s3_client.get_emos_params_v2_raw("KNYC", "max") is None


# ---------------------------------------------------------------------------
# 7. Unit test for the pure provenance-gate helper
# ---------------------------------------------------------------------------
def test_should_skip_due_to_provenance_unit() -> None:
    today = date(2026, 4, 22)
    # No existing → refit.
    skip, _ = handler_mod._should_skip_due_to_provenance(None, today)
    assert skip is False
    # No `_provenance` → refit (overwriting a provenance-less bootstrap fit).
    skip, _ = handler_mod._should_skip_due_to_provenance({"station": "x"}, today)
    assert skip is False
    # Non-protected source → refit.
    skip, _ = handler_mod._should_skip_due_to_provenance(
        {"_provenance": {"source": "lambda_refit", "fitted_date": "2026-04-20"}},
        today,
    )
    assert skip is False
    # Protected, fresh → skip.
    skip, reason = handler_mod._should_skip_due_to_provenance(
        {"_provenance": {"source": "track_f_backfill", "fitted_date": "2026-04-20"}},
        today,
    )
    assert skip is True
    assert "protected" in reason.lower()
    # Protected, stale → refit.
    skip, _ = handler_mod._should_skip_due_to_provenance(
        {"_provenance": {"source": "live_source_d1", "fitted_date": "2026-04-10"}},
        today,
    )
    assert skip is False
    # Prefix-protected (phase_e_stage2_promotion_*), fresh → skip.
    skip, reason = handler_mod._should_skip_due_to_provenance(
        {
            "_provenance": {
                "source": "phase_e_stage2_promotion_2026_04_20",
                "fitted_date": "2026-04-20",
            }
        },
        today,
    )
    assert skip is True
    assert "protected" in reason.lower()
    # Prefix-protected (phase2_stage1_promotion_*), fresh → skip.
    skip, _ = handler_mod._should_skip_due_to_provenance(
        {
            "_provenance": {
                "source": "phase2_stage1_promotion_2026_04_19",
                "fitted_date": "2026-04-20",
            }
        },
        today,
    )
    assert skip is True
    # Prefix-protected but stale → refit.
    skip, _ = handler_mod._should_skip_due_to_provenance(
        {
            "_provenance": {
                "source": "phase_e_stage2_promotion_2026_04_10",
                "fitted_date": "2026-04-10",
            }
        },
        today,
    )
    assert skip is False
    # Random unrelated prefix → not protected.
    skip, _ = handler_mod._should_skip_due_to_provenance(
        {
            "_provenance": {
                "source": "phase_x_random_2026_04_22",
                "fitted_date": "2026-04-20",
            }
        },
        today,
    )
    assert skip is False


def test_module_imports_cleanly() -> None:
    """Guard against accidental import-time breakage."""
    importlib.reload(handler_mod)
    assert hasattr(handler_mod, "handler")
    assert hasattr(handler_mod, "fit_seasonal")
    assert callable(handler_mod._refit_one_v2)


# ---------------------------------------------------------------------------
# Sanity: fetch_training_arrays_v2 returns aligned arrays with DOY
# ---------------------------------------------------------------------------
def test_fetch_training_arrays_v2_returns_doy(
    s3_client: S3Client,
) -> None:
    from kalshibot4.agents.emos_refit.historical_fetcher import (
        fetch_training_arrays_v2,
    )
    # Anchor at a known date so the 30-day window lands on known DOYs.
    anchor = datetime(2026, 4, 20, tzinfo=UTC)
    for i in range(5):
        day = (anchor.date() - timedelta(days=i)).isoformat()
        s3_client.put_training_sample(
            TrainingSample(
                station="KNYC",
                target="max",
                valid_date=day,
                ensemble_mean=65.0 + i,
                ensemble_std=2.0,
                observation=67.0 + i,
            )
        )
    means, _stds, doy, obs = fetch_training_arrays_v2(
        s3_client, "KNYC", "max", now=anchor
    )
    assert means.shape == (5,)
    assert doy.shape == (5,)
    assert obs.shape == (5,)
    # Sorted ascending by valid_date — DOY of 2026-04-16 is 106.
    assert doy[0] == 106.0
    assert doy[-1] == 110.0
    assert np.allclose(obs - means, 2.0)
