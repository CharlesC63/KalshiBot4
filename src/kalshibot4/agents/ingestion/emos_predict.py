"""Agent 1 — EMOS predict step.

For every (station, target) that has a freshly-computed ensemble PDF:
  1. Prefer v2 params (`emos_params_v2:{station}:{target}`, then
     `emos_params_v2/{station}/{target}.json`). When present, route through
     :func:`predict_v2` (the v0.3 frozen Stage-1 seasonal EMOS champion).
  2. Otherwise fall back to the v1 path: load `emos_params:{station}:{target}`
     from Redis, then S3, and call :func:`predict`. On a v1 Redis miss +
     S3 hit the Redis cache is warmed for the next cycle.
  3. If neither v2 nor v1 has params, use a zero-transform `EMOSParams()`
     (a=0, b=1, c=1, d=1) so ingestion stays functional before the first
     Agent 3 refit lands.
  4. Write the resulting `CalibratedForecast` to Redis
     (`ensemble:{station}:{target}`).

The v2 lookup failing cleanly (returns ``None``) is load-bearing: a
corrupted or missing v2 blob must never brick ingestion — we fall back
to the v1 path untouched.

Redis/S3 are sync — we offload via `asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
import time
from datetime import date as _date

from loguru import logger

from kalshibot4.shared.calibration.emos import predict
from kalshibot4.shared.calibration.v2.predict import predict_v2
from kalshibot4.shared.ingestion.microclimate_client import (
    OpenMeteoMicroclimateClient,
)
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_STALE_SECONDS,
    record_error,
)
from kalshibot4.shared.models import (
    CalibratedForecast,
    EMOSParams,
    EMOSParamsV2,
    EnsemblePercentiles,
)
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

from .ensemble_fetcher import EnsembleKey


def _load_params_v2(
    rc: RedisClient,
    s3: S3Client | None,
    station: str,
    target: str,
) -> EMOSParamsV2 | None:
    """Best-effort load of v2 EMOS params: Redis v2 → S3 v2 → ``None``.

    Returns ``None`` (not an identity default) so the caller can cleanly
    fall through to the v1 path when no v2 params are available.
    """
    try:
        redis_params = rc.get_emos_params_v2(station, target)
    except Exception as exc:
        logger.warning(f"Redis get_emos_params_v2({station},{target}) failed: {exc}")
        record_error(agent="ingestion", source="redis")
        redis_params = None
    if redis_params is not None:
        return redis_params

    if s3 is not None:
        try:
            s3_params = s3.get_emos_params_v2(station, target)
        except Exception as exc:
            logger.warning(f"S3 get_emos_params_v2({station},{target}) failed: {exc}")
            record_error(agent="ingestion", source="s3")
            s3_params = None
        if s3_params is not None:
            # Warm Redis so subsequent cycles skip the S3 hop.
            try:
                rc.set_emos_params_v2(s3_params)
            except Exception as exc:
                logger.warning(
                    f"Redis set_emos_params_v2 warm failed for {station}/{target}: {exc}"
                )
            return s3_params

    return None


def _doy_from_valid_date(valid_date: str) -> int:
    """Parse a YYYY-MM-DD string into a 1-indexed day-of-year.

    Defensive: on parse failure, returns 1 so ``predict_v2`` still has a
    usable doy. The warning path logs upstream before we get here.
    """
    try:
        return _date.fromisoformat(valid_date).timetuple().tm_yday
    except Exception:
        return 1


def _load_params(
    rc: RedisClient,
    s3: S3Client | None,
    station: str,
    target: str,
) -> EMOSParams:
    """Best-effort load of v1 EMOS params: Redis → S3 → zero-transform default."""
    try:
        redis_params = rc.get_emos_params(station, target)
    except Exception as exc:
        logger.warning(f"Redis get_emos_params({station},{target}) failed: {exc}")
        record_error(agent="ingestion", source="redis")
        redis_params = None

    if redis_params is not None:
        return redis_params

    if s3 is not None:
        try:
            s3_params = s3.get_emos_params(station, target)
        except Exception as exc:
            logger.warning(f"S3 get_emos_params({station},{target}) failed: {exc}")
            record_error(agent="ingestion", source="s3")
            s3_params = None
        if s3_params is not None:
            # Warm the Redis cache for the next cycle.
            try:
                rc.set_emos_params(s3_params)
            except Exception as exc:
                logger.warning(f"Redis set_emos_params warm failed for {station}/{target}: {exc}")
            return s3_params

    logger.debug(
        f"No EMOS params available for {station}/{target} — "
        "falling back to identity transform (a=0, b=1, c=1, d=1)"
    )
    return EMOSParams(station=station, target=target)


# Module-level singleton: one client per process. ``predict_v2`` calls are
# rare enough (one per station/target/cycle) that a shared client + Redis
# cache is the right granularity.
_microclimate_client_singleton: OpenMeteoMicroclimateClient | None = None


def _get_microclimate_client(rc: RedisClient) -> OpenMeteoMicroclimateClient:
    """Lazy-init module-level client, parameterised on a Redis client."""
    global _microclimate_client_singleton
    if _microclimate_client_singleton is None:
        _microclimate_client_singleton = OpenMeteoMicroclimateClient(
            redis_client=rc
        )
    return _microclimate_client_singleton


def _maybe_load_feature_data(
    rc: RedisClient,
    station: str,
    valid_date: str,
    params_v2: EMOSParamsV2,
) -> dict | None:
    """Fetch microclimate features when the params expect them.

    Returns the ``feature_data`` dict for ``predict_v2(...)`` when the params
    encode any ``extra_mu_*`` / ``extra_var_*`` coefficients (signalling a
    Stage 2 microclimate fit). Otherwise returns None — Stage 1 seasonal
    fits don't need covariates.
    """
    coefs = getattr(params_v2, "coefficients", None) or {}
    has_extras = any(
        k.startswith("extra_mu_") or k.startswith("extra_var_") for k in coefs
    )
    if not has_extras:
        return None
    try:
        client = _get_microclimate_client(rc)
        return client.get_feature_data(station, valid_date)
    except Exception as exc:
        logger.warning(
            "microclimate fetch failed for {}/{}: {} — Stage 2 will fall "
            "back to seasonal-only via predict_v2 internal guard",
            station, valid_date, exc,
        )
        record_error(agent="ingestion", source="openmeteo")
        return None


def _predict_one(
    rc: RedisClient,
    s3: S3Client | None,
    key: EnsembleKey,
    percentiles: EnsemblePercentiles,
) -> CalibratedForecast:
    # Prefer v2 params (v0.3 frozen Stage 1 seasonal EMOS, or Stage 2
    # microclimate per Phase E winner). If v2 lookup misses in both Redis
    # and S3, fall back to v1.
    params_v2 = _load_params_v2(rc, s3, key.station, key.target)
    if params_v2 is not None:
        feature_data = _maybe_load_feature_data(
            rc, key.station, key.valid_date, params_v2
        )
        logger.debug(
            f"EMOS predict {key.station}/{key.target}: v2 params "
            f"(microclimate={'yes' if feature_data is not None else 'no'})"
        )
        forecast = predict_v2(
            ensemble_mean=percentiles.mean,
            ensemble_std=percentiles.std,
            doy=_doy_from_valid_date(key.valid_date),
            params=params_v2,
            feature_data=feature_data,
        )
    else:
        params = _load_params(rc, s3, key.station, key.target)
        logger.debug(f"EMOS predict {key.station}/{key.target}: using v1 params")
        forecast = predict(
            ensemble_mean=percentiles.mean,
            ensemble_std=percentiles.std,
            params=params,
        )
    forecast.valid_date = key.valid_date
    forecast.station = key.station
    return forecast


async def predict_and_publish(
    rc: RedisClient,
    percentiles_by_key: dict[EnsembleKey, EnsemblePercentiles],
    *,
    s3: S3Client | None = None,
) -> dict[EnsembleKey, CalibratedForecast]:
    """Run `predict()` for every key and write `CalibratedForecast` to Redis.

    Returns the mapping of forecasts it just wrote (useful for tests).
    """
    out: dict[EnsembleKey, CalibratedForecast] = {}

    async def _work(key: EnsembleKey, percentiles: EnsemblePercentiles) -> None:
        try:
            forecast = await asyncio.to_thread(_predict_one, rc, s3, key, percentiles)
        except Exception as exc:
            logger.error(f"EMOS predict failed for {key}: {exc}")
            record_error(agent="ingestion", source="emos_predict")
            return
        try:
            await asyncio.to_thread(rc.set_calibrated_forecast, forecast, key.target)
        except Exception as exc:
            logger.error(f"Redis set_calibrated_forecast failed for {key}: {exc}")
            record_error(agent="ingestion", source="redis")
            return
        out[key] = forecast
        INGESTION_STALE_SECONDS.labels(station=key.station, target=key.target).set(0.0)

    # Run concurrently (Redis + S3 thread-hops).
    await asyncio.gather(*(_work(k, v) for k, v in percentiles_by_key.items()))
    logger.info(
        f"EMOS predict cycle complete: {len(out)}/{len(percentiles_by_key)} forecasts written"
    )
    return out


def mark_stale_targets(
    percentiles_by_key: dict[EnsembleKey, EnsemblePercentiles],
    cycle_start_ts: float,
) -> None:
    """Bump `INGESTION_STALE_SECONDS` for any (station,target) we had to skip.

    Called by the main loop for targets whose ensemble fetch failed this
    cycle — gives Grafana a signal even when no new forecast was written.
    """
    now = time.time()
    age = max(0.0, now - cycle_start_ts)
    for key in percentiles_by_key:
        INGESTION_STALE_SECONDS.labels(station=key.station, target=key.target).set(age)


__all__ = ["mark_stale_targets", "predict_and_publish"]
