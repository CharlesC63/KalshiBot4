"""Agent 1 — EMOS predict step.

For every (station, target) that has a freshly-computed ensemble PDF:
  1. Load EMOS params from Redis (`emos_params:{station}:{target}`).
  2. On a Redis miss, fall back to S3 (`emos_params/{station}/{target}.json`)
     and cache the result back into Redis.
  3. If neither source has params, use a zero-transform `EMOSParams()`
     (a=0, b=1, c=1, d=1) so ingestion stays functional before the first
     Agent 3 refit lands.
  4. Call `predict()` with the grand-ensemble mean + std.
  5. Write the resulting `CalibratedForecast` to Redis
     (`ensemble:{station}:{target}`).

Redis/S3 are sync — we offload via `asyncio.to_thread`.
"""

from __future__ import annotations

import asyncio
import time

from loguru import logger

from kalshibot4.shared.calibration.emos import predict
from kalshibot4.shared.metrics.prometheus import (
    INGESTION_STALE_SECONDS,
    record_error,
)
from kalshibot4.shared.models import (
    CalibratedForecast,
    EMOSParams,
    EnsemblePercentiles,
)
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

from .ensemble_fetcher import EnsembleKey


def _load_params(
    rc: RedisClient,
    s3: S3Client | None,
    station: str,
    target: str,
) -> EMOSParams:
    """Best-effort load of EMOS params: Redis → S3 → zero-transform default."""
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


def _predict_one(
    rc: RedisClient,
    s3: S3Client | None,
    key: EnsembleKey,
    percentiles: EnsemblePercentiles,
) -> CalibratedForecast:
    params = _load_params(rc, s3, key.station, key.target)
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
