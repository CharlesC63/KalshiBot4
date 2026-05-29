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
import json
import threading
import time
from datetime import date as _date

import numpy as np
from loguru import logger

from kalshibot4.shared.calibration.emos import predict
from kalshibot4.shared.calibration.v2.predict import predict_v2
from kalshibot4.shared.metrics.prometheus import (
    EMOS_V1_FALLBACK_TOTAL,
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

# --- Observability-alarms (P0.7) in-process accumulators --------------------
#
# The ingestion ops-metrics flush loop (agents/ingestion/main.py) reads these
# every CLOUDWATCH_OPS_FLUSH_SEC and mirrors them into CloudWatch so the
# ``kb4-v1-fallback-rate`` and ``kb4-forecast-freshness`` alarms have real
# metrics to watch. The hot path only does a guarded integer bump / timestamp
# write — no boto3, no per-predict CloudWatch call.
#
# ``_predict_one`` runs in worker threads (``asyncio.to_thread``) concurrently
# across keys, so the v1-fallback counter is guarded by a lock. The freshness
# timestamp is written once per cycle from the event-loop thread.
_v1_fallback_lock = threading.Lock()
_v1_fallback_count = 0
# Seconds-since-epoch of the most recent successful forecast write. Seeded to
# import time so a cold start reports a small, growing age (rather than "never")
# and a true blackout still trips the freshness alarm.
_last_forecast_write_ts: float = time.time()


def _bump_v1_fallback() -> None:
    """Thread-safe increment of the in-process v1-fallback counter."""
    global _v1_fallback_count
    with _v1_fallback_lock:
        _v1_fallback_count += 1


def drain_v1_fallback_count() -> int:
    """Return the v1-fallback count accumulated since the last call, then reset.

    Called by the ingestion ops-metrics flush loop. Returning a per-interval
    delta lets the CloudWatch alarm sum it over its evaluation window.
    """
    global _v1_fallback_count
    with _v1_fallback_lock:
        n = _v1_fallback_count
        _v1_fallback_count = 0
    return n


def mark_forecast_write(ts: float | None = None) -> None:
    """Stamp the time of the most recent successful forecast write."""
    global _last_forecast_write_ts
    _last_forecast_write_ts = ts if ts is not None else time.time()


def forecast_freshness_age_seconds(now: float | None = None) -> float:
    """Seconds since the freshest forecast was written to Redis.

    The ingestion ops-metrics flush emits this as
    ``KB4/Ingestion:ForecastFreshnessAgeSeconds``; the ``kb4-forecast-freshness``
    alarm fires when it exceeds the configured age (a forecast blackout).
    """
    return max(0.0, (now if now is not None else time.time()) - _last_forecast_write_ts)


def _build_feature_data(
    rc: RedisClient,
    station: str,
    valid_date: str,
    target: str,
) -> dict | None:
    """Fetch Stage 2 / Stage 3 microclimate covariates for (station, date, target).

    Wiring contract: returns a dict mapping Open-Meteo variable name →
    ``numpy.ndarray`` of shape (1,) with the scalar forecast value for this
    (station, valid_date, target). Keys are drawn from the per-station
    ``FEATURES`` list in :mod:`kalshibot4.shared.calibration.v2.features`.

    Current state: **no producer is wired yet** — the ensemble-api fetch in
    :mod:`kalshibot4.shared.ingestion.ensemble` only pulls surface 2m
    temperature members, not pressure-level or derived variables. Until a
    separate atmospheric fetcher is added (see ``emos_pipeline_audit.md``
    §5.1), this helper returns ``None``.

    :func:`predict_v2` is null-safe on this argument: when ``None`` it
    gracefully falls back to the seasonal branch. Passing None here is
    therefore equivalent to the pre-Track-G behaviour.

    Track J: now reads from Redis key
    ``feature_data:{station}:{valid_date}:{target}`` produced by the
    atmospheric fetcher (``kalshibot4.agents.ingestion.atmo_fetcher``).
    Returns ``None`` on miss / malformed / empty — the caller (predict_v2)
    is null-safe and will fall back to Stage 1 seasonal.
    """
    key = f"feature_data:{station}:{valid_date}:{target}"
    try:
        raw = rc.conn.get(key)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug(f"Redis get({key}) failed: {exc}")
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except Exception:
        return None
    if not isinstance(payload, dict) or not payload:
        return None
    try:
        out = {k: np.array([float(v)]) for k, v in payload.items()}
    except (TypeError, ValueError):
        return None
    logger.debug(
        f"EMOS predict {station}/{target}@{valid_date}: feature_data hit "
        f"({len(out)} vars)"
    )
    return out


def _build_metar_state(
    rc: RedisClient,
    station: str,
) -> dict | None:
    """Build an atmospheric-state snapshot for Stage 3 regime classification.

    Wiring contract: returns a flat ``dict[str, float]`` with the fields
    consumed by :func:`regimes.detect_regime` for the given station:

    - KDEN: ``wind_direction_700hpa``, ``wind_speed_700hpa``.
    - KLAX: ``relative_humidity_850hpa``, ``wind_direction_850hpa``,
            ``relative_humidity_2m``, ``wind_speed_850hpa``.
    - KMDW: ``wind_direction_925hpa``, ``wind_speed_925hpa``,
            ``temperature_2m``, ``soil_temperature_0cm``, ``hour_utc``.

    All three stations require pressure-level variables that the current
    Redis ``metar:{station}`` list does not carry (it only holds surface
    METAR obs: temp / dewpoint / wind / visibility). The atmospheric fetch
    required to populate these is the same one needed by
    :func:`_build_feature_data` — see the audit §5.1 follow-up.

    Track J: now reads from Redis key ``metar_state:{station}`` produced
    by the atmospheric fetcher (``atmo_fetcher``). Returns ``None`` on
    miss / malformed / empty — the caller (predict_v2) is null-safe and
    will fall back to the seasonal / microclimate path without attempting
    regime dispatch.
    """
    key = f"metar_state:{station}"
    try:
        raw = rc.conn.get(key)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug(f"Redis get({key}) failed: {exc}")
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except Exception:
        return None
    if not isinstance(payload, dict) or not payload:
        return None
    try:
        out = {k: float(v) for k, v in payload.items()}
    except (TypeError, ValueError):
        return None
    logger.debug(
        f"EMOS predict {station}: metar_state hit ({len(out)} vars)"
    )
    return out


def _hydrate_regime_params(
    params: EMOSParamsV2,
) -> dict[str, EMOSParamsV2] | None:
    """Convert the JSON-dict ``_regime_params`` field into live EMOSParamsV2.

    Stage 3 JSON blobs carry ``_regime_params`` as a mapping from regime
    label (plus the ``"_pooled"`` sentinel) to a nested EMOSParamsV2 JSON
    dict. ``predict_per_regime`` expects ``dict[str, EMOSParamsV2]`` so we
    inflate each sub-dict here, silently dropping malformed entries.

    Returns ``None`` when:
      * the top-level ``_regime_params`` is missing / empty, or
      * no ``"_pooled"`` sentinel can be resolved after filtering.

    ``predict_v2`` treats the ``None`` return as "no Stage 3 dispatch" and
    drops to the seasonal / microclimate path using the pooled ``params``.
    """
    raw = getattr(params, "_regime_params", None)
    if not raw or not isinstance(raw, dict):
        return None
    out: dict[str, EMOSParamsV2] = {}
    for regime, blob in raw.items():
        if not isinstance(blob, dict):
            continue
        try:
            out[regime] = EMOSParamsV2(
                **{
                    k: v
                    for k, v in blob.items()
                    if k in EMOSParamsV2.__dataclass_fields__
                }
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                f"Failed to hydrate regime '{regime}' for "
                f"{params.station}/{params.target}: {exc}"
            )
            continue
    if "_pooled" not in out:
        return None
    logger.debug(
        f"EMOS predict {params.station}/{params.target}: "
        f"Stage 3 params_by_regime hydrated ({len(out)} regimes)"
    )
    return out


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


def _predict_one(
    rc: RedisClient,
    s3: S3Client | None,
    key: EnsembleKey,
    percentiles: EnsemblePercentiles,
) -> CalibratedForecast:
    # Prefer v2 params (v0.3 frozen Stage 1 seasonal EMOS). If the v2
    # lookup misses in both Redis and S3, fall back to the v1 path so a
    # missing / unrolled-out v2 blob never bricks ingestion.
    params_v2 = _load_params_v2(rc, s3, key.station, key.target)
    if params_v2 is not None:
        logger.debug(f"EMOS predict {key.station}/{key.target}: using v2 params")
        # Track G/J: wire Stage 2 / Stage 3 covariates through the dispatcher.
        # When the atmospheric fetcher (``atmo_fetcher``) has written the
        # per-station feature_data / metar_state keys, predict_v2 will route
        # through the microclimate (Stage 2) or per-regime (Stage 3) branch.
        # When keys are missing the helpers return None and the dispatcher
        # falls back cleanly to Stage 1 seasonal.
        feature_data = _build_feature_data(
            rc, key.station, key.valid_date, key.target
        )
        metar_state = _build_metar_state(rc, key.station)
        params_by_regime = _hydrate_regime_params(params_v2)
        forecast = predict_v2(
            ensemble_mean=percentiles.mean,
            ensemble_std=percentiles.std,
            doy=_doy_from_valid_date(key.valid_date),
            params=params_v2,
            feature_data=feature_data,
            metar_state=metar_state,
            params_by_regime=params_by_regime,
        )
    else:
        params = _load_params(rc, s3, key.station, key.target)
        # Observability-alarms (P0.7): no usable v2 params -> v1/passthrough
        # fallback. Prometheus counter (Grafana) + in-process count (the
        # ingestion flush mirrors it to KB4/Ingestion:EmosV1FallbackCount, which
        # the kb4-v1-fallback-rate alarm watches). A rising rate means v2
        # calibration is missing/unreadable for live stations.
        EMOS_V1_FALLBACK_TOTAL.labels(station=key.station, target=key.target).inc()
        _bump_v1_fallback()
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
    # Observability-alarms (P0.7): stamp the freshness clock whenever this cycle
    # wrote at least one forecast. The ingestion flush emits the age; a forecast
    # blackout (ingestion stalled / upstream NWP down) lets it grow past the
    # kb4-forecast-freshness threshold.
    if out:
        mark_forecast_write()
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


__all__ = [
    "drain_v1_fallback_count",
    "forecast_freshness_age_seconds",
    "mark_forecast_write",
    "mark_stale_targets",
    "predict_and_publish",
]
