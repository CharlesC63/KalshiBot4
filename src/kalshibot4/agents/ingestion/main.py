"""Agent 1 — Ingestion entrypoint.

Two async coroutines run side by side:

* `main_loop` — every `INGESTION_INTERVAL_SEC` (default 300s = 5 min):
    1. Fetch grand ensembles for every station.
    2. Fetch NWS METAR snapshots.
    3. Load EMOS params (Redis → S3 fallback) and run `predict`.
    4. Write `CalibratedForecast` to Redis `ensemble:{station}:{target}`.
    5. Archive `TrainingSample` rows to S3 (observation=None).
    6. Refresh Kalshi `active_tickers` set.
    7. `heartbeat("ingestion")`.

* `post_close_loop` — daily shortly after ~06:00 UTC:
    1. For every (station, target) for yesterday, fetch realized
       observation from NWS and patch the TrainingSample in S3.

Prometheus `/metrics` is exposed on :9101. SIGTERM drains in-flight tasks
and exits cleanly.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
from datetime import UTC, datetime, time, timedelta

from loguru import logger

from kalshibot4.shared.aws.cloudwatch import CloudWatchClient
from kalshibot4.shared.config import settings
from kalshibot4.shared.metrics import ops_cloudwatch as ops
from kalshibot4.shared.metrics.prometheus import (
    AGENT_TASK_DURATION_SECONDS,
    heartbeat,
    record_error,
    start_metrics_server,
)
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

from . import (
    atmo_fetcher,
    emos_predict,
    ensemble_fetcher,
    market_discovery,
    metar_snapshot,
    nbm_fetcher,
    per_model_fetcher,
    post_close,
    training_archive,
)

METRICS_PORT = 9101

# Daily run time for the post-close loop (UTC). 06:00 UTC is ~01:00 CST /
# 23:00 PST — by then every configured US station has rolled past its LST
# day boundary and the NWS CLI is available.
POST_CLOSE_UTC_TIME = time(hour=6, minute=0)


async def _one_cycle(rc: RedisClient, s3: S3Client) -> None:
    """Run a single ingestion iteration."""
    cycle_started = asyncio.get_running_loop().time()

    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="ensemble").time():
        percentiles_by_key = await ensemble_fetcher.fetch_all_stations()

    # METAR snapshots, market discovery, NBM, and per-model fetches are all
    # independent of the grand-ensemble + EMOS path — kick them off in
    # parallel. Per-task failures inside each fetcher are already caught
    # at the fetcher level; we also wrap the gather in return_exceptions.
    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="metar").time():
        metar_task = asyncio.create_task(metar_snapshot.snapshot_all_stations(rc))
    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="market_discovery").time():
        discovery_task = asyncio.create_task(market_discovery.discover_and_publish(rc))
    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="nbm").time():
        nbm_task = asyncio.create_task(nbm_fetcher.fetch_all_stations(rc))
    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="per_model").time():
        per_model_task = asyncio.create_task(per_model_fetcher.fetch_all_stations(rc))
    # Track J: atmospheric covariate producer for Stage 2/3 EMOS dispatch.
    # Must complete before emos_predict so feature_data / metar_state are
    # fresh when predict_v2 reads them; run it directly (not as a task).
    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="atmo").time():
        try:
            await atmo_fetcher.fetch_all_stations(rc)
        except Exception as exc:
            logger.warning(f"atmo_fetcher cycle raised: {exc}")
            record_error(agent="ingestion", source="atmo")

    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="emos_predict").time():
        await emos_predict.predict_and_publish(rc, percentiles_by_key, s3=s3)

    with AGENT_TASK_DURATION_SECONDS.labels(agent="ingestion", task="training_archive").time():
        await training_archive.archive_cycle(s3, percentiles_by_key)

    await asyncio.gather(
        metar_task,
        discovery_task,
        nbm_task,
        per_model_task,
        return_exceptions=True,
    )

    heartbeat("ingestion")
    elapsed = asyncio.get_running_loop().time() - cycle_started
    logger.info(f"Ingestion cycle finished in {elapsed:.2f}s")


async def main_loop(stop_event: asyncio.Event) -> None:
    """Long-running ingestion loop. Exits when `stop_event` is set."""
    rc = RedisClient.from_settings()
    s3 = S3Client.from_settings()
    interval = max(1, int(settings.INGESTION_INTERVAL_SEC))
    logger.info(
        f"Ingestion main_loop starting (interval={interval}s, metrics=:{METRICS_PORT})"
    )

    while not stop_event.is_set():
        try:
            await _one_cycle(rc, s3)
        except Exception as exc:
            logger.exception(f"Ingestion cycle raised: {exc}")
            record_error(agent="ingestion", source="main_loop")

        # Interruptible sleep so SIGTERM preempts the wait.
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except TimeoutError:
            continue

    logger.info("Ingestion main_loop stopped")


def _seconds_until_next_run(now_utc: datetime, target: time) -> float:
    """Return seconds until the next occurrence of `target` UTC time."""
    today_run = now_utc.replace(
        hour=target.hour, minute=target.minute, second=0, microsecond=0
    )
    if today_run <= now_utc:
        today_run = today_run + timedelta(days=1)
    return max(1.0, (today_run - now_utc).total_seconds())


async def post_close_loop(stop_event: asyncio.Event) -> None:
    """Run `post_close.run_post_close` once per UTC day at ~06:00 UTC."""
    s3 = S3Client.from_settings()
    logger.info("Ingestion post_close_loop starting (daily @ 06:00 UTC)")

    while not stop_event.is_set():
        now = datetime.now(UTC)
        wait_seconds = _seconds_until_next_run(now, POST_CLOSE_UTC_TIME)
        logger.info(f"Next post-close run in {wait_seconds / 3600:.2f} h")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=wait_seconds)
            # If wait_for returned without raising, stop_event fired.
            break
        except TimeoutError:
            pass  # time to run

        try:
            asof = datetime.now(UTC).date()
            await post_close.run_post_close(s3, asof_date=asof)
        except Exception as exc:
            logger.exception(f"Post-close run raised: {exc}")
            record_error(agent="ingestion", source="post_close")

    logger.info("Ingestion post_close_loop stopped")


async def ops_metrics_loop(stop_event: asyncio.Event) -> None:
    """Observability-alarms (P0.7): periodic ingestion freshness -> CloudWatch.

    Every ``CLOUDWATCH_OPS_FLUSH_SEC`` (default 60s) this loop mirrors the
    forecast-freshness age + EMOS v1-fallback count into ``KB4/Ingestion`` so the
    SNS-backed ``kb4-forecast-freshness`` and ``kb4-v1-fallback-rate`` alarms can
    fire. The 60s cadence (vs the 5-min ingestion cycle) lets a forecast blackout
    surface quickly. If the process or loop dies, datapoints stop and the
    breaching alarms page.

    Gated by ``CLOUDWATCH_OPS_METRICS_ENABLED`` (default True). Best-effort: the
    CloudWatchClient swallows boto3 errors so this never crashes ingestion.
    """
    if not settings.CLOUDWATCH_OPS_METRICS_ENABLED:
        logger.info("ops_metrics: disabled (CLOUDWATCH_OPS_METRICS_ENABLED=false)")
        return
    interval = max(5, int(settings.CLOUDWATCH_OPS_FLUSH_SEC))
    try:
        cw = CloudWatchClient.from_settings(namespace=ops.NS_INGESTION)
    except Exception as exc:
        # Never let client init crash ingestion (_run gathers this task without
        # return_exceptions) — degrade to no ops metrics; the breaching
        # forecast-freshness alarm then pages on the missing datapoints.
        logger.warning(f"ops_metrics: CloudWatch client init failed, disabling: {exc}")
        return
    logger.info(f"ops_metrics: loop started (interval={interval}s, namespace={ops.NS_INGESTION})")
    while not stop_event.is_set():
        try:
            ops.emit_ingestion_ops(
                cw,
                forecast_age_seconds=emos_predict.forecast_freshness_age_seconds(),
                v1_fallback_count=emos_predict.drain_v1_fallback_count(),
            )
        except Exception as exc:
            logger.warning(f"ops_metrics: iteration failed: {exc}")
            record_error(agent="ingestion", source="ops_metrics")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
            return
        except TimeoutError:
            continue


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows / some embeddings — ignore.
            pass


async def _run() -> None:
    start_metrics_server(METRICS_PORT)
    stop_event = asyncio.Event()
    _install_signal_handlers(stop_event)

    main_task = asyncio.create_task(main_loop(stop_event), name="ingestion.main_loop")
    post_task = asyncio.create_task(
        post_close_loop(stop_event), name="ingestion.post_close_loop"
    )
    ops_task = asyncio.create_task(
        ops_metrics_loop(stop_event), name="ingestion.ops_metrics_loop"
    )
    await asyncio.gather(main_task, post_task, ops_task)


def run() -> None:
    """Console-script entrypoint registered in `pyproject.toml`."""
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_run())


if __name__ == "__main__":
    run()
