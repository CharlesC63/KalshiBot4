"""Agent 4 — Alpha Miner nightly entrypoint.

An ephemeral ECS task launched by EventBridge at 02:00 UTC. Reads the
last N days of trade history from S3, computes walk-forward Spearman IC
per signal against realized outcomes, updates weights, writes them to
both S3 (`alpha_store/weights.json`) and Redis (`alpha_weights:{signal_id}`),
emits a markdown report to S3 + Slack, pushes Prometheus metrics to the
pushgateway, and exits.

Exit codes: 0 on success, 1 on any handled failure (ECS retries via
EventBridge on non-zero exit).
"""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime, timedelta

from loguru import logger

from kalshibot4.agents.alpha_miner.report_generator import generate_report
from kalshibot4.agents.alpha_miner.slack import post_to_slack
from kalshibot4.agents.alpha_miner.walk_forward import compute_all_ics, update_weights
from kalshibot4.shared.alpha import AlphaRegistry, register_default_signals
from kalshibot4.shared.config import settings
from kalshibot4.shared.metrics.prometheus import (
    ALPHA_MINER_LAST_RUN_TIMESTAMP,
    ALPHA_SIGNAL_IC,
    push_metrics,
)
from kalshibot4.shared.models import TradeRecord
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

# Default lookback window for trade history — 30 days matches KB3's
# walk-forward training window.
DEFAULT_LOOKBACK_DAYS = 30
PROMETHEUS_JOB_NAME = "kb4_alpha_miner"


def _collect_recent_trades(s3: S3Client, lookback_days: int) -> list[TradeRecord]:
    """Read `trade_history/{date}.jsonl` for the last `lookback_days` days."""
    today_utc = datetime.now(UTC).date()
    all_trades: list[TradeRecord] = []
    for offset in range(lookback_days):
        day = today_utc - timedelta(days=offset)
        date_str = day.isoformat()
        try:
            trades = s3.read_trade_history(date_str)
        except Exception as exc:
            # log+continue: nightly batch, one bad day shouldn't kill the run
            logger.warning(f"Failed to read trade_history for {date_str}: {exc}")
            continue
        if trades:
            logger.debug(f"Loaded {len(trades)} trades from {date_str}")
        all_trades.extend(trades)
    logger.info(f"Loaded {len(all_trades)} trade records from last {lookback_days} days")
    return all_trades


def run() -> None:
    """Agent 4 entrypoint. Exits process 0 on success, 1 on failure."""
    logger.info("Alpha miner starting")
    started_at = time.time()

    try:
        s3 = S3Client.from_settings()
        redis = RedisClient.from_settings()

        # 1. Register default signals → get canonical 8 signal ids.
        registry = AlphaRegistry()
        register_default_signals(registry)
        signal_ids = [s.signal_id for s in registry.get_active_signals()]
        logger.info(f"Registered {len(signal_ids)} default signals: {signal_ids}")

        # 2. Pull the last 30 days of trade history from S3.
        trades = _collect_recent_trades(s3, DEFAULT_LOOKBACK_DAYS)

        # 3. Compute IC per signal.
        ics = compute_all_ics(trades, signal_ids)
        for sid, ic in ics.items():
            logger.info(f"  IC[{sid}] = {ic:+.4f}")

        # 4. Update weights: read old from S3, compute new, write both S3+Redis.
        old_weights = s3.get_alpha_weights()
        new_weights = update_weights(old_weights, ics)

        s3.put_alpha_weights(new_weights)
        for record in new_weights.values():
            redis.set_alpha_weight(record)
        logger.info(
            f"Wrote {len(new_weights)} alpha weights to S3 "
            f"and Redis (active={sum(1 for r in new_weights.values() if r.is_active)})"
        )

        # 5. Generate markdown report → S3 + Slack.
        as_of_date = datetime.now(UTC).date().isoformat()
        report = generate_report(
            ics=ics,
            old_weights=old_weights,
            new_weights=new_weights,
            n_trades=len(trades),
            as_of_date=as_of_date,
        )
        s3.put_alpha_report(as_of_date, report)
        post_to_slack(settings.SLACK_WEBHOOK, report)

        # 6. Emit Prometheus metrics via pushgateway.
        for sid, ic in ics.items():
            ALPHA_SIGNAL_IC.labels(signal_id=sid).set(ic)
        ALPHA_MINER_LAST_RUN_TIMESTAMP.set(time.time())
        try:
            push_metrics(PROMETHEUS_JOB_NAME)
        except Exception as exc:
            # Don't fail the whole run if the pushgateway is briefly down.
            logger.warning(f"Failed to push metrics to pushgateway: {exc}")

        elapsed = time.time() - started_at
        logger.info(
            f"Alpha miner complete in {elapsed:.1f}s: "
            f"{len(trades)} trades, {len(new_weights)} weights updated"
        )
        sys.exit(0)
    except Exception as exc:
        logger.exception(f"Alpha miner failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    run()
