"""Agent 5 — Decay Monitor Lambda entrypoint.

Every hour (EventBridge):
1. Read the last N trades from Redis `trades_log`.
2. For every signal currently in `alpha_weights:*`, compute the live
   Spearman IC via `ic_computer.compute_live_ic`.
3. Compare against the miner's baseline IC (stored on the record) and
   classify each signal as healthy / decayed / critical.
4. Adjust the live weight per `weight_adjuster.adjust_weight` — scale
   down on decay, zero on critical, ratchet up on healthy.
5. Push `ALPHA_LIVE_IC{signal_id}` gauges + `ALPHA_WEIGHT_ADJUSTMENTS_TOTAL`
   counters via pushgateway.
6. For any signal hitting critical, fire a Slack webhook alert.
7. Return a summary dict.
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from kalshibot4.shared.config import settings
from kalshibot4.shared.metrics import prometheus as metrics
from kalshibot4.shared.models import AlphaWeightRecord, TradeRecord
from kalshibot4.shared.redis.client import RedisClient

from .ic_computer import compare_to_baseline, compute_live_ic
from .slack import post_critical_decay_alert
from .weight_adjuster import adjust_weight

AGENT_NAME = "decay_monitor"
TRADES_LOOKBACK = 100


def _baseline_weight(record: AlphaWeightRecord) -> float:
    """Treat the stored miner weight as the baseline ceiling.

    Agent 4 writes `source="miner"`; Agent 5 writes `source="decay_monitor"`.
    When we see our own record, we don't know the original ceiling — we
    just won't ratchet above the current stored weight. Agent 4 rewriting
    the record nightly re-establishes the ceiling.
    """
    if record.source == "miner":
        return record.weight
    # If decay_monitor previously zeroed or scaled it, fall back to the
    # current weight (can't ratchet above what we last saw).
    return record.weight


def _baseline_ic(record: AlphaWeightRecord) -> float | None:
    return record.ic


def _push_adjustment_counter(
    signal_id: str, old: AlphaWeightRecord, new: AlphaWeightRecord
) -> None:
    if not new.is_active and old.is_active:
        direction = "disabled"
    elif new.weight < old.weight:
        direction = "scaled_down"
    elif new.weight > old.weight:
        direction = "reactivated"
    else:
        # Only the IC moved — no direction tag.
        return
    metrics.ALPHA_WEIGHT_ADJUSTMENTS_TOTAL.labels(signal_id=signal_id, direction=direction).inc()


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """Lambda entrypoint. `event`/`context` are ignored — trigger is
    EventBridge time-based, no payload needed."""
    logger.info("decay_monitor tick")
    rc = RedisClient.from_settings()

    trades: list[TradeRecord] = rc.read_trades_log(limit=TRADES_LOOKBACK)
    weights: dict[str, AlphaWeightRecord] = rc.get_all_alpha_weights()
    logger.info(
        "Loaded {} trades and {} alpha weights from Redis",
        len(trades),
        len(weights),
    )

    adjustments = 0
    critical_ids: list[str] = []

    for signal_id, current in weights.items():
        live_ic = compute_live_ic(signal_id, trades)
        if live_ic is None:
            logger.debug("Skipping {} — insufficient trades", signal_id)
            continue

        baseline = _baseline_ic(current)
        state = compare_to_baseline(live_ic, baseline)
        metrics.ALPHA_LIVE_IC.labels(signal_id=signal_id).set(live_ic)

        updated = adjust_weight(
            current=current,
            live_ic=live_ic,
            state=state,
            miner_baseline_weight=_baseline_weight(current),
        )
        if updated is not None:
            rc.set_alpha_weight(updated)
            _push_adjustment_counter(signal_id, current, updated)
            adjustments += 1

        if state == "critical":
            critical_ids.append(signal_id)
            post_critical_decay_alert(
                webhook_url=settings.SLACK_WEBHOOK,
                signal_id=signal_id,
                live_ic=live_ic,
                baseline_ic=baseline,
            )

    metrics.heartbeat(AGENT_NAME)

    try:
        metrics.push_metrics(job=AGENT_NAME)
    except Exception as exc:  # pushgateway is best-effort
        logger.warning("Pushgateway push failed: {}", exc)
        metrics.record_error(AGENT_NAME, "pushgateway")

    summary = {
        "signals_checked": len(weights),
        "adjustments": adjustments,
        "critical": critical_ids,
    }
    logger.info("decay_monitor done: {}", summary)
    return summary


def run() -> None:
    """CLI entrypoint — mirrors the Lambda invocation with empty event."""
    handler({}, None)


if __name__ == "__main__":
    run()
