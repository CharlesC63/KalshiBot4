"""Lambda entrypoint for the KB4 auto-response dispatcher.

Subscribes to the `kb4-alerts` SNS topic. For each CloudWatch Alarm message
delivered via SNS, looks up the alarm name in `ROUTES` and runs the matching
handler. Falls back to `notify_only` for unknown alarms.

Idempotency / loop protection lives in `state.py`. Every handler must call
`state.should_act(...)` first and bail with a Slack notify if the answer
is False.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable

from . import handlers, state

LOG = logging.getLogger()
LOG.setLevel(os.environ.get("LOG_LEVEL", "INFO"))


# Map AlarmName → handler. Names ending in `*` are prefix matches.
ROUTES: dict[str, Callable[[dict, "Context"], dict]] = {
    "kb4-ec2-status-instance":      handlers.restart_trading_instance,
    "kb4-ec2-status-system":        handlers.stop_start_trading_instance,
    "kb4-trading-no-logs":          handlers.restart_trading_service,
    "kb4-ingestion-no-logs":        handlers.restart_ingestion_service,
    "kb4-ec2-disk-used":            handlers.clean_trading_disk,
    "kb4-ec2-disk-used-ingestion":  handlers.clean_ingestion_disk,
    "kb4-ec2-mem-used-ingestion":   handlers.restart_ingestion_service,
    "kb4-lambda-dlq-depth":         handlers.redrive_lambda_dlq,
    "kb4-lambda-dlq-oldest-age":    handlers.redrive_lambda_dlq,
}

# Prefix routes (matched if no exact route hits). Listed in priority order.
PREFIX_ROUTES: list[tuple[str, Callable[[dict, "Context"], dict]]] = [
    ("kb4-lambda-errors-",                    handlers.notify_only),
    ("kb4-emos-",                             handlers.notify_only),
    ("kb4-training-n-below-floor-",           handlers.notify_only),
    ("kb4-alpha-",                            handlers.notify_only),
    ("kb4-calibration-",                      handlers.notify_only),
]


def _route(alarm_name: str) -> Callable[[dict, "Context"], dict]:
    if alarm_name in ROUTES:
        return ROUTES[alarm_name]
    for prefix, fn in PREFIX_ROUTES:
        if alarm_name.startswith(prefix):
            return fn
    return handlers.notify_only


def lambda_handler(event: dict, context: Any) -> dict:
    """Entry point. Event is a standard SNS payload from CloudWatch Alarms."""
    LOG.info("auto_response.dispatch", extra={"raw_event_keys": list(event.keys())})
    results = []
    for record in event.get("Records", []):
        try:
            sns_msg = json.loads(record["Sns"]["Message"])
        except (KeyError, json.JSONDecodeError) as exc:
            LOG.warning("skipping non-JSON SNS message: %s", exc)
            continue

        alarm_name = sns_msg.get("AlarmName", "<unknown>")
        new_state = sns_msg.get("NewStateValue", "<unknown>")

        # Only act on ALARM transitions; OK and INSUFFICIENT_DATA are no-ops.
        if new_state != "ALARM":
            LOG.info("ignoring %s state for %s", new_state, alarm_name)
            continue

        handler = _route(alarm_name)
        ctx = Context(alarm_name=alarm_name, alarm_payload=sns_msg)

        if not state.should_act(alarm_name, handler.__name__):
            LOG.warning("cooldown/loop guard active; refusing to act on %s", alarm_name)
            handlers.notify_only(sns_msg, ctx)  # always notify, even when refusing
            results.append({"alarm": alarm_name, "action": "skipped_cooldown"})
            continue

        try:
            outcome = handler(sns_msg, ctx)
            state.record_action(alarm_name, handler.__name__, outcome)
            results.append({"alarm": alarm_name, "handler": handler.__name__, "outcome": outcome})
        except Exception:  # noqa: BLE001 — never let one alarm fail the batch
            LOG.exception("handler %s raised on alarm %s", handler.__name__, alarm_name)
            handlers.notify_only(sns_msg, ctx)
            results.append({"alarm": alarm_name, "handler": handler.__name__, "outcome": "exception"})

    return {"results": results}


class Context:
    """Light context object passed to handlers. Avoids each handler having to
    re-parse the SNS payload."""

    def __init__(self, alarm_name: str, alarm_payload: dict) -> None:
        self.alarm_name = alarm_name
        self.alarm_payload = alarm_payload
        self.region = os.environ.get("AWS_REGION", "us-east-1")
        self.trading_instance_id = os.environ["TRADING_INSTANCE_ID"]
        self.ingestion_instance_id = os.environ["INGESTION_INSTANCE_ID"]
        self.dlq_url = os.environ.get("LAMBDA_DLQ_URL", "")
        self.slack_webhook_secret_id = os.environ["SLACK_WEBHOOK_SECRET_ID"]
        self.dynamodb_table = os.environ["HISTORY_TABLE_NAME"]
        self.allow_auto_redrive = os.environ.get("ALLOW_AUTO_REDRIVE", "false").lower() == "true"
