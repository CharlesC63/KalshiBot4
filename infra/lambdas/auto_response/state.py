"""DynamoDB-backed loop guard for auto-response handlers.

Schema (table `kb4-auto-response-history`):
  PK: alarm_name (S)
  SK: timestamp (N, epoch seconds)
  attrs: handler_name (S), outcome (S), ttl (N, epoch seconds)

`should_act(alarm_name, handler_name)` returns False if:
  * we acted on the same alarm in the last COOLDOWN_SECONDS, or
  * we acted on the same alarm ≥ MAX_PER_HOUR times in the last hour.

`record_action(alarm_name, handler_name, outcome)` appends a row.

TTL is set to `now + 7 days` so the table self-prunes; the loop-guard
window only needs the last hour.
"""
from __future__ import annotations

import os
import time
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key

COOLDOWN_SECONDS = int(os.environ.get("AUTO_RESPONSE_COOLDOWN_SECONDS", "900"))   # 15 min
MAX_PER_HOUR = int(os.environ.get("AUTO_RESPONSE_MAX_PER_HOUR", "3"))
TTL_SECONDS = 7 * 24 * 3600


def _table():
    return boto3.resource("dynamodb").Table(os.environ["HISTORY_TABLE_NAME"])


def _recent(alarm_name: str, since_epoch: int) -> list[dict[str, Any]]:
    resp = _table().query(
        KeyConditionExpression=Key("alarm_name").eq(alarm_name) & Key("timestamp").gte(since_epoch),
        ScanIndexForward=False,
        Limit=10,
    )
    return resp.get("Items", [])


def should_act(alarm_name: str, handler_name: str) -> bool:
    """Loop-guard: refuse to act if we've acted recently on the same alarm.

    notify_only never trips the guard — it's safe to spam-notify Slack.
    """
    if handler_name == "notify_only":
        return True

    now = int(time.time())
    recent_window_start = now - 3600
    cooldown_window_start = now - COOLDOWN_SECONDS

    items = _recent(alarm_name, recent_window_start)
    if not items:
        return True

    # Cooldown: any action in the last COOLDOWN_SECONDS blocks new acts.
    for item in items:
        if int(item["timestamp"]) >= cooldown_window_start and item.get("handler_name") != "notify_only":
            return False

    # Hourly cap.
    real_actions = [i for i in items if i.get("handler_name") != "notify_only"]
    if len(real_actions) >= MAX_PER_HOUR:
        return False

    return True


def record_action(alarm_name: str, handler_name: str, outcome: dict[str, Any]) -> None:
    now = int(time.time())
    _table().put_item(
        Item={
            "alarm_name": alarm_name,
            "timestamp": now,
            "handler_name": handler_name,
            "outcome": str(outcome)[:1000],
            "ttl": now + TTL_SECONDS,
        }
    )
