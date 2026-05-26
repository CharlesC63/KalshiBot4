"""In-app notification dispatch.

A lightweight, dependency-free notification channel used by the trading
bot. Notifications are:

  * Logged at INFO (structured JSON on one line, prefix `NOTIFY`).
  * LPUSH'd onto a Redis list `kb4_notifications` (capped at 500 entries
    via LTRIM) so an operator dashboard / UI can surface them.

This is explicitly NOT Slack. If a Redis client is unavailable the call
degrades to log-only — never raises.

Usage:

    from kalshibot4.shared.notifications import send_notification

    send_notification(
        title="KB4 exit executed",
        body="KXHIGHNY-26APR22-T72 yes sold 18@42c, realized +$1.08",
        redis_client=rc,                   # optional
        tags={"component": "exit_manager"}, # optional
    )
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from loguru import logger

NOTIFICATIONS_REDIS_KEY = "kb4_notifications"
NOTIFICATIONS_MAX_ENTRIES = 500


def send_notification(
    *,
    title: str,
    body: str,
    redis_client: Any | None = None,
    tags: dict[str, Any] | None = None,
) -> None:
    """Emit an in-app notification.

    Never raises. If `redis_client` is None, the notification is
    log-only (still durable via stdout → journald → CloudWatch).
    """
    payload: dict[str, Any] = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "title": title,
        "body": body,
        "tags": dict(tags or {}),
    }
    try:
        line = json.dumps(payload, separators=(",", ":"))
    except Exception:  # noqa: BLE001 - must never raise from a notify call
        line = json.dumps(
            {"title": title, "body": body, "tags_error": True},
            separators=(",", ":"),
        )
    logger.info("NOTIFY {}", line)

    if redis_client is None:
        return

    try:
        # RedisClient wraps a real connection at `.conn`; accept either.
        conn = getattr(redis_client, "conn", redis_client)
        conn.lpush(NOTIFICATIONS_REDIS_KEY, line)
        conn.ltrim(NOTIFICATIONS_REDIS_KEY, 0, NOTIFICATIONS_MAX_ENTRIES - 1)
    except Exception as exc:  # noqa: BLE001
        # Notifications must never break the caller.
        logger.warning("send_notification: redis LPUSH failed: {}", exc)
